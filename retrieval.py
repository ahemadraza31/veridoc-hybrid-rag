import math
import re
import time
from typing import List, Dict, Any, Tuple, Optional, Iterable, Iterator
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever

NOT_FOUND_RE = re.compile(r"""^[`*_"'(\s]*NOT_FOUND[`*_"'.)\s]*$""", flags=re.IGNORECASE)
CITATION_RE = re.compile(
    r"""[\[\(]\s*Source\s*:[^\]\)\n]*?[,|]\s*ID\s*:\s*[`"' ]*([^\]\)\n`"']+?)[`"' ]*[\]\)]""",
    flags=re.IGNORECASE,
)


def bm25_tokenize(text: str) -> List[str]:
    """Case- and punctuation-insensitive tokenizer for BM25."""
    return re.findall(r"\w+", text.lower())


def sigmoid(logit: float) -> float:
    """Convert raw Cross-Encoder logit into a [0, 1] relevance score (not a calibrated probability)."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    z = math.exp(logit)
    return z / (1.0 + z)


def strip_think_tags(text: str) -> str:
    """Remove closed and unclosed <think> reasoning blocks; raise if empty afterward."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL).strip()
    if not cleaned:
        raise ValueError("Model returned an empty response after stripping reasoning tags.")
    return cleaned


def stream_without_think_tags(chunks: Iterable[str]) -> Iterator[str]:
    """
    Incrementally filter out <think>...</think> blocks from a token stream,
    handling tags split across chunk boundaries so reasoning text never leaks to the UI.
    """
    open_tag = "<think>"
    close_tag = "</think>"
    in_think = False
    buf = ""
    emitted_non_ws = False

    for piece in chunks:
        if not piece:
            continue
        buf += str(piece)

        while buf:
            if in_think:
                end_idx = buf.find(close_tag)
                if end_idx != -1:
                    buf = buf[end_idx + len(close_tag):]
                    in_think = False
                    if not emitted_non_ws:
                        buf = buf.lstrip()
                    continue
                # Retain enough tail chars in case </think> is split across chunks
                keep = len(close_tag) - 1
                if len(buf) > keep:
                    buf = buf[-keep:]
                break
            else:
                start_idx = buf.find(open_tag)
                if start_idx != -1:
                    before = buf[:start_idx]
                    if before:
                        if not emitted_non_ws:
                            before = before.lstrip()
                        if before:
                            emitted_non_ws = True
                            yield before
                    buf = buf[start_idx + len(open_tag):]
                    in_think = True
                    continue

                # Check if buffer ends with a partial prefix of "<think>"
                safe_len = len(buf)
                for overlap in range(min(len(open_tag) - 1, len(buf)), 0, -1):
                    if buf.endswith(open_tag[:overlap]):
                        safe_len = len(buf) - overlap
                        break

                if safe_len > 0:
                    out = buf[:safe_len]
                    buf = buf[safe_len:]
                    if not emitted_non_ws:
                        out = out.lstrip()
                    if out:
                        emitted_non_ws = True
                        yield out
                break

    if not in_think and buf:
        out = buf.lstrip() if not emitted_non_ws else buf
        if out:
            yield out


def is_not_found_response(text: str) -> bool:
    """Return True only when the response is the standalone NOT_FOUND sentinel."""
    return bool(NOT_FOUND_RE.fullmatch(text.strip()))


def format_context_chunks(scored_chunks: List[Dict[str, Any]]) -> Tuple[str, List[str]]:
    """Build the standardized context block and retrieved chunk ID list shared by app and eval."""
    context_parts: List[str] = []
    retrieved_ids: List[str] = []
    for item in scored_chunks:
        doc = item["doc"]
        c_id = doc.metadata.get("chunk_id", "Unknown")
        src_name = doc.metadata.get("source_name", "Document")
        retrieved_ids.append(c_id)
        context_parts.append(f"\n--- [Source: {src_name} | ID: {c_id}] ---\n{doc.page_content}\n")
    return "".join(context_parts), retrieved_ids


def _doc_key(doc: Document) -> Tuple[str, str]:
    cid = doc.metadata.get("chunk_id")
    if cid:
        return ("id", str(cid))
    return ("content", doc.page_content)


def weighted_rrf(
    bm25_docs: List[Document],
    faiss_docs: List[Document],
    dense_weight: float = 0.5,
    c: int = 60,
) -> List[Tuple[Document, float]]:
    """Fuse BM25 and FAISS ranked lists using weighted Reciprocal Rank Fusion (RRF)."""
    clamped_dense = max(0.0, min(1.0, float(dense_weight)))
    sparse_weight = round(1.0 - clamped_dense, 4)
    scores: Dict[Tuple[str, str], float] = {}
    doc_map: Dict[Tuple[str, str], Document] = {}

    if sparse_weight > 0.0:
        for rank, doc in enumerate(bm25_docs, start=1):
            key = _doc_key(doc)
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + sparse_weight / (c + rank)

    if clamped_dense > 0.0:
        for rank, doc in enumerate(faiss_docs, start=1):
            key = _doc_key(doc)
            doc_map[key] = doc
            scores[key] = scores.get(key, 0.0) + clamped_dense / (c + rank)

    fused = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(doc_map[key], rrf_score) for key, rrf_score in fused]


def build_or_update_index(
    chunks: List[Document],
    embed_model,
    existing_faiss: Optional[FAISS] = None,
    new_chunks: Optional[List[Document]] = None,
) -> Tuple[FAISS, BM25Retriever]:
    """
    Reuse existing_faiss when provided (only embedding new_chunks if non-empty),
    or build a fresh FAISS index. Always rebuilds BM25 over the full chunks list.
    """
    if existing_faiss is not None:
        faiss_db = existing_faiss
        if new_chunks:
            faiss_db.add_documents(new_chunks)
    else:
        faiss_db = FAISS.from_documents(chunks, embed_model)

    bm25_ret = BM25Retriever.from_documents(chunks, preprocess_func=bm25_tokenize)
    bm25_ret.k = 8
    return faiss_db, bm25_ret


def retrieve_and_rerank(
    query: str,
    bm25_ret: BM25Retriever,
    faiss_db: FAISS,
    dense_weight: float,
    top_k: int,
    context_k: int,
    use_reranker: bool,
    cross_encoder=None,
    dense_query: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute BM25 (on query) and FAISS (on dense_query or query) once, fuse with weighted RRF (c=60),
    select the top fused candidate pool (so dense_weight actively governs reranker inputs),
    and optionally rerank with Cross-Encoder on query. Returns separate retrieval and rerank timings.
    """
    t_ret_start = time.perf_counter()

    bm25_ret.k = top_k
    bm25_docs = bm25_ret.invoke(query)

    faiss_q = dense_query if dense_query else query
    faiss_docs_with_scores = faiss_db.similarity_search_with_score(faiss_q, k=top_k)
    faiss_docs = [doc for doc, _ in faiss_docs_with_scores]

    fused_docs = weighted_rrf(bm25_docs, faiss_docs, dense_weight=dense_weight, c=60)
    rerank_pool_size = max(top_k, context_k)
    fused_pool = fused_docs[:rerank_pool_size]

    retrieval_ms = int((time.perf_counter() - t_ret_start) * 1000)

    t_rerank_start = time.perf_counter()
    scored_chunks: List[Dict[str, Any]] = []
    if use_reranker and cross_encoder is not None and fused_pool:
        candidates = [doc for doc, _ in fused_pool]
        pairs = [[query, doc.page_content] for doc in candidates]
        logits = cross_encoder.predict(pairs)
        for doc, logit in zip(candidates, logits):
            prob = sigmoid(float(logit))
            scored_chunks.append({"doc": doc, "score": prob, "logit": float(logit)})
        scored_chunks.sort(key=lambda x: x["score"], reverse=True)
        rerank_ms = int((time.perf_counter() - t_rerank_start) * 1000)
    else:
        for doc, rrf_score in fused_pool:
            scored_chunks.append({"doc": doc, "score": float(rrf_score), "logit": None})
        rerank_ms = 0

    return {
        "scored_chunks": scored_chunks[:context_k],
        "all_scored": scored_chunks,
        "fused_docs": fused_docs,
        "bm25_docs": bm25_docs,
        "faiss_docs_with_scores": faiss_docs_with_scores,
        "retrieval_ms": retrieval_ms,
        "rerank_ms": rerank_ms,
    }


def validate_citations(answer_text: str, retrieved_chunk_ids: List[str]) -> Tuple[List[str], List[str]]:
    """
    Parse chunk IDs cited in `[Source: ..., ID: <chunk_id>]` (or `|` / `(...)` variants)
    and verify they exist in retrieved_chunk_ids.
    Returns: (valid_ids, invalid_ids)
    """
    found_ids = [cid.strip() for cid in CITATION_RE.findall(answer_text) if cid.strip()]
    valid = [cid for cid in found_ids if cid in retrieved_chunk_ids]
    invalid = [cid for cid in found_ids if cid not in retrieved_chunk_ids]
    return list(dict.fromkeys(valid)), list(dict.fromkeys(invalid))
