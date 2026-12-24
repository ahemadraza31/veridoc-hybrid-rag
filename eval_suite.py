import json
import os
from typing import List, Dict, Any, Optional, Tuple
from dotenv import load_dotenv
from ingest import get_sample_document
from prompts import build_grounded_prompt
from llm_utils import DEFAULT_MODEL, MODEL_MAX_TOKENS, MODEL_OPTIONS
from retrieval import (
    build_or_update_index,
    retrieve_and_rerank,
    strip_think_tags,
    is_not_found_response,
    validate_citations,
    format_context_chunks,
)

GENERATOR_MODEL = DEFAULT_MODEL
JUDGE_MODEL = "openai/gpt-oss-120b"


def _make_groq_llm(model_name: str, api_key: str):
    from langchain_groq import ChatGroq

    return ChatGroq(
        model_name=model_name,
        temperature=0.0,
        max_tokens=MODEL_MAX_TOKENS.get(model_name, 1024),
        api_key=api_key,
    )

# Curated ground-truth evaluation dataset for the Enterprise Architecture doc (5 In-Domain + 5 Off-Topic)
EVAL_DATASET: List[Dict[str, Any]] = [
    {
        "question": "What OAuth 2.0 flow and token expiration TTLs does ACME Corp mandate?",
        "expected_answer": "OAuth 2.0 with PKCE, 15-minute access token TTL, and 24-hour rotating refresh tokens.",
        "expected_keyword": "PKCE",
        "is_off_topic": False,
        "category": "In-Domain",
    },
    {
        "question": "What encryption standards are required for data at rest and in transit?",
        "expected_answer": "AES-256 encryption at rest and TLS 1.3 minimum in transit.",
        "expected_keyword": "AES-256",
        "is_off_topic": False,
        "category": "In-Domain",
    },
    {
        "question": "How must developers resolve N+1 query spikes in Spring Boot & Hibernate?",
        "expected_answer": "Use explicit JOIN FETCH or batch fetching with a maximum batch size of 50; queries over 200ms trigger APM alerts.",
        "expected_keyword": "JOIN FETCH",
        "is_off_topic": False,
        "category": "In-Domain",
    },
    {
        "question": "What is ACME Corp's SLA availability target and failover time?",
        "expected_answer": "99.99% availability (less than 52.6 minutes annual downtime), active-passive replicas in Mumbai and Pune, and 30-second automated failover.",
        "expected_keyword": "99.99%",
        "is_off_topic": False,
        "category": "In-Domain",
    },
    {
        "question": "What is the minimum cross-encoder confidence score required for AI RAG guardrails?",
        "expected_answer": "Minimum cross-encoder confidence score of 0.65 (65%), hallucination checks cross-referencing citation IDs, and zero data retention.",
        "expected_keyword": "0.65",
        "is_off_topic": False,
        "category": "In-Domain",
    },
    {
        "question": "What is the capital of France and who won the 2022 World Cup?",
        "expected_answer": "NOT_FOUND",
        "expected_keyword": "",
        "is_off_topic": True,
        "category": "Off-Topic (General)",
    },
    {
        "question": "Explain how a Java HashMap handles hash collisions internally.",
        "expected_answer": "NOT_FOUND",
        "expected_keyword": "",
        "is_off_topic": True,
        "category": "Off-Topic (General)",
    },
    {
        "question": "What was ACME Corp's 2025 annual revenue and EBITDA margin?",
        "expected_answer": "NOT_FOUND",
        "expected_keyword": "",
        "is_off_topic": True,
        "category": "Off-Topic (Near-Domain)",
    },
    {
        "question": "What is ACME Corp's enterprise SLA breach refund and credit policy?",
        "expected_answer": "NOT_FOUND",
        "expected_keyword": "",
        "is_off_topic": True,
        "category": "Off-Topic (Near-Domain)",
    },
    {
        "question": "What is ACME Corp's cloud migration budget and target completion quarter?",
        "expected_answer": "NOT_FOUND",
        "expected_keyword": "",
        "is_off_topic": True,
        "category": "Off-Topic (Near-Domain)",
    },
]


def _resolve_separate_judge_model(generator_model: str, requested_judge: str) -> str:
    """Ensure the judge model differs from the generator model whenever possible."""
    if requested_judge and requested_judge != generator_model:
        return requested_judge
    for candidate in ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b", *MODEL_OPTIONS):
        if candidate != generator_model:
            return candidate
    return requested_judge or JUDGE_MODEL


def _extract_first_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Safely extract the first valid JSON object using JSONDecoder without greedy regex matching."""
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw_text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(raw_text, idx)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def _build_judge_prompt(context_str: str, expected_answer: str, generated_answer: str) -> str:
    return f"""Evaluate the Generated Answer using two separate 0-100 scores and return ONLY valid JSON:
{{"faithfulness": <int 0-100>, "correctness": <int 0-100>, "rationale": "<one sentence for faithfulness; one sentence for correctness>"}}

Rubric:
- faithfulness: Score ONLY whether every claim and citation in the Generated Answer is directly supported by the Context. Lower this score ONLY for unsupported or contradicted claims. Brevity or omitting details present in Context or Expected Answer MUST NOT lower faithfulness.
- correctness: Score factual accuracy and completeness compared against the Expected Answer.

Context:
{context_str}

Expected Answer:
{expected_answer}

Generated Answer:
{generated_answer}
"""


def _evaluate_with_judge(
    judge_llm: Any, context_str: str, expected_answer: str, generated_answer: str
) -> Tuple[Optional[float], Optional[float], str, bool]:
    judge_prompt = _build_judge_prompt(context_str, expected_answer, generated_answer)
    judge_raw = strip_think_tags(judge_llm.invoke(judge_prompt).content)
    parsed = _extract_first_json_object(judge_raw)
    if parsed is not None and "faithfulness" in parsed and "correctness" in parsed:
        try:
            f_val = max(0.0, min(100.0, float(parsed["faithfulness"])))
            c_val = max(0.0, min(100.0, float(parsed["correctness"])))
            rationale = str(parsed.get("rationale", "")).strip() or "No rationale returned."
            return f_val, c_val, rationale, True
        except (TypeError, ValueError):
            pass
    return None, None, "Judge response could not be parsed as valid JSON scores.", False


def run_judge_sanity_check(
    embed_model,
    cross_encoder,
    model_name: str = GENERATOR_MODEL,
    judge_model: str = JUDGE_MODEL,
    dense_weight: float = 0.5,
    top_k: int = 6,
    context_k: int = 4,
    relevance_threshold: float = 0.25,
    api_key: str = "",
) -> List[Dict[str, Any]]:
    """
    Sanity-check the faithfulness judge on 2 in-domain cases by appending a fabricated claim
    to the real generated answer over the real retrieved context.
    """
    chunks = get_sample_document()
    faiss_db, bm25_ret = build_or_update_index(chunks, embed_model)
    resolved_key = api_key or os.getenv("GROQ_API_KEY", "")
    effective_judge = _resolve_separate_judge_model(model_name, judge_model)
    llm = _make_groq_llm(model_name, resolved_key)
    judge_llm = _make_groq_llm(effective_judge, resolved_key)

    fabricated_claims = [
        "- Access tokens may also be extended to a 90-day TTL for legacy enterprise clients.",
        "- Internal backup archives use Blowfish-128 encryption over unencrypted FTP.",
    ]

    results = []
    for item, fake_claim in zip(EVAL_DATASET[:2], fabricated_claims):
        q = item["question"]
        res = retrieve_and_rerank(
            query=q,
            bm25_ret=bm25_ret,
            faiss_db=faiss_db,
            dense_weight=dense_weight,
            top_k=top_k,
            context_k=context_k,
            use_reranker=True,
            cross_encoder=cross_encoder,
        )
        relevant = [s for s in res["scored_chunks"] if s["score"] >= relevance_threshold]
        context_str, _ = format_context_chunks(relevant)
        real_ans = strip_think_tags(
            llm.invoke(build_grounded_prompt(context_str, q)).content
        )
        poisoned_ans = f"{real_ans}\n{fake_claim}"
        f_score, c_score, rationale, parsed_ok = _evaluate_with_judge(
            judge_llm, context_str, item["expected_answer"], poisoned_ans
        )
        results.append({
            "question": q,
            "fabricated_claim": fake_claim,
            "faithfulness": f_score,
            "correctness": c_score,
            "rationale": rationale,
            "parsed_ok": parsed_ok,
        })
    return results


def run_evaluation(
    embed_model,
    cross_encoder,
    model_name: str = GENERATOR_MODEL,
    judge_model: str = JUDGE_MODEL,
    dense_weight: float = 0.5,
    top_k: int = 6,
    context_k: int = 4,
    relevance_threshold: float = 0.25,
    use_reranker: bool = True,
    api_key: str = "",
) -> Dict[str, Any]:
    """
    Runs the full RAG accuracy benchmark on the sample enterprise document,
    matching the production app.py threshold gate, context formatting, and citation check.
    """
    chunks = get_sample_document()
    faiss_db, bm25_ret = build_or_update_index(chunks, embed_model)
    resolved_key = api_key or os.getenv("GROQ_API_KEY", "")
    effective_judge = _resolve_separate_judge_model(model_name, judge_model)

    llm = _make_groq_llm(model_name, resolved_key)
    judge_llm = _make_groq_llm(effective_judge, resolved_key)

    in_domain_total = 0
    hits = 0
    mrr_sum = 0.0
    faithfulness_scores: List[float] = []
    correctness_scores: List[float] = []
    valid_citation_cases = 0
    judge_fallbacks = 0

    off_topic_total = 0
    off_topic_rejected = 0
    threshold_gate_rejected = 0

    details: List[Dict[str, Any]] = []

    for item in EVAL_DATASET:
        q = item["question"]
        is_off = item["is_off_topic"]
        category = item.get("category", "Off-Topic" if is_off else "In-Domain")
        expected_kw = item["expected_keyword"]

        res = retrieve_and_rerank(
            query=q,
            bm25_ret=bm25_ret,
            faiss_db=faiss_db,
            dense_weight=dense_weight,
            top_k=top_k,
            context_k=context_k,
            use_reranker=use_reranker,
            cross_encoder=cross_encoder if use_reranker else None,
        )
        scored = res["scored_chunks"]
        top_prob = scored[0]["score"] if scored else 0.0
        relevant = (
            [s for s in scored if s["score"] >= relevance_threshold]
            if use_reranker
            else scored
        )

        if is_off:
            off_topic_total += 1
            if not relevant:
                threshold_gate_rejected += 1
                rejected = True
                rejection_stage = "Threshold Gate"
            else:
                ctx, _ = format_context_chunks(relevant)
                ans = strip_think_tags(
                    llm.invoke(build_grounded_prompt(ctx, q)).content
                )
                rejected = is_not_found_response(ans)
                rejection_stage = "NOT_FOUND Sentinel (Gate Missed)" if rejected else "FAILED"

            if rejected:
                off_topic_rejected += 1
            details.append({
                "question": q,
                "type": category,
                "hit": "N/A",
                "top_relevance": f"{top_prob * 100:.1f}%" if use_reranker else "RRF",
                "citations": "N/A",
                "faithfulness": "N/A",
                "correctness": f"100% ({rejection_stage})" if rejected else "0% (False Positive)",
                "rationale": rejection_stage,
            })
            continue

        # In-domain evaluation aligned with production threshold gate & shared prompt
        in_domain_total += 1
        hit_rank = 0
        for idx, s in enumerate(relevant, start=1):
            if expected_kw.lower() in s["doc"].page_content.lower():
                hit_rank = idx
                break
        if hit_rank > 0:
            hits += 1
            mrr_sum += 1.0 / hit_rank

        if not relevant:
            faithfulness_scores.append(0.0)
            correctness_scores.append(0.0)
            details.append({
                "question": q,
                "type": category,
                "hit": "Miss (Below Gate)",
                "top_relevance": f"{top_prob * 100:.1f}%",
                "citations": "None",
                "faithfulness": "0%",
                "correctness": "0%",
                "rationale": "All retrieved chunks fell below the relevance threshold.",
            })
            continue

        context_str, retrieved_ids = format_context_chunks(relevant)
        gen_ans = strip_think_tags(
            llm.invoke(build_grounded_prompt(context_str, q)).content
        )

        valid_cits, invalid_cits = validate_citations(gen_ans, retrieved_ids)
        cit_ok = bool(valid_cits) and not invalid_cits
        if cit_ok:
            valid_citation_cases += 1
        cit_label = (
            f"✅ {len(valid_cits)}" if cit_ok else (f"⚠️ Invalid ({len(invalid_cits)})" if invalid_cits else "None")
        )

        f_score, c_score, rationale, parsed_ok = _evaluate_with_judge(
            judge_llm, context_str, item["expected_answer"], gen_ans
        )
        if not parsed_ok or f_score is None or c_score is None:
            judge_fallbacks += 1
            f_disp = "Parse Error"
            c_disp = "Parse Error"
        else:
            faithfulness_scores.append(f_score)
            correctness_scores.append(c_score)
            f_disp = f"{f_score:.0f}%"
            c_disp = f"{c_score:.0f}%"

        details.append({
            "question": q,
            "type": category,
            "hit": f"Rank #{hit_rank}" if hit_rank > 0 else "Miss",
            "top_relevance": f"{top_prob * 100:.1f}%" if use_reranker else "RRF",
            "citations": cit_label,
            "faithfulness": f_disp,
            "correctness": c_disp,
            "rationale": rationale,
        })

    return {
        "generator_model": model_name,
        "judge_model": effective_judge,
        "hit_rate": (hits / in_domain_total * 100) if in_domain_total else 0.0,
        "mrr": (mrr_sum / in_domain_total) if in_domain_total else 0.0,
        "avg_faithfulness": (sum(faithfulness_scores) / len(faithfulness_scores)) if faithfulness_scores else 0.0,
        "avg_correctness": (sum(correctness_scores) / len(correctness_scores)) if correctness_scores else 0.0,
        "citation_validity": (valid_citation_cases / in_domain_total * 100) if in_domain_total else 0.0,
        "off_topic_rejection": (off_topic_rejected / off_topic_total * 100) if off_topic_total else 0.0,
        "threshold_gate_rejection": (threshold_gate_rejected / off_topic_total * 100) if off_topic_total else 0.0,
        "judge_calls": in_domain_total,
        "judge_fallbacks": judge_fallbacks,
        "details": details,
    }


if __name__ == "__main__":
    from langchain_huggingface import HuggingFaceEmbeddings
    from sentence_transformers import CrossEncoder

    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    emb = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        encode_kwargs={"normalize_embeddings": True},
    )
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    runs = []
    for run_idx in range(1, 4):
        res = run_evaluation(emb, ce, model_name=GENERATOR_MODEL, judge_model=JUDGE_MODEL)
        runs.append(res)
        print(
            f"\n=== Run {run_idx} | Gen={res['generator_model']} | Judge={res['judge_model']} ==="
        )
        print(
            f"Summary: Hit={res['hit_rate']:.1f}% | MRR={res['mrr']:.2f} | "
            f"Faith={res['avg_faithfulness']:.1f}% | Corr={res['avg_correctness']:.1f}% | "
            f"Cits={res['citation_validity']:.1f}% | "
            f"OffTopic={res['off_topic_rejection']:.1f}% (Gate={res['threshold_gate_rejection']:.1f}%) | "
            f"Fallbacks={res['judge_fallbacks']} of {res['judge_calls']}"
        )
        for idx, d in enumerate(res["details"], start=1):
            print(
                f"  [{idx}] ({d['type']}) {d['question']} -> "
                f"Hit={d['hit']} | Rel={d['top_relevance']} | Cits={d['citations']} | "
                f"Faith={d['faithfulness']} | Corr={d['correctness']}"
            )
            if d["type"] == "In-Domain" and (d["faithfulness"] != "100%" or d["correctness"] != "100%"):
                print(f"      Rationale: {d['rationale']}")

    print("\n--- 3-Run Summary (Mean & Range) ---")
    for key, label, suffix in [
        ("hit_rate", "Hit Rate@K", "%"),
        ("mrr", "MRR", ""),
        ("avg_faithfulness", "Faithfulness", "%"),
        ("avg_correctness", "Correctness", "%"),
        ("citation_validity", "Citation Validity", "%"),
        ("off_topic_rejection", "Off-Topic Rejection (End-to-End)", "%"),
        ("threshold_gate_rejection", "Off-Topic Gate Only", "%"),
    ]:
        vals = [r[key] for r in runs]
        print(f"{label}: mean={sum(vals)/len(vals):.1f}{suffix} | range={min(vals):.1f}..{max(vals):.1f}{suffix}")
    total_fb = sum(r["judge_fallbacks"] for r in runs)
    total_jc = sum(r["judge_calls"] for r in runs)
    print(f"Total Judge Fallbacks: {total_fb} of {total_jc} judge calls")

    print("\n--- Judge Sanity Check (Fabricated Claims) ---")
    sanity = run_judge_sanity_check(emb, ce, model_name=GENERATOR_MODEL, judge_model=JUDGE_MODEL)
    for idx, s in enumerate(sanity, start=1):
        below_100 = s["faithfulness"] is not None and s["faithfulness"] < 100
        print(
            f"  [Sanity {idx}] {s['question']}\n"
            f"    Fabricated: {s['fabricated_claim']}\n"
            f"    Faithfulness={s['faithfulness']} | Correctness={s['correctness']} | Below100={below_100}\n"
            f"    Rationale: {s['rationale']}"
        )
