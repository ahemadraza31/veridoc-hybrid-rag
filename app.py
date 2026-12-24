import html
import os
import re
import time
import uuid
from typing import List, Dict, Any, Tuple, Optional
import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

from ingest import process_uploaded_files, get_sample_document
from retrieval import (
    build_or_update_index,
    retrieve_and_rerank,
    validate_citations,
    is_not_found_response,
    format_context_chunks,
)
from llm_utils import (
    DEFAULT_MODEL,
    MODEL_OPTIONS,
    resolve_secret_key,
    invoke_with_fallback,
    start_stream_with_fallback,
    sanitize_error_message,
)
from storage import (
    SESSION_ID_RE,
    save_persisted_state,
    save_chat_history,
    load_persisted_state,
    clear_index_state,
    clear_persisted_state,
    purge_old_sessions,
)
from eval_suite import run_evaluation, JUDGE_MODEL
from prompts import build_grounded_prompt

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEMO_DOC_NAME = "ACME_Enterprise_Arch_2026.pdf"
MAX_TOTAL_CHUNKS = 2500

# Load local .env if present
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

st.set_page_config(
    page_title="VeriDoc AI — Enterprise Hybrid RAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _resolve_groq_key() -> str:
    try:
        secrets_obj = st.secrets
    except Exception:
        secrets_obj = None
    return resolve_secret_key(
        env_value=os.getenv("GROQ_API_KEY", ""),
        secrets_obj=secrets_obj,
        session_value=st.session_state.get("user_groq_key", ""),
        key_name="GROQ_API_KEY",
    )


groq_api_key = _resolve_groq_key()

# ----------------- MODERN ENTERPRISE UI STYLING -----------------
st.markdown(
    """
<style>
    /* Clean page layout & breathing room below Streamlit header */
    .block-container {
        padding-top: 3.4rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1180px;
    }

    /* Hide default Streamlit hamburger & footer clutter */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    /* Hero Banner */
    .hero-shell {
        padding: 1.35rem 1.55rem 1.2rem 1.55rem;
        border-radius: 14px;
        border: 1px solid rgba(99, 102, 241, 0.28);
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.14) 0%, rgba(15, 23, 42, 0.35) 55%, rgba(14, 165, 233, 0.10) 100%);
        margin-bottom: 1.0rem;
    }
    .hero-eyebrow {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #818CF8;
        background: rgba(99, 102, 241, 0.14);
        border: 1px solid rgba(99, 102, 241, 0.32);
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 0.5rem;
    }
    .hero-title {
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        line-height: 1.15;
        margin: 0 0 0.3rem 0;
    }
    .hero-sub {
        font-size: 0.96rem;
        opacity: 0.80;
        margin: 0 0 0.9rem 0;
        line-height: 1.45;
    }

    /* Status Pill Strip */
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 7px;
        align-items: center;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 600;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: rgba(148, 163, 184, 0.10);
    }
    .pill-ready {
        border-color: rgba(16, 185, 129, 0.45);
        background: rgba(16, 185, 129, 0.13);
        color: #34D399;
    }
    .pill-idle {
        border-color: rgba(245, 158, 11, 0.42);
        background: rgba(245, 158, 11, 0.12);
        color: #FBBF24;
    }
    .pill-accent {
        border-color: rgba(99, 102, 241, 0.40);
        background: rgba(99, 102, 241, 0.13);
        color: #A5B4FC;
    }

    /* Segmented Radio Nav */
    div[role="radiogroup"] {
        gap: 0.45rem !important;
        background: rgba(148, 163, 184, 0.08);
        padding: 5px;
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.20);
        width: fit-content;
    }
    div[role="radiogroup"] label {
        padding: 0.32rem 0.85rem !important;
        border-radius: 7px !important;
        margin: 0 !important;
        transition: background 0.15s ease;
    }

    /* Onboarding Cards */
    .step-card {
        padding: 1.0rem 1.1rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        background: rgba(148, 163, 184, 0.06);
        height: 100%;
    }
    .step-num {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #818CF8;
        margin-bottom: 0.3rem;
    }
    .step-title {
        font-size: 0.98rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .step-desc {
        font-size: 0.85rem;
        opacity: 0.78;
        line-height: 1.45;
    }

    /* Grounding Source Cards */
    .chunk-card {
        padding: 12px 15px;
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-left: 3px solid #6366F1;
        background: rgba(148, 163, 184, 0.07);
        margin-bottom: 10px;
        font-size: 0.89rem;
        line-height: 1.5;
    }
    .chunk-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 6px;
        margin-bottom: 7px;
        font-size: 0.81rem;
    }
    .chunk-id-tag {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.78rem;
        padding: 2px 7px;
        border-radius: 5px;
        background: rgba(148, 163, 184, 0.14);
    }
    .score-pill {
        font-weight: 700;
        font-size: 0.76rem;
        padding: 2px 8px;
        border-radius: 999px;
    }
    .score-high { background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.35); }
    .score-mid  { background: rgba(245, 158, 11, 0.16); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.35); }
    .score-low  { background: rgba(148, 163, 184, 0.16); color: #94A3B8; border: 1px solid rgba(148, 163, 184, 0.30); }

    /* Inspector Cards */
    .insp-card {
        padding: 10px 12px;
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        background: rgba(148, 163, 184, 0.06);
        margin-bottom: 9px;
        font-size: 0.84rem;
        line-height: 1.45;
    }
    .insp-rank {
        font-weight: 700;
        color: #818CF8;
        margin-right: 5px;
    }
    .insp-status {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 1px 7px;
        border-radius: 999px;
        margin-left: 4px;
    }
    .st-kept { background: rgba(16, 185, 129, 0.16); color: #34D399; }
    .st-drop { background: rgba(239, 68, 68, 0.15); color: #F87171; }
    .st-cut  { background: rgba(148, 163, 184, 0.18); color: #94A3B8; }

    /* Answer Footer Telemetry Bar */
    .meta-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 0.45rem;
        margin-bottom: 0.25rem;
    }
    .meta-chip {
        font-size: 0.75rem;
        padding: 2px 8px;
        border-radius: 6px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        background: rgba(148, 163, 184, 0.08);
        opacity: 0.88;
    }
    .meta-ok { border-color: rgba(16, 185, 129, 0.38); color: #34D399; background: rgba(16, 185, 129, 0.10); }
    .meta-warn { border-color: rgba(245, 158, 11, 0.40); color: #FBBF24; background: rgba(245, 158, 11, 0.10); }

    /* Sidebar Brand */
    .sidebar-brand {
        font-size: 1.15rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 0.1rem;
    }
    .sidebar-sub {
        font-size: 0.78rem;
        opacity: 0.68;
        margin-bottom: 0.8rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------- CACHED MODELS & MAINTENANCE -----------------
@st.cache_resource(show_spinner="Loading MiniLM Embeddings (normalized)...")
def get_embedding_model():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True},
    )


@st.cache_resource(show_spinner="Loading Cross-Encoder Reranker...")
def get_cross_encoder():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


@st.cache_resource(ttl=86400)
def _run_scheduled_purge() -> int:
    try:
        return purge_old_sessions(max_age_days=7)
    except Exception:
        return 0


# ----------------- SESSION INITIALIZATION -----------------
if "session_id" not in st.session_state:
    raw_sid = str(st.query_params.get("sid", "")).strip()
    if SESSION_ID_RE.fullmatch(raw_sid):
        valid_sid = raw_sid
    else:
        valid_sid = uuid.uuid4().hex[:16]
    st.session_state.session_id = valid_sid
    st.query_params["sid"] = valid_sid

_run_scheduled_purge()

if "initialized" not in st.session_state:
    st.session_state.chat_history = []
    st.session_state.faiss_store = None
    st.session_state.bm25_retriever = None
    st.session_state.all_documents = []
    st.session_state.indexed_files = []
    st.session_state.dense_weight = 0.5
    st.session_state.last_inspection = None
    st.session_state.eval_results = None
    st.session_state.pending_query = None

    embed_model = get_embedding_model()
    faiss_db, chunks, files, d_weight, chat_hist, warn_msg = load_persisted_state(
        st.session_state.session_id,
        embed_model,
        expected_embedding_model=EMBEDDING_MODEL_NAME,
    )
    st.session_state.startup_warning = warn_msg

    if faiss_db is not None and chunks:
        _, bm25_ret = build_or_update_index(
            chunks, embed_model, existing_faiss=faiss_db
        )
        st.session_state.faiss_store = faiss_db
        st.session_state.bm25_retriever = bm25_ret
        st.session_state.all_documents = chunks
        st.session_state.indexed_files = files
        st.session_state.dense_weight = d_weight

    st.session_state.chat_history = chat_hist
    st.session_state.initialized = True


# ----------------- UI HELPERS -----------------
def _format_snippet_html(text: str) -> str:
    """Clean markdown headers and join lines cleanly without smashing headings into body text."""
    lines = []
    for raw_line in str(text).splitlines():
        cleaned = re.sub(r"^#+\s*", "", raw_line).strip()
        if cleaned:
            lines.append(html.escape(cleaned))
    return " &middot; ".join(lines)


def _score_pill_class(score_str: str) -> str:
    if score_str.endswith("%"):
        try:
            val = float(score_str.rstrip("%"))
            if val >= 70.0:
                return "score-high"
            if val >= 40.0:
                return "score-mid"
        except ValueError:
            pass
    return "score-low"


def render_source_cards(sources: List[Dict[str, Any]]):
    for src in sources:
        safe_source = html.escape(str(src["source"]))
        safe_id = html.escape(str(src["chunk_id"]))
        score_raw = str(src["score"])
        safe_score = html.escape(score_raw)
        score_cls = _score_pill_class(score_raw)
        safe_snippet = _format_snippet_html(src["snippet"])
        st.markdown(
            f"""
            <div class="chunk-card">
                <div class="chunk-header">
                    <div>
                        <strong>📄 {safe_source}</strong> &nbsp;
                        <span class="chunk-id-tag">{safe_id}</span>
                    </div>
                    <span class="score-pill {score_cls}">Relevance: {safe_score}</span>
                </div>
                <div style="opacity: 0.90;">"{safe_snippet}"</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_message_footer(
    metrics: Dict[str, Any],
    cit_info: str = "",
    used_model: str = "",
    fallback_notice: Optional[str] = None,
):
    chips = [
        f'<span class="meta-chip">⏱️ Retrieval {metrics.get("retrieval_ms", 0)}ms</span>',
        f'<span class="meta-chip">🎯 Rerank {metrics.get("rerank_ms", 0)}ms</span>',
    ]
    if metrics.get("prep_ms", 0) > 0:
        chips.append(f'<span class="meta-chip">🔄 Prep {metrics["prep_ms"]}ms</span>')
    chips.append(f'<span class="meta-chip">⚡ Gen {metrics.get("gen_ms", 0)}ms</span>')
    chips.append(f'<span class="meta-chip">Total {metrics.get("total_ms", 0)}ms</span>')

    if used_model:
        chips.append(f'<span class="meta-chip">🤖 {html.escape(used_model)}</span>')
    if fallback_notice:
        chips.append(f'<span class="meta-chip meta-warn">🔀 {html.escape(fallback_notice)}</span>')
    if cit_info:
        cls = "meta-ok" if cit_info.startswith("✅") else ("meta-warn" if cit_info.startswith("⚠️") else "")
        chips.append(f'<span class="meta-chip {cls}">{html.escape(cit_info)}</span>')

    st.markdown(f'<div class="meta-strip">{"".join(chips)}</div>', unsafe_allow_html=True)


def _prepare_recent_history(history: List[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Return last 6 messages as ('human'|'assistant', clipped_text), stripping fallback notices."""
    turns: List[Tuple[str, str]] = []
    for m in history[-6:]:
        role = m.get("role", "user")
        content = str(m.get("content", ""))
        if role == "assistant":
            content = re.sub(
                r"^(?:>\s*)?(?:ℹ️|⚠️)?\s*\*{0,2}Note:\*{0,2}[^\n]*(?:\n+|$)",
                "",
                content.lstrip(),
            ).lstrip()
            turns.append(("assistant", content[:700]))
        else:
            turns.append(("human", content[:300]))
    return turns


def rewrite_followup_query(
    preferred_model: str,
    temperature: float,
    api_key: str,
    query: str,
    history: List[Dict[str, Any]],
) -> Tuple[str, Optional[str]]:
    """Rewrite follow-up questions into standalone queries using recent conversation turns."""
    turns = _prepare_recent_history(history)
    if not turns:
        return query, None
    conv_text = "\n".join(
        f"{'USER' if r == 'human' else 'ASSISTANT'}: {c}" for r, c in turns
    )
    prompt = (
        "Given the recent conversation and a follow-up question, rewrite the follow-up into a clear, "
        "standalone search query. If it is already standalone, return it unchanged. Output ONLY the query.\n\n"
        f"Conversation:\n{conv_text}\n\nFollow-up: {query}"
    )
    try:
        rewritten, _, fb_notice = invoke_with_fallback(
            prompt, preferred_model=preferred_model, temperature=min(temperature, 0.1), api_key=api_key
        )
        cleaned = rewritten.strip().strip('"').strip("'")
        return (cleaned or query), fb_notice
    except Exception:
        return query, None


def export_chat_markdown(history: List[Dict[str, Any]]) -> str:
    lines = ["# VeriDoc AI — Session Transcript\n"]
    for m in history:
        role = "User" if m["role"] == "user" else "VeriDoc AI"
        lines.append(f"### {role}\n{m['content']}\n")
        if m.get("sources"):
            lines.append("**Verified Sources:**")
            for s in m["sources"]:
                lines.append(f"- `{s['chunk_id']}` ({s['score']}): {s['snippet']}")
        lines.append("\n---\n")
    return "\n".join(lines)


def _index_demo_document(dense_weight_val: float) -> Tuple[bool, str]:
    if DEMO_DOC_NAME in st.session_state.indexed_files:
        return False, f"`{DEMO_DOC_NAME}` is already indexed."
    sample_chunks = get_sample_document()
    embed_model = get_embedding_model()
    combined_chunks = st.session_state.all_documents + sample_chunks
    combined_files = st.session_state.indexed_files + [DEMO_DOC_NAME]
    faiss_db, bm25_ret = build_or_update_index(
        chunks=combined_chunks,
        embed_model=embed_model,
        existing_faiss=st.session_state.faiss_store,
        new_chunks=sample_chunks,
    )
    st.session_state.all_documents = combined_chunks
    st.session_state.indexed_files = combined_files
    st.session_state.faiss_store = faiss_db
    st.session_state.bm25_retriever = bm25_ret
    st.session_state.startup_warning = None
    save_persisted_state(
        st.session_state.session_id,
        faiss_db,
        combined_chunks,
        combined_files,
        dense_weight_val,
        embedding_model=EMBEDDING_MODEL_NAME,
    )
    return True, f"Loaded `{DEMO_DOC_NAME}` ({len(sample_chunks)} chunks)."


# ----------------- SIDEBAR CONTROL DECK -----------------
with st.sidebar:
    st.markdown('<div class="sidebar-brand">⚡ VeriDoc AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">Enterprise Hybrid RAG Control Deck</div>', unsafe_allow_html=True)

    if not groq_api_key:
        entered_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Set GROQ_API_KEY in Streamlit Secrets or paste one here for this session.",
        )
        if entered_key:
            st.session_state.user_groq_key = entered_key.strip()
            groq_api_key = entered_key.strip()
        else:
            st.warning("Add `GROQ_API_KEY` in Streamlit Secrets or paste above to enable answers.")

    selected_model = st.selectbox(
        "Inference Model (Groq)",
        MODEL_OPTIONS,
        index=MODEL_OPTIONS.index(DEFAULT_MODEL),
        help="Automatic rate-limit fallback switches seamlessly to the next model if 429 occurs.",
    )
    st.caption("🔀 Automatic 429 rate-limit fallback enabled")

    strict_mode = st.toggle(
        "Strict Document-Only Mode",
        value=False,
        help="When ON, off-topic questions are refused instead of falling back to general AI.",
    )

    st.divider()
    st.markdown("#### 📂 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload Documents (max 15 MB)",
        type=["pdf", "docx", "txt", "csv"],
        accept_multiple_files=True,
    )

    col_idx, col_demo = st.columns(2)
    with col_idx:
        index_clicked = st.button("🚀 Index Files", use_container_width=True, type="primary")
    with col_demo:
        demo_clicked = st.button("📋 Demo Doc", use_container_width=True)

    with st.expander("🎛️ Retrieval & Model Tuning", expanded=False):
        dense_weight = st.slider(
            "Hybrid Ratio (0 = BM25 · 1 = FAISS)",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state.dense_weight),
            step=0.1,
            help="Controls weighted Reciprocal Rank Fusion (RRF) candidate selection.",
        )
        st.session_state.dense_weight = dense_weight

        use_reranker = st.toggle("Cross-Encoder Re-Ranking", value=True)
        relevance_threshold = (
            st.slider(
                "Min Relevance Score (%)",
                min_value=5,
                max_value=80,
                value=25,
                step=5,
                disabled=not use_reranker,
                help="Chunks below this Cross-Encoder relevance score are filtered out.",
            )
            / 100.0
        )
        top_k = st.slider("Candidates per Retriever (Top-K)", 2, 12, 6)
        context_k = st.slider("Context Chunks Sent to LLM", 1, 8, 4)
        temperature = st.slider("Temperature", 0.0, 0.7, 0.1, 0.05)
        use_hyde = st.toggle(
            "HyDE Query Expansion",
            value=False,
            help="Generates a hypothetical answer passage for dense FAISS retrieval.",
        )

    if index_clicked:
        if uploaded_files:
            with st.spinner("Parsing, embedding & persisting..."):
                existing_set = set(st.session_state.indexed_files)
                new_chunks, newly_indexed, msgs = process_uploaded_files(
                    uploaded_files,
                    existing_files=existing_set,
                    max_total_chunks=MAX_TOTAL_CHUNKS,
                    current_chunk_count=len(st.session_state.all_documents),
                )
                for msg in msgs:
                    st.warning(msg)

                if new_chunks:
                    embed_model = get_embedding_model()
                    combined_chunks = st.session_state.all_documents + new_chunks
                    combined_files = st.session_state.indexed_files + newly_indexed
                    faiss_db, bm25_ret = build_or_update_index(
                        chunks=combined_chunks,
                        embed_model=embed_model,
                        existing_faiss=st.session_state.faiss_store,
                        new_chunks=new_chunks,
                    )
                    st.session_state.all_documents = combined_chunks
                    st.session_state.indexed_files = combined_files
                    st.session_state.faiss_store = faiss_db
                    st.session_state.bm25_retriever = bm25_ret
                    st.session_state.startup_warning = None
                    save_persisted_state(
                        st.session_state.session_id,
                        faiss_db,
                        combined_chunks,
                        combined_files,
                        dense_weight,
                        embedding_model=EMBEDDING_MODEL_NAME,
                    )
                    st.success(f"Added {len(new_chunks)} chunks from {len(newly_indexed)} file(s).")
        else:
            st.warning("Upload at least one document first.")

    if demo_clicked:
        with st.spinner("Indexing demo document..."):
            ok, msg = _index_demo_document(dense_weight)
            if ok:
                st.success(msg)
            else:
                st.info(msg)

    # Granular Per-Document Delete (preserves chat history when removing the last file)
    if st.session_state.indexed_files:
        st.markdown("**Indexed Files**")
        for fname in list(st.session_state.indexed_files):
            c1, c2 = st.columns([5, 1])
            c1.caption(f"📄 {fname}")
            if c2.button("✖", key=f"del_{fname}", help=f"Remove {fname}"):
                remaining_chunks = [
                    d for d in st.session_state.all_documents
                    if d.metadata.get("source_name") != fname
                ]
                remaining_files = [f for f in st.session_state.indexed_files if f != fname]
                st.session_state.all_documents = remaining_chunks
                st.session_state.indexed_files = remaining_files
                if remaining_chunks:
                    embed_model = get_embedding_model()
                    faiss_db, bm25_ret = build_or_update_index(remaining_chunks, embed_model)
                    st.session_state.faiss_store = faiss_db
                    st.session_state.bm25_retriever = bm25_ret
                    save_persisted_state(
                        st.session_state.session_id,
                        faiss_db,
                        remaining_chunks,
                        remaining_files,
                        dense_weight,
                        embedding_model=EMBEDDING_MODEL_NAME,
                    )
                else:
                    st.session_state.faiss_store = None
                    st.session_state.bm25_retriever = None
                    st.session_state.last_inspection = None
                    clear_index_state(st.session_state.session_id)
                st.rerun()

    st.divider()
    if st.session_state.chat_history:
        st.download_button(
            "⬇️ Export Transcript (.md)",
            data=export_chat_markdown(st.session_state.chat_history),
            file_name="veridoc_transcript.md",
            mime="text/markdown",
            use_container_width=True,
        )

    if st.button("🗑️ Reset Session", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.faiss_store = None
        st.session_state.bm25_retriever = None
        st.session_state.all_documents = []
        st.session_state.indexed_files = []
        st.session_state.last_inspection = None
        st.session_state.eval_results = None
        st.session_state.startup_warning = None
        st.session_state.pending_query = None
        clear_persisted_state(st.session_state.session_id)
        st.rerun()


# ----------------- MAIN HERO HEADER -----------------
has_index = st.session_state.faiss_store is not None and st.session_state.bm25_retriever is not None
dense_pct = int(round(dense_weight * 100))
sparse_pct = 100 - dense_pct

if has_index:
    corpus_pill = (
        f'<span class="status-pill pill-ready">● Ready · '
        f'{len(st.session_state.indexed_files)} file(s) · '
        f'{len(st.session_state.all_documents)} chunks</span>'
    )
else:
    corpus_pill = '<span class="status-pill pill-idle">○ No documents indexed</span>'

st.markdown(
    f"""
    <div class="hero-shell">
        <div class="hero-eyebrow">Hybrid RAG · Cross-Encoder Reranking · Verified Citations</div>
        <div class="hero-title">⚡ VeriDoc AI</div>
        <div class="hero-sub">
            Ask questions over enterprise PDFs, Word docs, CSVs, and text files with weighted FAISS + BM25 search,
            relevance-score gating, and verified inline citations.
        </div>
        <div class="pill-row">
            {corpus_pill}
            <span class="status-pill pill-accent">🤖 {html.escape(selected_model)} · Auto-Fallback</span>
            <span class="status-pill">⚖️ {dense_pct}% FAISS / {sparse_pct}% BM25</span>
            <span class="status-pill">🎯 Reranker: {"ON" if use_reranker else "OFF"}</span>
            <span class="status-pill">🔒 Strict: {"ON" if strict_mode else "OFF"}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.get("startup_warning"):
    st.warning(st.session_state.startup_warning)

active_view = st.radio(
    "Navigation",
    ["💬 Chat & Q&A", "🔍 Retrieval Inspector", "📊 Accuracy & Eval"],
    horizontal=True,
    label_visibility="collapsed",
)

# ================= TAB 1: CHAT & Q&A =================
if active_view == "💬 Chat & Q&A":
    typed_query = st.chat_input("Ask a question about your documents...")
    user_query = typed_query or st.session_state.pop("pending_query", None)

    # Modern Welcome / Quick-Start Canvas when conversation is empty
    if not st.session_state.chat_history and not user_query:
        st.markdown("")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                """
                <div class="step-card">
                    <div class="step-num">01 · Hybrid Search</div>
                    <div class="step-title">FAISS + BM25 Fusion</div>
                    <div class="step-desc">Combines semantic embeddings with exact keyword matching via weighted Reciprocal Rank Fusion.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                """
                <div class="step-card">
                    <div class="step-num">02 · Relevance Gate</div>
                    <div class="step-title">Cross-Encoder Rerank</div>
                    <div class="step-desc">Scores every candidate passage jointly with your query and filters low-relevance distractors.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                """
                <div class="step-card">
                    <div class="step-num">03 · Grounded Proof</div>
                    <div class="step-title">Verified Citations</div>
                    <div class="step-desc">Validates every inline chunk ID against retrieved passages and handles off-topic queries safely.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("")
        if not has_index:
            cta_left, cta_mid, cta_right = st.columns([1.2, 2.0, 1.2])
            with cta_mid:
                if st.button(
                    "📋 Load Demo Enterprise Doc (ACME 2026 Architecture)",
                    use_container_width=True,
                    type="primary",
                ):
                    with st.spinner("Indexing ACME Enterprise Architecture doc..."):
                        _index_demo_document(dense_weight)
                    st.rerun()
                st.caption("Or upload your own PDF, DOCX, TXT, or CSV files from the sidebar.")
        else:
            st.markdown("**Try a sample question:**")
            if DEMO_DOC_NAME in st.session_state.indexed_files and len(st.session_state.indexed_files) == 1:
                starters = [
                    "What OAuth 2.0 flow and token expiration TTLs does ACME Corp mandate?",
                    "How must developers resolve N+1 query spikes in Spring Boot & Hibernate?",
                    "What was ACME Corp's 2025 annual revenue and EBITDA margin?",
                ]
            else:
                starters = [
                    "Summarize the main policies and technical requirements in these documents.",
                    "List the most important numbers, SLAs, or deadlines mentioned.",
                    "What risks, limitations, or guardrails are highlighted?",
                ]
            scols = st.columns(3)
            for idx, q_text in enumerate(starters):
                if scols[idx].button(q_text, key=f"starter_{idx}", use_container_width=True):
                    st.session_state.pending_query = q_text
                    st.rerun()

    chat_container = st.container()
    with chat_container:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if "metrics" in message:
                    render_message_footer(
                        message["metrics"],
                        cit_info=message.get("citation_check", ""),
                        used_model=message.get("used_model", ""),
                        fallback_notice=message.get("fallback_notice"),
                    )
                if message.get("sources"):
                    with st.expander(f"🔎 Grounding Sources ({len(message['sources'])} relevant chunk(s))"):
                        render_source_cards(message["sources"])

    if user_query:
        with chat_container:
            with st.chat_message("user"):
                st.markdown(user_query)
            assistant_slot = st.chat_message("assistant")

        with assistant_slot:
            try:
                if not groq_api_key:
                    raise ValueError("Groq API key is missing. Add it in Streamlit Secrets or the sidebar.")

                t_start = time.perf_counter()
                used_model = selected_model
                fallback_notice: Optional[str] = None
                prep_ms = 0

                # Case A: No documents indexed
                if not has_index:
                    retrieval_ms = 0
                    rerank_ms = 0
                    sources_data = []
                    cit_badge = ""

                    if strict_mode:
                        answer_content = (
                            "🔒 **Strict Mode:** No documents are currently indexed. "
                            "Upload a document or click **Load Demo Enterprise Doc** first."
                        )
                        st.markdown(answer_content)
                        gen_ms = 0
                    else:
                        notice = "ℹ️ **Note:** No documents are currently indexed, so here is a general AI answer:\n\n"
                        st.markdown(notice)
                        t_gen_start = time.perf_counter()

                        fallback_msgs = _prepare_recent_history(st.session_state.chat_history) + [
                            ("human", user_query)
                        ]
                        stream_iter, used_model, fallback_notice = start_stream_with_fallback(
                            fallback_msgs,
                            preferred_model=selected_model,
                            temperature=temperature,
                            api_key=groq_api_key,
                        )
                        streamed_body = str(st.write_stream(stream_iter)).strip()
                        if not streamed_body:
                            raise ValueError("Model returned an empty response.")
                        answer_content = notice + streamed_body
                        gen_ms = int((time.perf_counter() - t_gen_start) * 1000)

                # Case B: Documents indexed -> Rewrite + Hybrid Search + Cross-Encoder Gate + Grounded LLM
                else:
                    t_prep_start = time.perf_counter()
                    standalone_query, rw_notice = rewrite_followup_query(
                        preferred_model=selected_model,
                        temperature=temperature,
                        api_key=groq_api_key,
                        query=user_query,
                        history=st.session_state.chat_history,
                    )
                    if rw_notice:
                        fallback_notice = rw_notice

                    dense_query = None
                    if use_hyde:
                        dense_query, used_model, hyde_notice = invoke_with_fallback(
                            f"Write a concise technical passage answering: '{standalone_query}'",
                            preferred_model=selected_model,
                            temperature=temperature,
                            api_key=groq_api_key,
                        )
                        if hyde_notice:
                            fallback_notice = hyde_notice
                    prep_ms = int((time.perf_counter() - t_prep_start) * 1000)

                    ret_out = retrieve_and_rerank(
                        query=standalone_query,
                        bm25_ret=st.session_state.bm25_retriever,
                        faiss_db=st.session_state.faiss_store,
                        dense_weight=dense_weight,
                        top_k=top_k,
                        context_k=context_k,
                        use_reranker=use_reranker,
                        cross_encoder=get_cross_encoder() if use_reranker else None,
                        dense_query=dense_query,
                    )
                    retrieval_ms = ret_out["retrieval_ms"]
                    rerank_ms = ret_out["rerank_ms"]

                    scored_chunks = ret_out["scored_chunks"]
                    if use_reranker:
                        relevant_chunks = [
                            s for s in scored_chunks if s["score"] >= relevance_threshold
                        ]
                    else:
                        relevant_chunks = scored_chunks

                    kept_ids = {s["doc"].metadata.get("chunk_id") for s in relevant_chunks}
                    st.session_state.last_inspection = {
                        "query": standalone_query,
                        "used_hyde": use_hyde,
                        "use_reranker": use_reranker,
                        "relevance_threshold": relevance_threshold,
                        "context_k": context_k,
                        "retrieval_ms": retrieval_ms,
                        "rerank_ms": rerank_ms,
                        "bm25_docs": ret_out["bm25_docs"],
                        "faiss_docs_with_scores": ret_out["faiss_docs_with_scores"],
                        "all_scored": ret_out["all_scored"],
                        "kept_ids": kept_ids,
                    }

                    t_gen_start = time.perf_counter()
                    if not relevant_chunks:
                        sources_data = []
                        cit_badge = ""
                        if strict_mode:
                            answer_content = (
                                "🔒 **Strict Mode:** Your uploaded documents do not contain relevant information "
                                "for this query (no chunks met the relevance threshold)."
                            )
                            st.markdown(answer_content)
                        else:
                            notice = (
                                "> ⚠️ **Note:** Your uploaded documents do not contain information about this query. "
                                "Here is a general AI answer:\n\n"
                            )
                            st.markdown(notice)

                            fallback_msgs = _prepare_recent_history(st.session_state.chat_history) + [
                                ("human", user_query)
                            ]
                            stream_iter, used_model, fb_notice = start_stream_with_fallback(
                                fallback_msgs,
                                preferred_model=selected_model,
                                temperature=temperature,
                                api_key=groq_api_key,
                            )
                            if fb_notice:
                                fallback_notice = fb_notice
                            streamed_body = str(st.write_stream(stream_iter)).strip()
                            if not streamed_body:
                                raise ValueError("Model returned an empty response.")
                            answer_content = notice + streamed_body
                    else:
                        context_str, retrieved_ids = format_context_chunks(relevant_chunks)
                        sources_data = []
                        for rank_idx, item in enumerate(relevant_chunks, start=1):
                            doc = item["doc"]
                            prob = item["score"]
                            c_id = doc.metadata.get("chunk_id", "Unknown")
                            src_name = doc.metadata.get("source_name", "Document")
                            sources_data.append(
                                {
                                    "source": src_name,
                                    "chunk_id": c_id,
                                    "score": f"{prob * 100:.1f}%" if item["logit"] is not None else f"Rank #{rank_idx}",
                                    "snippet": doc.page_content[:240]
                                    + ("..." if len(doc.page_content) > 240 else ""),
                                }
                            )

                        grounded_prompt = build_grounded_prompt(context_str, standalone_query)
                        raw_resp, used_model, gen_notice = invoke_with_fallback(
                            grounded_prompt,
                            preferred_model=selected_model,
                            temperature=temperature,
                            api_key=groq_api_key,
                        )
                        if gen_notice:
                            fallback_notice = gen_notice

                        if is_not_found_response(raw_resp):
                            sources_data = []
                            cit_badge = ""
                            if strict_mode:
                                answer_content = (
                                    "🔒 **Strict Mode:** Your uploaded documents do not contain enough "
                                    "information to answer this query."
                                )
                                st.markdown(answer_content)
                            else:
                                notice = (
                                    "> ⚠️ **Note:** Your uploaded documents do not contain information about this query. "
                                    "Here is a general AI answer:\n\n"
                                )
                                st.markdown(notice)

                                fallback_msgs = _prepare_recent_history(st.session_state.chat_history) + [
                                    ("human", user_query)
                                ]
                                stream_iter, used_model, fb2_notice = start_stream_with_fallback(
                                    fallback_msgs,
                                    preferred_model=selected_model,
                                    temperature=temperature,
                                    api_key=groq_api_key,
                                )
                                if fb2_notice:
                                    fallback_notice = fb2_notice
                                streamed_body = str(st.write_stream(stream_iter)).strip()
                                if not streamed_body:
                                    raise ValueError("Model returned an empty response.")
                                answer_content = notice + streamed_body
                        else:
                            answer_content = raw_resp
                            st.markdown(answer_content)
                            valid_cits, invalid_cits = validate_citations(answer_content, retrieved_ids)
                            if invalid_cits:
                                cit_badge = f"⚠️ Unverified citations: {', '.join(invalid_cits)}"
                            elif valid_cits:
                                cit_badge = f"✅ {len(valid_cits)} citation(s) verified"
                            else:
                                cit_badge = "ℹ️ No citations found in answer"

                    gen_ms = int((time.perf_counter() - t_gen_start) * 1000)

                total_ms = int((time.perf_counter() - t_start) * 1000)
                metrics = {
                    "retrieval_ms": retrieval_ms,
                    "rerank_ms": rerank_ms,
                    "prep_ms": prep_ms,
                    "gen_ms": gen_ms,
                    "total_ms": total_ms,
                }
                render_message_footer(
                    metrics,
                    cit_info=cit_badge,
                    used_model=used_model,
                    fallback_notice=fallback_notice,
                )

                if sources_data:
                    with st.expander(f"🔎 Grounding Sources ({len(sources_data)} relevant chunk(s))"):
                        render_source_cards(sources_data)

                st.session_state.chat_history.append({"role": "user", "content": user_query})
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer_content,
                        "metrics": metrics,
                        "sources": sources_data,
                        "citation_check": cit_badge,
                        "used_model": used_model,
                        "fallback_notice": fallback_notice,
                    }
                )
                save_chat_history(st.session_state.session_id, st.session_state.chat_history)

            except Exception as e:
                st.error(f"Query failed: {sanitize_error_message(e)}")

# ================= TAB 2: RETRIEVAL INSPECTOR =================
elif active_view == "🔍 Retrieval Inspector":
    st.markdown("### 🔍 Hybrid Retrieval Inspector")
    insp = st.session_state.get("last_inspection")
    if not insp:
        st.info(
            "Ask a question against indexed documents in **Chat & Q&A** to inspect side-by-side "
            "BM25, FAISS, and Cross-Encoder rankings here."
        )
    else:
        hyde_tag = " · HyDE ON" if insp.get("used_hyde") else ""
        st.caption(
            f"**Standalone Query:** `{insp['query']}` · "
            f"Retrieval `{insp.get('retrieval_ms', 0)}ms` · "
            f"Rerank `{insp.get('rerank_ms', 0)}ms`{hyde_tag}"
        )
        col_b, col_f, col_r = st.columns(3)
        with col_b:
            st.markdown("#### 🔤 BM25 (Lexical)")
            for i, d in enumerate(insp["bm25_docs"][:6], 1):
                cid = html.escape(str(d.metadata.get("chunk_id")))
                snip = _format_snippet_html(d.page_content[:145]) + "..."
                st.markdown(
                    f'<div class="insp-card"><span class="insp-rank">#{i}</span>'
                    f'<span class="chunk-id-tag">{cid}</span><div style="margin-top:5px;opacity:0.84;">{snip}</div></div>',
                    unsafe_allow_html=True,
                )
        with col_f:
            st.markdown("#### 🧠 FAISS (Semantic)")
            for i, (d, dist) in enumerate(insp["faiss_docs_with_scores"][:6], 1):
                cid = html.escape(str(d.metadata.get("chunk_id")))
                snip = _format_snippet_html(d.page_content[:145]) + "..."
                st.markdown(
                    f'<div class="insp-card"><span class="insp-rank">#{i}</span>'
                    f'<span class="chunk-id-tag">{cid}</span> '
                    f'<span style="font-size:0.76rem;opacity:0.75;">L2 {dist:.3f}</span>'
                    f'<div style="margin-top:5px;opacity:0.84;">{snip}</div></div>',
                    unsafe_allow_html=True,
                )
        with col_r:
            st.markdown("#### 🎯 Reranked Pool")
            all_scored = insp.get("all_scored", [])
            kept_ids = insp.get("kept_ids", set())
            thr = insp.get("relevance_threshold", 0.25)
            ctx_k = insp.get("context_k", 4)
            rerank_on = insp.get("use_reranker", True)

            for i, item in enumerate(all_scored[:6], 1):
                d = item["doc"]
                raw_cid = d.metadata.get("chunk_id")
                cid = html.escape(str(raw_cid))
                score_label = f"Rank #{i}" if item["logit"] is None else f"{item['score']*100:.1f}%"

                if raw_cid in kept_ids:
                    status_html = '<span class="insp-status st-kept">✓ Sent to LLM</span>'
                elif rerank_on and item["score"] < thr:
                    status_html = '<span class="insp-status st-drop">Below Gate</span>'
                elif i > ctx_k:
                    status_html = '<span class="insp-status st-cut">Outside Context-K</span>'
                else:
                    status_html = '<span class="insp-status st-cut">Filtered</span>'

                snip = _format_snippet_html(d.page_content[:145]) + "..."
                st.markdown(
                    f'<div class="insp-card"><span class="insp-rank">#{i}</span>'
                    f'<span class="chunk-id-tag">{cid}</span> '
                    f'<strong>{score_label}</strong>{status_html}'
                    f'<div style="margin-top:5px;opacity:0.84;">{snip}</div></div>',
                    unsafe_allow_html=True,
                )

# ================= TAB 3: ACCURACY & EVAL =================
elif active_view == "📊 Accuracy & Eval":
    st.markdown("### 📊 Automated RAG Accuracy Smoke Test")
    st.write(
        "Evaluates the pipeline across **10 curated cases** (5 in-domain technical questions + "
        "5 off-topic checks: 2 general + 3 near-domain) measuring **Hit Rate@K**, **MRR**, "
        "**Faithfulness**, **Correctness**, **Citation Validity**, and **Off-Topic Rejection**."
    )
    eval_enabled = os.getenv("VERIDOC_ENABLE_EVAL", "").strip() == "1"
    if not eval_enabled:
        st.info("Evaluation runner is gated in public environments (set `VERIDOC_ENABLE_EVAL=1` locally to enable).")
    elif st.button("▶️ Run Accuracy Smoke Test", type="primary"):
        if not groq_api_key:
            st.error("Groq API key is missing. Add it in `.env`, Streamlit Secrets, or the sidebar.")
        else:
            try:
                with st.spinner("Running 10-case RAG evaluation suite..."):
                    results = run_evaluation(
                        embed_model=get_embedding_model(),
                        cross_encoder=get_cross_encoder(),
                        model_name=selected_model,
                        judge_model=JUDGE_MODEL,
                        dense_weight=dense_weight,
                        top_k=top_k,
                        context_k=context_k,
                        relevance_threshold=relevance_threshold,
                        use_reranker=use_reranker,
                        api_key=groq_api_key,
                    )
                    st.session_state.eval_results = results
            except Exception as e:
                st.error(f"Evaluation failed: {sanitize_error_message(e)}")

    if st.session_state.eval_results:
        res = st.session_state.eval_results
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Hit Rate@K", f"{res['hit_rate']:.1f}%")
        c2.metric("MRR", f"{res['mrr']:.2f}")
        c3.metric("Faithfulness", f"{res['avg_faithfulness']:.1f}%")
        c4.metric("Correctness", f"{res['avg_correctness']:.1f}%")
        c5.metric("Citations Valid", f"{res.get('citation_validity', 0.0):.1f}%")
        c6.metric("Off-Topic Reject", f"{res['off_topic_rejection']:.1f}%")
        st.caption(
            f"Generator: `{res['generator_model']}` · Judge: `{res['judge_model']}` · "
            f"Gate-Only Off-Topic Rejection: `{res['threshold_gate_rejection']:.1f}%` · "
            f"Judge Parse Failures: `{res['judge_fallbacks']}/{res['judge_calls']}`"
        )
        st.dataframe(res["details"], use_container_width=True)
