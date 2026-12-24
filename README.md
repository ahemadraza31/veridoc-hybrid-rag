# ⚡ VeriDoc AI — Hybrid RAG Document Q&A Engine

Upload PDF, Word, text, or CSV documents and get fast, source-cited answers backed by hybrid vector + keyword retrieval, Cross-Encoder re-ranking, relevance-score gating, and automatic rate-limit model fallback.

[![Tests](https://github.com/ahemadraza31/veridoc-hybrid-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ahemadraza31/veridoc-hybrid-rag/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#run-it-yourself)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B.svg)](https://streamlit.io)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-brightgreen.svg)](https://veridoc-rag-ahemad.streamlit.app/)

---

## Live Demo

🚀 **[veridoc-rag-ahemad.streamlit.app](https://veridoc-rag-ahemad.streamlit.app/)**

> *Free Streamlit apps sleep when idle. If you see a "wake up" button, click it and wait ~30 seconds. Click **Load Demo Enterprise Doc** on the landing screen to test immediately with one-click sample questions.*

---

## Why I Built This

Reading through 50–100 page technical specs, legal notes, or company policies to verify a single rule is slow, while pasting large files straight into a chat assistant often misses exact terms, mixes unrelated sections, or invents references.

VeriDoc AI combines meaning-based search with exact keyword search, re-scores candidate passages using a Cross-Encoder relevance gate, blocks low-relevance matches from polluting the answer, defends against prompt injection inside uploaded documents, and verifies cited chunk IDs against what was actually retrieved before showing sources.

---

## Architecture

### Ingestion (runs once per upload)

```mermaid
flowchart TB
    A["Upload\n(PDF, DOCX, TXT, CSV)"] --> B["Parse & Clean\n(ingest.py)"]
    B --> C["Chunk Text\n(Recursive Splitter)"]
    C --> D["Embed\n(all-MiniLM-L6-v2)"]
    subgraph Indexing ["Parallel Indexing"]
        direction LR
        E[("FAISS Vector\nIndex")]
        F[("BM25 Keyword\nIndex")]
    end
    D --> E
    C --> F
    E --> G["Persist FAISS + chunks\n(BM25 rebuilt on load)"]
    F --> G
```

Uploads are parsed per file in `ingest.py` (with multi-encoding fallback for `.txt`/`.csv` and upload/chunk limits), scrubbed of temporary paths, assigned citation-safe chunk IDs, and split into overlapping text chunks. Duplicate filenames (both previously indexed and within the same batch) are skipped, new chunks append incrementally to `FAISS`, and `BM25` is rebuilt from persisted chunks on reload without re-embedding.

### Query (runs on every question)

```mermaid
flowchart TB
    Q["User Question\n(+ Rewrite / Optional HyDE)"] --> S
    Q --> K
    subgraph Retrieval ["Parallel Retrieval"]
        direction LR
        S[("FAISS Vector\nSearch")]
        K[("BM25 Keyword\nSearch")]
    end
    S --> F["Weighted RRF Fusion\n(c=60, Top Pool Cutoff)"]
    K --> F
    F --> R["Cross-Encoder Rerank\n(ms-marco-MiniLM-L-6-v2)"]
    R --> P["Relevance Score\n(0-100%)"]
    P --> G{"Above Relevance\nThreshold?"}
    G -- "Yes" --> L["Groq LLM + Auto-Fallback\n(Context Only)"]
    L -- "Grounded" --> V["Citation Check\n(validate_citations)"]
    V --> O["Answer + Source Cards\n+ Relevance & Timings"]
    G -- "No" --> N["Off-Topic Path\n(Warn + General AI or Strict Refuse)"]
    L -- "NOT_FOUND" --> N
```

Follow-up questions are rewritten into standalone search queries from recent conversation history; if `HyDE` is enabled, the hypothetical passage is sent only to `FAISS`, while `BM25` and the Cross-Encoder use the standalone question. Candidates are merged through `weighted_rrf` (`c=60`) and capped to the top fused candidate pool (`max(top_k, context_k)`) before Cross-Encoder re-scoring, so the Hybrid Ratio genuinely governs which passages reach the reranker. Queries whose chunks fall below the threshold—or whose grounded LLM pass returns the standalone `NOT_FOUND` sentinel—route to the off-topic path (refuse in Strict Mode, or warn and stream a general AI reply with real-time `<think>` stripping), while grounded answers pass through anchored bracket citation validation.

---

## Key Features

- **Supported Document Formats:** Parses `.pdf` (`PyPDFLoader`), `.docx` (`Docx2txtLoader`), `.txt`, and `.csv` (with UTF-8 / Windows-1252 / Latin-1 encoding fallback and 15 MB upload limit), plus a 1-click **Load Demo Enterprise Doc** (`ACME_Enterprise_Arch_2026.pdf`) and clickable starter questions. *(Excel `.xlsx`/`.xls` and legacy `.doc` files are not supported.)*
- **Hybrid Search + Weighted RRF Cutoff:** Pairs L2-normalized `FAISS` vectors with a case- and punctuation-insensitive `BM25` word tokenizer; zero-weight retrievers are cleanly skipped and RRF selects the top candidate pool before Cross-Encoder reranking.
- **Automatic 429 Rate-Limit Fallback:** Uses `openai/gpt-oss-20b` by default with per-model `max_tokens` caps (`llm_utils.py`) and automatically falls back across configured Groq models if a model hits HTTP `429` rate/token limits, sanitizing errors so internal org IDs are never exposed.
- **Cross-Encoder Relevance Gate & Verified Source Cards:** Converts raw MS-MARCO logits to a `0–100%` relevance score, filters low-scoring distractors, strips `<think>` tags incrementally during streaming, HTML-escapes snippets, defends against document prompt injection, and validates anchored `[Source: ..., ID: ...]` citations.
- **Session Persistence & Granular Control:** Validates `?sid=` session IDs (`[0-9a-f]{8,32}`), checks chunk count and embedding model metadata on reload, preserves chat history when removing the last document, purges stale sessions every 24h (7-day TTL), and exports transcripts to Markdown.
- **Inspection & Eval Views:** Includes a **Retrieval Inspector** (side-by-side BM25 vs. FAISS vs. full Cross-Encoder pool with `Sent to LLM` / `Below Gate` status badges), accurate separate Retrieval vs. Rerank timings, and an env-gated **Accuracy & Eval** smoke test.

---

## Tech Stack

| Layer | Choice | Why |
| :--- | :--- | :--- |
| **UI & Hosting** | Streamlit (`>=1.38.0`) + `.streamlit/config.toml` | Clean dark enterprise UI, streaming fallback, upload limits, and free cloud hosting |
| **Orchestration** | LangChain (`core`, `community`, `text-splitters`) | Standard document loaders, recursive splitters, and vector/LLM integrations |
| **Document Parsing** | `pypdf`, `docx2txt`, `CSVLoader`, `TextLoader` | Lightweight extraction for `.pdf`, `.docx`, `.csv`, and `.txt` with encoding fallbacks |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` | Fast local unit-norm embeddings for cosine-equivalent FAISS similarity |
| **Vector & Sparse Stores** | `faiss-cpu` + `rank-bm25` | Local semantic similarity search paired with exact keyword matching |
| **Fusion & Re-Ranker** | Weighted RRF (`retrieval.py`) + `cross-encoder/ms-marco-MiniLM-L-6-v2` | Single-pass rank fusion with candidate-pool selection followed by joint `(query, chunk)` scoring |
| **LLM Inference** | Groq (`ChatGroq`) + `llm_utils.py` | Low-latency LPU inference with `max_tokens` caps, automatic 429 model fallback, and streaming `<think>` stripping |
| **Persistence & CI** | `FAISS.save_local`, atomic JSON, GitHub Actions | Zero-infrastructure session-namespaced storage and automated offline unit tests |

---

## Design Decisions

- **Why hybrid search (`FAISS` + `BM25`):** Dense embeddings (`all-MiniLM-L6-v2`, `normalize_embeddings=True`) match paraphrases and synonyms, while `BM25` tokenized via `re.findall(r"\w+", text.lower())` catches exact tokens like `PKCE`, `TLS 1.3`, or `99.99%` regardless of casing or punctuation.
- **How fusion interacts with re-ranking:** First-stage retrieval pulls `top_k` candidates per retriever (`2–12`, default `6`), merges them via `weighted_rrf` (`c=60`, skipping zero-weight retrievers), and passes the top `max(top_k, context_k)` fused candidates to `cross-encoder/ms-marco-MiniLM-L-6-v2` before keeping the top `context_k` (`1–8`, default `4`) that clear the relevance threshold.
- **How the relevance score is computed:** The `0–100%` relevance score is a `sigmoid` of raw Cross-Encoder logits (`1 / (1 + exp(-logit))`), not a calibrated probability; the default cutoff (`25%` / `0.25`, tunable `5%–80%`) was tuned empirically in `app.py` and `eval_suite.py`.
- **Why two off-topic layers are needed:** Cross-encoder relevance measures topical similarity, not answerability, so near-domain questions can score high on shared entity/topic words and still require the exact standalone `NOT_FOUND` LLM check (`is_not_found_response`) as a second layer.
- **Chunking & history choices:** Uploaded files use `RecursiveCharacterTextSplitter` with `chunk_size=750`, `chunk_overlap=150`, and `["\n\n", "\n", " ", ""]` separators (`420` / `50` for the shorter built-in demo doc); follow-up query rewrites and general fallback replies use the last **6 chat messages** (capped at `300` chars per user turn and `700` chars per assistant turn).
- **Groq inference, fallback & tag handling:** `ChatGroq` defaults to `openai/gpt-oss-20b` (with `openai/gpt-oss-120b` and `qwen/qwen3.8-27b` selectable) at default `temperature=0.1` (`0.0–0.7`) using explicit `api_key=...` (never mutating `os.environ`) and per-model `max_tokens` caps (`700` for `qwen/qwen3.8-27b`, `1024` for `gpt-oss` models). Rate-limit/capacity errors (`429`/`503`) automatically fall back across the remaining models in `llm_utils.py`, and `<think>` blocks are stripped both on batch responses (`strip_think_tags`) and incrementally during streams (`stream_without_think_tags`).
- **How citations & sessions are checked:** `validate_citations` matches only anchored `[Source: ..., ID: <chunk_id>]` (and `|` / `(...)` / backtick variants) so ordinary text like `"Order ID: 12345"` never triggers false positives; session IDs are restricted to `[0-9a-f]{8,32}` in `?sid=`, persisted atomically via temp file + `os.replace`, verified against `index.ntotal` and `embedding_model` on load, and purged daily after `7` days.
- **Gated evaluation:** The UI benchmark button in `app.py` is hidden unless `VERIDOC_ENABLE_EVAL=1` is set in the environment.

---

## 10-Case Smoke Test (Baseline)

Baseline evaluated across **3 runs** on `ACME_Enterprise_Arch_2026.pdf` via `eval_suite.py` using the shared production prompt (`build_grounded_prompt` in `prompts.py`) with **`qwen/qwen3.8-27b`** as the generator and a separate **`openai/gpt-oss-120b`** model as the LLM-as-a-Judge (`temperature=0.0`). *(The current `eval_suite.py` also enforces per-chunk `relevance_threshold` filtering, prevents self-judging, and reports citation validity.)*

- **Dataset split:** **5 In-Domain** technical questions + **5 Off-Topic** questions (**2** general + **3** near-domain enterprise/ACME questions about 2025 revenue/EBITDA, SLA breach refund policy, and cloud migration budget/quarter).
- **Judge rubric:** `openai/gpt-oss-120b` returns JSON scores with a one-sentence rationale per metric, separating **faithfulness** (whether every claim is supported by retrieved context—omitted details do not lower it) from **correctness** (accuracy and completeness against `expected_answer`). Across all 3 baseline runs, judge JSON parse fallbacks were **`0 of 15 calls`**.
- **How each metric is scored:**
  - **Hit Rate@K & MRR:** Case-insensitive string match checking whether `expected_keyword` appears in `doc.page_content` of the top reranked chunks.
  - **Faithfulness & Answer Correctness:** Separate LLM-as-a-Judge (`openai/gpt-oss-120b`) scoring `0–100` in JSON.
  - **Off-Topic Rejection:** Passes if all retrieved chunks fall below threshold (`25%`), or if the generator outputs the standalone `NOT_FOUND` sentinel.

| Metric | 3-Run Mean | 3-Run Range | Notes |
| :--- | :---: | :---: | :--- |
| **Retrieval Hit Rate@K** | **100.0%** | `100.0%–100.0%` | 5/5 in-domain queries matched `expected_keyword` at **Rank #1** |
| **Mean Reciprocal Rank (MRR)** | **1.00** | `1.00–1.00` | Top-ranked chunk hit on every in-domain case |
| **Faithfulness** | **100.0%** | `100.0%–100.0%` | All claims across 15 in-domain answers were supported by retrieved context |
| **Answer Correctness** | **81.5%** | `80.6%–83.0%` | Runs scored `83.0%`, `81.0%`, `80.6%`; cases 4 and 5 omit secondary details not requested by the question |
| **Off-Topic Gate Only** | **60.0% (3/5)** | `60.0%–60.0%` | 2 general (`0.0%`) + 1 near-domain refund (`6.8%`) blocked by the `25%` gate |
| **Off-Topic Rejection (End-to-End)** | **100.0% (5/5)** | `100.0%–100.0%` | All 5 off-topic queries were rejected across all 3 runs |

Cross-encoder relevance measures topical similarity, not answerability, so the LLM `NOT_FOUND` check is a required second layer.

> **Plain near-domain gate finding:** **2 of the 3 near-domain off-topic queries bypassed the `25%` Cross-Encoder relevance gate** across every run—*"2025 annual revenue and EBITDA margin"* scored **`35.4%`** and *"cloud migration budget and target completion quarter"* scored **`92.9%`** (because `"ACME Corp"` and `"Cloud Migration"` match the document header strongly). Both were caught downstream by the LLM `NOT_FOUND` sentinel rather than the relevance gate alone.

> *Note: This 10-case suite is a lightweight smoke test, not a full benchmark; a larger multi-document evaluation set is on the roadmap.*

---

## Project Structure

- `app.py` — Streamlit enterprise UI, sidebar control deck, session initialization, query routing, and inspector/eval views
- `llm_utils.py` — Default model config (`openai/gpt-oss-20b`), `max_tokens` caps, automatic 429 model fallback, secret lookup, and error sanitization
- `prompts.py` — Shared grounded Q&A prompt builder (`build_grounded_prompt`) with prompt-injection guardrail
- `ingest.py` — Multi-format parsing (`.pdf`, `.docx`, `.txt`, `.csv`), encoding fallbacks, chunk-ID sanitization, deduplication, and demo doc
- `retrieval.py` — Normalized `FAISS` + regex `BM25`, weighted RRF fusion (`c=60`) with rerank-pool cutoff, sigmoid Cross-Encoder reranking, split timings, streaming `<think>` filter, and anchored citation validation
- `storage.py` — Validated session-namespaced atomic persistence (`.veridoc_storage/<sid>/`), integrity checks, index-only clear, and 7-day purge
- `eval_suite.py` — 10-case retrieval, citation validity, separate-judge faithfulness/correctness, and off-topic rejection smoke test
- `tests/` — Fast offline unit tests (`test_storage.py`, `test_retrieval.py`, `test_ingest_and_llm.py`)
- `.streamlit/config.toml` — Dark theme configuration and 15 MB upload limit
- `.github/workflows/ci.yml` — Automated unit-test CI workflow
- `requirements.txt` — Python package dependencies
- `.env.example` — Environment variable template (`GROQ_API_KEY`)

---

## Run It Yourself

Tested locally on **Python 3.13.9** (and **Python 3.14.10** on Streamlit Community Cloud).

```bash
git clone https://github.com/ahemadraza31/veridoc-hybrid-rag.git
cd veridoc-hybrid-rag
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and add your Groq API key (optionally set `VERIDOC_ENABLE_EVAL=1` to show the in-app benchmark button), then start the app:

```bash
streamlit run app.py
```

Run the offline unit test suite:

```bash
python -m unittest discover -s tests -v
```

---

## Limitations

- **Session links are not private:** anyone with the `?sid=` URL parameter can view that session's stored index and chat history.
- **7-day session retention:** persisted session folders under `.veridoc_storage/` are automatically deleted after 7 days.
- **No OCR for scanned PDFs:** `PyPDFLoader` only extracts embedded text; image-only PDFs return a warning and are skipped.
- **Unsupported formats:** `.xlsx`/`.xls` spreadsheets and legacy `.doc` files are not accepted by the uploader.
- **Grounded answers are non-streaming:** General AI fallback replies stream via `st.write_stream`, whereas grounded RAG answers wait for a full `.invoke()` call so `NOT_FOUND` and inline citations can be verified first.
- **Local disk persistence & API bounds:** `.veridoc_storage/<sid>/` assumes trusted local disk (`allow_dangerous_deserialization=True`) and resets when free-tier cloud containers reboot; queries are also subject to Groq rate limits and send only the top `context_k` chunks to the LLM.

---

## Roadmap

- [ ] Expand `eval_suite.py` into a larger multi-document, multi-hop evaluation dataset
- [ ] Add OCR / vision-model ingestion for scanned PDFs and complex tables
- [ ] Add `.xlsx` / `.xls` spreadsheet ingestion support
- [ ] Stream grounded RAG answers while preserving post-response citation validation
- [ ] Migrate off deprecated `langchain-community` loaders/retrievers to standalone integration packages
- [ ] Add optional managed vector database backend (e.g., Qdrant / pgvector) for multi-user cloud persistence

---

## License

MIT License — see [LICENSE](LICENSE).
