# HDFC Fund Facts Assistant

**[▶ Open the live demo](https://hdfc-fund-facts-assistant.vercel.app/)**

**[GitHub repository](https://github.com/kritzoo/hdfc-fund-facts-assistant)** ·
**[Backend API](https://hdfc-fund-facts-assistant.onrender.com)**

A small retrieval-augmented generation (RAG) assistant that answers **factual**
questions about five approved HDFC mutual fund pages on Groww. Every sourced
answer includes one real source link, the saved source timestamp, and the
disclaimer **"Facts-only. No investment advice."**

This is an independent educational project. It is **not affiliated with,
endorsed by, or operated by Groww or HDFC AMC**.

> **Status: deployed and working.** The React/Vite frontend is hosted on Vercel
> Hobby, the FastAPI backend on Render Free, and the public GitHub repository is
> live. The hosted `/api/ready` endpoint reports `status: ready`, a 27-record
> local Chroma collection restored from the committed snapshot, and the ONNX
> embedding backend. No further deployment action is required for this
> assignment.

---

## Problem statement and intended users

Fund fact sheets contain useful but scattered terms — lock-in, expense ratio,
exit load, benchmark, minimum SIP — and a general web search can mix schemes,
show undated numbers, or drift into recommendations. This project demonstrates a
bounded facts-only assistant for:

- students and first-time investors who want to locate a saved scheme fact with
  a link and a date;
- assignment evaluators checking an end-to-end RAG pipeline, guardrails,
  citations and deployment;
- reviewers who want to see that refusals and evidence panels are real, not
  hard-coded demo text.

It is **not** a financial adviser, a recommendation engine, or a live market-data
service.

---

## Features and supported factual questions

- Answers only from the **five approved Groww pages**: one AMC overview and four
  scheme pages.
- One **validated citation URL** built in Python from stored metadata — the
  language model never invents a link.
- **Saved source timestamp** shown with each sourced answer.
- **Evidence panel** showing the actual retrieved chunks and cosine distances.
  Distance is a ranking measurement, **not a confidence percentage**.
- **Guardrails before any model call**: investment advice, return/performance
  predictions, personal data and prompt injection are stopped early.
- **Scheme-aware retrieval**: aliases such as `largecap`, `flexicap` and
  `taxsaver` work; ambiguous or unsupported schemes are not mixed.
- Safe, explicit responses for clarification, insufficient evidence, errors and
  refusals, with a reference-only SEBI investor-education link where no fund
  fact was used.

Representative supported questions:

- What is the lock-in period for HDFC ELSS?
- What is the expense ratio of HDFC Large Cap Fund?
- What is the exit load for HDFC Flexi Cap?
- What is the benchmark for HDFC Mid Cap Fund?
- What is the minimum SIP for HDFC Mid Cap Fund?
- How many schemes does HDFC AMC have?

Exact questions, expected behavior, offline results and live-capture status are
in [`docs/sample_qa.md`](docs/sample_qa.md).

---

## RAG architecture

```mermaid
flowchart LR
    U[Question in React UI] --> FE[Vercel Hobby frontend]
    FE -->|HTTPS POST /api/ask| API[FastAPI on Render Free]
    API --> GR[Guardrails and scheme planner\nconfig.yaml]
    GR -->|blocked| REF[Refusal with reference-only link]
    GR -->|ready| EMB[Question embedding\nONNX MiniLM hosted / MiniLM locally]
    EMB --> DB[(ChromaDB hdfc_facts_v1\n27 records, filtered by source_id)]
    DB --> EVI[Top-3 evidence chunks]
    EVI --> LLM[Groq facts-only prompt]
    LLM --> VAL[Answer validation\nnumbers, sentences, policy words]
    VAL --> CIT[Python-built citation\nand saved source timestamp]
    CIT --> FE
    REF --> FE
    SNAP[Committed 27-record snapshot] -. startup restore .-> DB
```

---

## Ingestion pipeline

The pipeline was run and validated before deployment. You do **not** need to
scrape, re-chunk, re-embed or rebuild ChromaDB to run the project.

1. **Scraping.** `src/scrape.py` reads the hard-coded five-URL allowlist in
   `config.yaml`, checks `https://groww.in/robots.txt` as an access-policy file
   (not content), uses an honest User-Agent, a 30-second timeout, a 5 MB cap and
   at least 3 seconds between requests. No retries, no browser impersonation.
   Evidence: `data/scrape_manifest.json` — 5/5 succeeded, HTTP 200, saved UTC
   retrieval times.
2. **Document loading and cleaning.** `src/load.py` converts the saved HTML into
   structured JSON and readable TXT files in `data/cleaned/`. Navigation,
   promotional blocks, return calculators, comparison/ranking content and
   holdings are excluded from the facts corpus. Evidence:
   `data/cleaned/load_manifest.json` — 5 documents, 27 sections, 0 failures,
   0 warnings.
3. **Section-aware chunking.** `src/chunk.py` uses `phase4-chunker-v2` with the
   **same tokenizer** as the embedding model. It keeps atomic conditions and
   table rows intact, uses a 240-token safe budget (maximum observed 220), and
   excludes one unrelated S1 multi-fund directory section. Evidence:
   `data/chunks/chunk_manifest.json` — 27 chunks (S1=3, S2=6, S3=6, S4=6, S5=6),
   0 over budget. Its 21 informational warnings record intentionally preserved
   atomic sections, not failures.
4. **MiniLM embeddings.** `src/embed.py` embeds `retrieval_text` with
   `sentence-transformers/all-MiniLM-L6-v2` on CPU, normalized to 384
   dimensions, with a pre-check that fails before writing if any input would be
   truncated. Evidence: `data/embeddings/embedding_manifest.json` — 27 vectors,
   float32, normalized, 0 oversized inputs.
5. **ChromaDB vector storage.** `src/index.py` writes collection
   `hdfc_facts_v1` with cosine distance. `src/chroma_snapshot.py` exports a
   small, inspectable snapshot containing only IDs, retrieval text, metadata and
   base64 vectors — no raw HTML, secrets or user questions. Evidence:
   `data/snapshot/chroma_v1_manifest.json` and `chroma_v1_records.jsonl` — 27
   records, checksum
   `sha256:0bbf87bf8b40df25e5aefdb272a1ed93471987d174978b187b11790410a4bafe`.
   The original `data/chroma/` is local-only and Git-ignored.

---

## Retrieval and answer pipeline

1. **Input classification and guardrails.** `src/guardrails.py` and
   `src/retrieve.py` reject empty/over-long questions, personal-data patterns,
   advice, performance/prediction phrasing and injection-like requests before
   any embedding or Groq call. The raw question is not printed or persisted.
2. **Scheme identification.** Configured aliases map wording such as
   `largecap`, `flexicap`, `taxsaver` and `midcap` to S1–S5. Multiple approved
   schemes or a scheme-specific question with no named scheme produce a
   clarification. An unsupported fund produces an outside-scope response.
3. **Question embedding.** Locally the original sentence-transformers MiniLM is
   used. On Render Free, `EMBEDDING_BACKEND=onnx` loads the committed quantized
   ONNX MiniLM artifact; both paths use the same pooling and L2 normalization.
4. **Metadata-filtered vector retrieval.** The query searches only the selected
   source's partition of `hdfc_facts_v1` and returns the top 3 chunks. Every
   displayed item is checked back against the stored Chroma record; missing
   metadata, row misalignment and unapproved URLs fail closed.
5. **Groq answer generation.** The evidence chunks are labelled as untrusted
   reference data in a facts-only prompt. Groq returns a short answer plus a
   chunk ID. No credentials or prompts appear in API responses.
6. **Citation validation.** Python checks the answer length (at most three
   sentences), policy phrases, and that all numbers/units are supported by the
   retrieved evidence. It then builds the single source URL and reads the
   timestamp from stored metadata. Anything doubtful becomes a safe refusal
   with a reference-only link.

---

## Technology stack

| Layer | Technology |
|---|---|
| Frontend | React 18, Vite 8, plain CSS; deployed on Vercel Hobby |
| Backend | Python FastAPI + uvicorn; deployed as a Render Free Web Service |
| Guardrails and retrieval | `src/guardrails.py`, `src/retrieve.py`, config-driven aliases and filters |
| Vector store | ChromaDB local persistent client, collection `hdfc_facts_v1`, cosine |
| Embeddings | Original `sentence-transformers/all-MiniLM-L6-v2` (384 dims); quantized ONNX MiniLM for hosted queries |
| Generation | Groq API, server-side only; no browser key |
| Tests | Python `unittest`, offline verifiers, Vite production build |
| Documentation | Mermaid architecture diagram, source CSV, sample Q&A, disclaimer, validation summary |

---

## Setup and running locally on Mac

Use portable commands from a Terminal window; replace `<project-directory>`
with the folder where you cloned the repository.

```bash
cd <project-directory>
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
npm --prefix frontend install
```

Open `.env` and add only your own `GROQ_API_KEY` and `GROQ_MODEL`. The `.env`
file is Git-ignored and must never be committed.

The validated 27 records and the snapshot are already in the repository. To
verify them without touching the original database:

```bash
source .venv/bin/activate
python src/chroma_snapshot.py verify
```

**Terminal 1 — API:**

```bash
cd <project-directory>
source .venv/bin/activate
uvicorn api.main:app --reload --port 8000
```

**Terminal 2 — frontend:**

```bash
cd <project-directory>
VITE_API_BASE_URL=http://localhost:8000 npm --prefix frontend run dev
```

Open `http://localhost:5173`. To check the API directly:

```bash
curl http://localhost:8000/api/health
curl http://localhost:8000/api/ready
```

Posting a question to `/api/ask` — through the UI, `curl`, or
`python src/answer.py --question "…"` — calls Groq and may use your free-tier
quota.

---

## Required environment variables

Secrets stay in the backend host environment. `.env.example` has only blank
placeholders.

| Variable | Where | Value used here |
|---|---|---|
| `GROQ_API_KEY` | Render backend (local `.env`) | Secret; never in Git or the browser |
| `GROQ_MODEL` | Render backend (local `.env`) | Exact Groq model ID available to the account |
| `CHROMA_MODE` | Backend | `local` — Chroma Cloud is billable and is **not used** |
| `CHROMA_API_KEY`, `CHROMA_TENANT`, `CHROMA_DATABASE` | Backend | Unset; only for the unused cloud path |
| `CHROMA_PERSIST_DIR` | Backend | Optional override. **Left unset in production**, so the configured `data/chroma` path relative to the Render project root is used |
| `EMBEDDING_BACKEND` | Backend | `onnx` on Render Free; leave blank locally for the original MiniLM |
| `ONNX_MODEL_DIR` | Backend | Optional path to the committed ONNX artifact |
| `SNAPSHOT_BOOTSTRAP` | Backend | `1`, so startup verifies or restores the 27-record collection |
| `CORS_ALLOWED_ORIGINS` | Backend | Exact Vercel origin; wildcards are rejected |
| `MAX_REQUEST_BYTES` | Backend | Default 8192 |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | Backend | Default 60 per IP per process |
| `GROQ_TIMEOUT_SECONDS` | Backend | Default 30 |
| `VITE_API_BASE_URL` | Vercel frontend only | `https://hdfc-fund-facts-assistant.onrender.com` |

---

## Deployment architecture and status

The application is **already deployed**; the items below describe the working
setup, not a future plan.

| Component | Service | Public location |
|---|---|---|
| Source and documentation | Public GitHub repository | https://github.com/kritzoo/hdfc-fund-facts-assistant |
| React/Vite frontend | Vercel Hobby | https://hdfc-fund-facts-assistant.vercel.app/ |
| FastAPI backend | Render Free Web Service | https://hdfc-fund-facts-assistant.onrender.com |
| Generation | Groq Free | Called only from the Python backend |
| Vector store | Local ChromaDB on the Render instance | Restored from the committed snapshot |

Production configuration actually in use:

- Render Web Service, Python 3.11, root directory = repository root, one worker.
- Build: `python -m pip install --upgrade pip && python -m pip install -r requirements-render.txt`
- Start: `uvicorn api.main:app --host 0.0.0.0 --port $PORT --workers 1`
- Health check: `/api/health`; readiness: `/api/ready`.
- `CHROMA_MODE=local`, `SNAPSHOT_BOOTSTRAP=1`, `EMBEDDING_BACKEND=onnx`.
- `CHROMA_PERSIST_DIR` is **not set**: the app uses the `data/chroma` path from
  `config.yaml` relative to the Render project root. On a fresh instance the
  startup bootstrap creates that directory and restores the 27 records from
  `data/snapshot/`; if a populated collection already exists it is verified and
  never overwritten. No paid persistent disk or Chroma Cloud account is needed.
- `CORS_ALLOWED_ORIGINS` contains the exact Vercel origin; the frontend's
  `VITE_API_BASE_URL` points to the Render HTTPS URL. No Groq or Chroma value is
  present in any `VITE_` variable.

Hosted readiness check on 2026-11-29 reported `status: ready`, all six boolean
checks `true`, `bootstrap: restored_from_snapshot`, `embedding_backend: onnx`,
`mode: local`, `collection: hdfc_facts_v1`, and 27 of 27 records. Render Free
still sleeps when idle, so the first request after inactivity is slow.

See [`DEPLOYMENT_CHECKLIST.md`](DEPLOYMENT_CHECKLIST.md) for the host settings
and free-tier limits.

---

## Testing and validation

Results below were produced by safe reruns on 2026-11-29; Groq was mocked or
not called. Full details are in
[`docs/validation_summary.md`](docs/validation_summary.md).

| Check | Result |
|---|---|
| Snapshot verification | 6 PASS / 0 FAIL |
| Fresh restore, then existing verification | `restored_from_snapshot`, then `existing_verified`; 1 PASS each |
| ONNX consistency | 19 PASS / 0 FAIL |
| Retrieval | 26 PASS / 0 warnings / 0 FAIL |
| Answer/citation checks with mocked Groq | 22 PASS / 0 warnings / 0 FAIL |
| API and frontend wiring (`unittest`) | 20 tests, all OK |
| Deployment configuration | 17 PASS / 0 warnings / 0 FAIL |
| Frontend production build | PASS |

Reproduce the offline checks:

```bash
cd <project-directory>
source .venv/bin/activate

python src/chroma_snapshot.py verify
# Use a fresh subdirectory name to see restored_from_snapshot on the first run.
CHROMA_PERSIST_DIR=data/test_chroma_restore/bootstrap_demo \
  python src/chroma_snapshot.py bootstrap-check
CHROMA_PERSIST_DIR=data/test_chroma_restore python src/verify_onnx.py
CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python src/verify_retrieval.py
CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python src/verify_answers.py
CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python -m unittest api.test_api -v
CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python src/validate_deployment_config.py
npm --prefix frontend run build
```

---

## Source inventory

The complete inventory is [`sources.csv`](sources.csv). It is derived from
`config.yaml`, `data/scrape_manifest.json`, the snapshot metadata and the
citation configuration in `src/answer.py`.

| ID | Page | Retrieved (UTC) | Use |
|---|---|---|---|
| S1 | [HDFC Mutual Fund AMC Overview](https://groww.in/mutual-funds/amc/hdfc-mutual-funds) | 2026-11-13T11:51:08Z | Ingested, 3 embedded records |
| S2 | [HDFC Large Cap Fund Direct Growth](https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth) | 2026-11-13T11:51:11Z | Ingested, 6 embedded records |
| S3 | [HDFC Flexi Cap Direct Plan Growth](https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth) | 2026-11-13T11:51:14Z | Ingested, 6 embedded records |
| S4 | [HDFC ELSS Tax Saver Fund Direct Plan Growth](https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth) | 2026-11-13T11:51:17Z | Ingested, 6 embedded records |
| S5 | [HDFC Mid Cap Fund Direct Growth](https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth) | 2026-11-13T11:51:20Z | Ingested, 6 embedded records |

Two additional public URLs are listed as **reference-only**, not as content
sources: the [SEBI investor education site](https://investor.sebi.gov.in/) shown
on refusals/errors, and Groww's `robots.txt`, which was checked only as an
access-policy file. Neither is scraped into the corpus, embedded or used as
evidence for a fund fact.

**Source-count limitation, stated transparently:** only these five Groww content
pages were permitted for scraping. No extra pages, PDFs, internal APIs or
invented URLs were added to satisfy a generic 15–25 source expectation. Groww is
a **public information platform**, not the primary HDFC AMC disclosure source;
check current official HDFC AMC disclosures before relying on any fact.

---

## Known limitations and disclaimer

- The knowledge base is deliberately small (27 chunks from five pages) and the
  saved facts can become dated; each sourced answer shows its timestamp.
- Render Free instances sleep when idle and have shared, non-guaranteed memory;
  first requests can be slow. A single public demo instance has in-process
  request-size and rate limits, not a CDN/WAF.
- The assistant does not recommend buying or selling investments, does not
  predict or compare returns, and does not collect personal financial
  information.
- It is an independent educational tool with no Groww or HDFC AMC affiliation.
- Its answers do not replace current primary disclosures or professional
  financial advice.

The exact UI disclaimer is:

> **Facts-only. No investment advice.**

See [`docs/disclaimer.md`](docs/disclaimer.md) for the full scope statement.

---

## Documentation index

- [`sources.csv`](sources.csv) — source inventory and classification
- [`docs/sample_qa.md`](docs/sample_qa.md) — exact questions, evidence, capture status
- [`docs/disclaimer.md`](docs/disclaimer.md) — disclaimer and limits
- [`docs/validation_summary.md`](docs/validation_summary.md) — full validation record
- [`DEPLOYMENT_CHECKLIST.md`](DEPLOYMENT_CHECKLIST.md) — hosting configuration

---

## Troubleshooting

- **Website cannot reach the API:** check `curl http://localhost:8000/api/health`
  locally; in production confirm `VITE_API_BASE_URL` and the exact Vercel origin
  in `CORS_ALLOWED_ORIGINS`.
- **CORS error:** the API allows only explicit origins, never `*`.
- **Readiness says `not_ready`:** inspect the boolean `checks` object from
  `/api/ready`; it contains no secrets.
- **First answer is slow:** the embedding model is loaded once on the first real
  retrieval; on Render the ONNX artifact needs no download.
- **Answer is a refusal:** expected for advice, performance predictions,
  personal identifiers, injection, unsupported schemes and ambiguous schemes.
- **Groq model error:** `GROQ_MODEL` must be available to the account; the code
  never silently switches models and never prints the key.

---

## Project layout

```text
README.md, architecture.md, implementation.md   Project documentation
config.yaml                  Five approved sources and retrieval settings
src/scrape.py ... index.py   Scrape, load, chunk, embed and index pipeline
src/retrieve.py              Retrieval, guardrails planning, ONNX option
src/chroma_snapshot.py       Export, verify and bootstrap 27 records
src/answer.py, guardrails.py Groq answer path and safety gate
api/main.py, api/test_api.py FastAPI endpoints and offline tests
frontend/                    React + Vite UI using VITE_API_BASE_URL
data/snapshot/               Committed portable 27-record snapshot
models/all-minilm-l6-v2-onnx/ Committed quantized ONNX artifact + tokenizer
requirements-render.txt      Minimal Render Free runtime (no PyTorch)
docs/                        Sample Q&A, disclaimer, validation summary
sources.csv                  Source inventory
data/chroma/                 Original local ChromaDB (never committed)
```
