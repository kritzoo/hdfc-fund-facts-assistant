# HDFC Fund Facts Assistant

A small RAG assistant that answers factual questions about **five approved HDFC
mutual fund pages on Groww**. It gives a short answer, one real source link,
the saved source timestamp, and a facts-only disclaimer.

This project is an independent educational tool. It is **not** affiliated with
Groww or HDFC AMC. It does not give investment advice.

Phases 1–8 are complete and working locally. Phase 10B adds **zero-cost
deployment preparation**: a portable 27-record Chroma snapshot, startup restore,
and an opt-in ONNX backend for Render Free. Nothing has been deployed, published,
pushed or sent to a cloud account by this preparation work.

---

## What you need on your Mac

- Python 3.9+ (your existing `.venv` already has the pipeline installed).
- Node.js and npm (`node --version`, `npm --version`).
- Your existing `.env` file with Groq credentials. It stays on your computer.
- The existing 27 verified records in `data/chroma/`. They are used as-is.

You do **not** need to scrape, re-chunk, re-embed or rebuild ChromaDB.

---

## First-time setup (once)

```bash
cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
source .venv/bin/activate
python -m pip install -r requirements.txt

cd frontend
npm install
cd ..
```

If `.env` is missing, copy `.env.example` to `.env` and fill in your own values.
Never put real credentials in `.env.example`, in any `VITE_` variable, or in
frontend code.

---

## Run the app locally (two terminals)

### Terminal 1 — Python API

```bash
cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
source .venv/bin/activate
uvicorn api.main:app --reload --port 8000
```

Check it:

```bash
curl http://localhost:8000/api/health
curl http://localhost:8000/api/ready
```

`/api/health` is a light liveness check. `/api/ready` checks configuration,
Chroma records, Python dependencies, CORS and credential presence. It does not
load the embedding model or call Groq. No endpoint returns a secret, a raw
question or a local path.

### Terminal 2 — React website

```bash
cd /Users/lakshyanidhi/hdfc-fund-facts-assistant/frontend
npm run dev
```

Open **http://localhost:5173**. Enter a question or click an example.

For a different local API port, set `VITE_API_BASE_URL` before starting Vite,
and add the matching browser origin to `CORS_ALLOWED_ORIGINS` if needed.

---

## What you should see

- A welcome card first, **not** a fake answer.
- A loading card while the backend works.
- A short answer with **one** clickable approved source link.
- `Last updated from sources:` with the real saved timestamp.
- `Facts-only. No investment advice.` always visible.
- A collapsed **How this answer was found** panel with real retrieved evidence.
- Distances labelled as ranking measurements, not confidence percentages.
- Advice, PII, ambiguity, unsupported schemes, missing evidence and errors show
  a safe state instead of an invented answer.

The first real question loads the MiniLM model once; later questions reuse it.

---

## Configuration

### Local by default

`CHROMA_MODE` defaults to `local`, which uses the existing
`PersistentClient` at `data/chroma` and collection `hdfc_facts_v1`. Retrieval
only opens an existing collection; it never creates an empty one.

### Zero-cost hosted mode (the assignment target)

Keep `CHROMA_MODE=local`. The backend restores the committed 27-record snapshot
from `data/snapshot/` into its own ephemeral directory at startup. It verifies
the existing collection if one is already present and never overwrites a
populated collection. The original `data/chroma/` stays on your Mac only.

On Render Free set:

- `EMBEDDING_BACKEND=onnx` — uses the committed 22 MB quantized MiniLM artifact
  instead of PyTorch / `sentence-transformers`.
- `CHROMA_PERSIST_DIR=/tmp/chroma_hdfc` — a writable ephemeral directory.
- `CORS_ALLOWED_ORIGINS=https://your-app.vercel.app` — your exact Vercel origin.
- `GROQ_API_KEY` and `GROQ_MODEL` — server-side only.

Chroma Cloud remains in the code as an explicit legacy option because it is
billable. It is **not used** in this zero-cost setup.

### Other API settings

- `CORS_ALLOWED_ORIGINS` — comma-separated HTTPS frontend origins. Local
  defaults are used when unset.
- `GROQ_API_KEY`, `GROQ_MODEL` — server-side only. Render can supply them as
  environment variables without an `.env` file.
- `MAX_REQUEST_BYTES` — default 8192; bounded request-body limit.
- `RATE_LIMIT_REQUESTS_PER_MINUTE` — default 60 per IP per process.
- `GROQ_TIMEOUT_SECONDS` — default 30.

### Frontend settings

Only one frontend environment variable is used:

- `VITE_API_BASE_URL` — your HTTPS Render URL, e.g.
  `https://your-api.onrender.com`. Never put Groq or Chroma values here; Vite
  exposes every `VITE_` variable to the browser.

---

## Portable snapshot and startup restore

The committed snapshot is small and inspectable:

- `data/snapshot/chroma_v1_manifest.json` — identity, count, sources, checksums.
- `data/snapshot/chroma_v1_records.jsonl` — 27 JSON lines with the exact IDs,
  retrieval text, metadata and base64 float32 vectors. No raw HTML, questions,
  secrets or personal data.

Inspect and verify it before any commit:

```bash
source .venv/bin/activate
python src/chroma_snapshot.py verify
head -n 1 data/snapshot/chroma_v1_records.jsonl
```

Test an empty-database restore without touching the original DB:

```bash
CHROMA_PERSIST_DIR=data/test_chroma_restore \
  python src/chroma_snapshot.py bootstrap-check
```

Run that command twice. The first result should be `restored_from_snapshot`; the
second should be `existing_verified`. A populated collection is never replaced.

The ONNX artifact was exported locally from cached MiniLM weights:

```bash
python src/export_onnx.py       # one-time local helper; needs the full venv
python src/verify_onnx.py       # compares embeddings and ranked retrieval
```

`src/verify_onnx.py` uses `data/test_chroma_restore` by default and never calls
Groq or reads the original `data/chroma/`.

---

## Tests (no paid API calls)

```bash
cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
source .venv/bin/activate

CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python -m unittest api.test_api -v
CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python src/verify_retrieval.py
CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python src/verify_answers.py
CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python src/validate_deployment_config.py
CHROMA_PERSIST_DIR=data/test_chroma_restore python src/verify_onnx.py
python src/chroma_snapshot.py verify
npm --prefix frontend run build
```

These tests mock Groq and use the temporary restored Chroma directory, so the
original local records are not opened. Do not run a live Groq question unless you
explicitly want to spend an API call:

```bash
python src/answer.py --question "What is the lock-in period for HDFC ELSS?"
```

---

## GitHub and deployment preparation

See `DEPLOYMENT_CHECKLIST.md` for exact Render and Vercel settings, environment
variable names, GitHub precautions, costs and known blockers.

Target architecture (zero cost):

- **Public GitHub repo** `kritzoo/hdfc-fund-facts-assistant` for source, docs,
  small manifests, the 27-record snapshot and the 22 MB ONNX artifact.
- **Vercel Hobby** for the React + Vite frontend.
- **Render Free** for FastAPI (`api.main:app`) and all secrets.
- **Local ChromaDB inside Render** restored from the committed snapshot at
  startup. No Chroma Cloud account and no billable database.
- **Groq Free** called only from the Python backend.

Files such as `.env`, `.venv/`, `data/chroma/`, raw HTML, `vectors.npy`, the
unquantized ONNX model, `node_modules/`, `dist/`, logs and `.DS_Store` are
ignored or must never be committed. `.env` has never been tracked.

### Known missing items

- `sources.csv` — not present. The five approved URLs live in `config.yaml`.
- `docs/sample_qa.md` — not present. Offline verifiers contain mocked test
  cases; no fabricated live answers were added.
- Disclaimer — present in `src/answer.py`, `api/main.py` and the React UI.

---

## Troubleshooting

**Website cannot reach the API.**
Locally, start Terminal 1 and check `curl http://localhost:8000/api/health`.
In production, confirm `VITE_API_BASE_URL` is the HTTPS Render URL and that
the Vercel origin is listed in `CORS_ALLOWED_ORIGINS`.

**Browser shows a CORS error.**
The API allows only explicit origins, never `*`. Add the exact Vercel origin to
`CORS_ALLOWED_ORIGINS` and restart Render.

**Health says `"status":"degraded"`.**
`config.yaml` could not be read. Start uvicorn from the project root.

**Readiness says `not_ready`.**
Read the `checks` object. It only contains booleans; fix the named item.

**First question is slow.**
The embedding model is loaded once on the first real retrieval. Locally this is
the original sentence-transformers model from the Hugging Face cache. On Render,
`EMBEDDING_BACKEND=onnx` loads the committed artifact; there is no model download
and no PyTorch import.

**Answer is a refusal.**
Expected for advice, performance predictions, personal identifiers, prompt
injection, unsupported schemes and ambiguous scheme names.

**Groq model error.**
`GROQ_MODEL` must be available to your account. The code never silently
switches models and never prints the key.

---

## Project layout

```text
api/main.py                  FastAPI endpoints, CORS, limits, snapshot startup, readiness
api/test_api.py              Offline API + UI wiring tests
src/retrieve.py              Retrieval; local/cloud selection; opt-in ONNX backend
src/chroma_snapshot.py       Export, verify and bootstrap the 27 records
src/onnx_embedder.py         Lightweight MiniLM encode (same pooling/normalization)
src/export_onnx.py           One-time local ONNX export helper
src/verify_onnx.py           Embedding + ranked-retrieval consistency check
src/validate_deployment_config.py  Safe config check, no network
src/answer.py                Answer pipeline (env-first credentials)
src/guardrails.py            Safety gate (unchanged)
frontend/                    React + Vite UI with VITE_API_BASE_URL
design/stitch-original/      Original Stitch design (preserved)
config.yaml                  Five approved sources and retrieval settings
requirements-render.txt      Minimal Render Free runtime (no PyTorch)
data/snapshot/               Committed portable 27-record snapshot
models/all-minilm-l6-v2-onnx/ Committed quantized ONNX artifact + tokenizer
DEPLOYMENT_CHECKLIST.md      Zero-cost hosting checklist and limits
data/chroma/                 Original local ChromaDB (never committed)
```

No files were deployed, published or pushed.
