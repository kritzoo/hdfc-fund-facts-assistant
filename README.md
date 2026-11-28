# HDFC Fund Facts Assistant

A small RAG assistant that answers factual questions about **five approved HDFC
mutual fund pages on Groww**. It gives a short answer, one real source link,
the saved source timestamp, and a facts-only disclaimer.

This project is an independent educational tool. It is **not** affiliated with
Groww or HDFC AMC. It does not give investment advice.

Phases 1–8 are complete and working locally. This branch also contains
**deployment preparation only** — nothing has been deployed, published,
committed, pushed or sent to a cloud account.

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

### Cloud explicitly

Set all of these on the API host to switch to Chroma Cloud:

- `CHROMA_MODE=cloud`
- `CHROMA_API_KEY`
- `CHROMA_TENANT`
- `CHROMA_DATABASE`

The collection name stays `hdfc_facts_v1`. Before switching traffic, run the
migration script below. It copies the existing 27 records with their saved
vectors and does not re-embed anything.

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

## Chroma Cloud migration (not run yet)

Safe dry run; reads local files only and writes nothing:

```bash
source .venv/bin/activate
python src/migrate_chroma_cloud.py --dry-run
python src/validate_deployment_config.py
```

Only when you are ready to write to your own Chroma Cloud account:

```bash
CHROMA_MODE=cloud \
CHROMA_API_KEY=... \
CHROMA_TENANT=... \
CHROMA_DATABASE=... \
python src/migrate_chroma_cloud.py --apply
```

The script verifies 27 exact IDs, text, metadata, 384-dimension vectors and
model identity. It refuses to overwrite a different non-empty destination.
It never deletes or resets a collection.

---

## Tests (no paid API calls)

```bash
cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
source .venv/bin/activate

python -m unittest api.test_api -v
python src/verify_retrieval.py
python src/verify_answers.py
python src/validate_deployment_config.py
python src/migrate_chroma_cloud.py --dry-run
npm --prefix frontend run build
```

These tests mock Groq and read the local Chroma records without changing them.
Do not run a live Groq question unless you explicitly want to spend an API call:

```bash
python src/answer.py --question "What is the lock-in period for HDFC ELSS?"
```

---

## GitHub and deployment preparation

See `DEPLOYMENT_CHECKLIST.md` for exact Render and Vercel settings, environment
variable names, GitHub precautions, costs and known blockers.

Target architecture:

- **Private GitHub repo** for source code and small auditable manifests.
- **Vercel** for the React + Vite frontend.
- **Render** for FastAPI (`api.main:app`) and all secrets.
- **Chroma Cloud** for the 27 copied records.
- **Groq** called only from the Python backend.

Files such as `.env`, `.venv/`, `data/chroma/`, raw HTML, model binaries,
`node_modules/`, `dist/`, logs and `.DS_Store` are ignored or must never be
committed. `.env` has never been tracked: this repository currently has no Git
history and no remote.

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
MiniLM is loaded once on the first real retrieval. On a small host this may
also include a one-time model download.

**Answer is a refusal.**
Expected for advice, performance predictions, personal identifiers, prompt
injection, unsupported schemes and ambiguous scheme names.

**Groq model error.**
`GROQ_MODEL` must be available to your account. The code never silently
switches models and never prints the key.

---

## Project layout

```text
api/main.py                  FastAPI endpoints, CORS, limits, readiness
api/test_api.py              Offline API + UI wiring tests
src/retrieve.py              Retrieval + local/cloud Chroma client selection
src/migrate_chroma_cloud.py  Separate 27-record migration with --dry-run
src/validate_deployment_config.py  Safe config check, no network
src/answer.py                Answer pipeline (env-first credentials)
src/guardrails.py            Safety gate (unchanged)
frontend/                    React + Vite UI with VITE_API_BASE_URL
design/stitch-original/      Original Stitch design (preserved)
config.yaml                  Five approved sources and retrieval settings
DEPLOYMENT_CHECKLIST.md      Hosting checklist and blockers
data/chroma/                 Existing local ChromaDB (never committed)
```

No files were deployed, published or pushed.
