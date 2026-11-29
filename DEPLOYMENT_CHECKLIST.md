# Deployment Checklist — HDFC Fund Facts Assistant

**Status: deployed and working on a zero-cost setup.** This checklist preserves
the preparation and validation record for the working deployment. No Chroma
Cloud account or paid plan was created, and this documentation update did not
redeploy or make live Groq requests.

The public GitHub repository is
`https://github.com/kritzoo/hdfc-fund-facts-assistant`;
the live frontend is `https://hdfc-fund-facts-assistant.vercel.app/` and the
backend is `https://hdfc-fund-facts-assistant.onrender.com`.

---

## 1. What is ready now

- The existing 27 local Chroma records are preserved: all IDs, text, metadata
  and vectors compared exactly. Note that one early read-only-style inspection
  caused Chroma itself to rewrite two internal binary files
  (`chroma.sqlite3` and `data_level0.bin`). No records were deleted, reset or
  changed, and those files are Git-ignored, so their exact original bytes cannot
  be restored from Git. All later validation used the temporary restored DB.
- `data/snapshot/` contains a small, inspectable, version-controlled snapshot:
  exact IDs, retrieval text, metadata and the existing 384-dimension vectors.
- API startup verifies the local collection, or restores the snapshot only if
  the collection is missing/empty. It never silently overwrites a populated
  collection.
- `requirements-render.txt` excludes PyTorch and `sentence-transformers`.
- `models/all-minilm-l6-v2-onnx/` contains a committed 22 MB quantized ONNX
  MiniLM artifact plus its tokenizer. No paid model host is required.
- `EMBEDDING_BACKEND=onnx` is opt-in. The original local
  `sentence-transformers` path remains the default.
- FastAPI has configurable CORS for the exact Vercel origin, health/readiness,
  body-size and rate limits. All PII, no-advice, citation and source-validation
  guardrails are unchanged.
- Groq credentials are read server-side from environment variables; no `.env`
  file is required on Render and no `VITE_` secret is used.

---

## 2. GitHub precautions

Run from the project root on your Mac:

```bash
cd <project-directory>
git status --short --untracked-files=all
git check-ignore -v .env .venv data/chroma data/raw \
  data/embeddings/vectors.npy frontend/node_modules frontend/dist .DS_Store
git log --all --oneline -- .env
```

Never commit:

| Path / pattern | Why |
|---|---|
| `.env`, `frontend/.env*` | Real credentials |
| `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/` | Local Python state |
| `node_modules/`, `frontend/dist/`, `.vite/` | Generated frontend files |
| `data/chroma/`, `data/test_chroma_restore/`, `*.sqlite3` | Local vector database |
| `data/raw/` | Large scraped HTML and robots snapshot |
| `data/embeddings/vectors.npy`, `*.npy` | Generated original vectors |
| `models/all-minilm-l6-v2-onnx/model.onnx` | 87 MB unquantized export |
| `*.log`, `*.tmp`, `*.bak`, `*.swp`, `.DS_Store` | Temporary/local files |
| Any file with personal data | Privacy |

Safe to commit for this phase:

- source code and docs;
- `config.yaml` and the five small manifests;
- `.env.example` with only blank credentials;
- `data/snapshot/chroma_v1_manifest.json`;
- `data/snapshot/chroma_v1_records.jsonl`;
- `requirements-render.txt`;
- `models/all-minilm-l6-v2-onnx/config.json`;
- `models/all-minilm-l6-v2-onnx/tokenizer.json`;
- `models/all-minilm-l6-v2-onnx/model_quantized.onnx`.

Review `git status` and `git diff --cached` before any commit. Do not use
`git add .` unless you have read the full list.

---

## 3. Snapshot inspection and restore check

```bash
source .venv/bin/activate
python src/chroma_snapshot.py verify
head -n 1 data/snapshot/chroma_v1_records.jsonl
```

Expected snapshot identity:

- collection: `hdfc_facts_v1`
- count: 27
- dimension: 384
- model: `sentence-transformers/all-MiniLM-L6-v2`
- sources: `S1=3`, `S2=6`, `S3=6`, `S4=6`, `S5=6`
- `records_sha256`:
  `sha256:0bbf87bf8b40df25e5aefdb272a1ed93471987d174978b187b11790410a4bafe`

Test restore in a temporary directory only:

```bash
CHROMA_PERSIST_DIR=data/test_chroma_restore \
  python src/chroma_snapshot.py bootstrap-check
```

Run it twice:

- first run: `restored_from_snapshot`
- second run: `existing_verified`

Do not remove or reset `data/chroma/`. Do not point this command at the
original database directory.

---

## 4. Render Free feasibility

Measured local peak RSS for one question:

| Path | Peak RSS |
|---|---:|
| FastAPI import only | ~52 MB |
| Chroma open, 27 records | ~94 MB |
| Original `sentence-transformers` + MiniLM load and encode | ~452 MB |
| ONNX backend load and encode | ~188 MB |

Assessment:

- The original PyTorch path is **too risky for Render Free ~512 MB**, especially
  with uvicorn, HTTP libraries and concurrent requests.
- The ONNX path is **plausible on Render Free** for a single-worker, low-traffic
  assignment demo. It avoids PyTorch entirely and needs no model download.
- This is still a free shared instance: cold starts, CPU contention and an
  unexpected memory spike can affect it. Use `--workers 1`.
- If the host OOMs or the free tier is unsuitable, use the assignment's
  three-minute demo-video fallback rather than buying a larger plan.

---

## 5. Render environment variables

Use a **Web Service**, not a static site.

| Variable | Purpose | Required |
|---|---|---|
| `GROQ_API_KEY` | Groq secret | Yes, for answers |
| `GROQ_MODEL` | Exact Groq model ID | Yes, for answers |
| `EMBEDDING_BACKEND` | Set to `onnx` for the lightweight backend | Yes on Render Free |
| `CHROMA_MODE` | Keep `local`; cloud is billable | Yes, set `local` |
| `CHROMA_PERSIST_DIR` | Optional override. Leave blank in production: the app uses `data/chroma` relative to the Render project root | No — leave blank |
| `SNAPSHOT_BOOTSTRAP` | Keep `1` so startup verification/restore runs | Yes |
| `CORS_ALLOWED_ORIGINS` | Exact Vercel origin: `https://hdfc-fund-facts-assistant.vercel.app` | Yes in production |
| `MAX_REQUEST_BYTES` | Body limit; default 8192 | No |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | Per-IP per-process limit; default 60 | No |
| `GROQ_TIMEOUT_SECONDS` | Per-request timeout; default 30 | No |

Do **not** set `CHROMA_API_KEY`, `CHROMA_TENANT` or `CHROMA_DATABASE`. Those are
only for the billable Chroma Cloud path and are not used here.

### Render service settings

- **Language:** Python
- **Python version:** 3.11
- **Root directory:** repository root (`api/` and requirements files live here)
- **Build command:**

  ```bash
  python -m pip install --upgrade pip && python -m pip install -r requirements-render.txt
  ```

- **Start command:**

  ```bash
  uvicorn api.main:app --host 0.0.0.0 --port $PORT --workers 1
  ```

- **Health check path:** `/api/health`
- **Readiness check:** `/api/ready` (should report `snapshot_bootstrap: true`
  and `embedding_backend: "onnx"`)
- **Persistent disk:** none. The snapshot is recreated on each fresh instance.

---

## 6. Vercel Hobby settings

- **Framework:** Vite / React
- **Root directory:** `frontend`
- **Build command:** `npm run build`
- **Output directory:** `dist`
- **Environment variable:** `VITE_API_BASE_URL=https://hdfc-fund-facts-assistant.onrender.com`

Use the exact Vercel deployment origin in Render CORS:

```text
CORS_ALLOWED_ORIGINS=https://hdfc-fund-facts-assistant.vercel.app
```

If you also use a custom domain, include both exact origins separated by a
comma. Never use `*` and never put Groq or Chroma values in Vercel.

---

## 7. Local validation before any deployment

Run these from the project root on your Mac. They use the temporary restored DB
and mocked Groq calls only:

```bash
cd <project-directory>
source .venv/bin/activate

python src/chroma_snapshot.py verify
CHROMA_PERSIST_DIR=data/test_chroma_restore \
  python src/chroma_snapshot.py bootstrap-check
CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python src/verify_onnx.py
CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python -m unittest api.test_api -v
CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python src/verify_retrieval.py
CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python src/verify_answers.py
CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python src/validate_deployment_config.py
npm --prefix frontend run build

git status --short --untracked-files=all
git check-ignore -v .env .venv data/chroma data/raw \
  frontend/node_modules frontend/dist
```

Do not run `python src/answer.py --question ...` unless you explicitly approve a
live Groq API call.

---

## 8. Costs and limitations

- **GitHub public repo, Vercel Hobby, Render Free, Groq Free:** no paid hosting
  or billable vector database is required for this prototype.
- **Groq Free:** still has rate limits. Refusals and guardrail blocks make no
  Groq call.
- **Render Free:** sleeps when idle; first request after sleep is slow. Memory is
  shared and not guaranteed.
- **Ephemeral Chroma:** any restart rebuilds the 27 records from the snapshot.
  No user questions or generated answers are persisted.
- **Facts can go stale:** the UI shows the saved source timestamp.
- **Scope:** only the original five approved Groww URLs. No new URLs were added.
- **Offline verification only:** no live Groq answer was captured into the
  repository; hosted checks used read-only `GET` endpoints only.
- The source inventory and sample Q&A now exist as `sources.csv` and
  `docs/sample_qa.md`. Factual sample answers remain `PENDING CAPTURE` until a
  real UI/API response is saved.

---

## 9. Reasons to use the three-minute demo-video fallback

Use the assignment's video fallback instead of live hosting if any of these
matter more than a public URL:

1. You need a guaranteed three-minute demonstration with no cold-start wait.
2. Render Free sleeps or returns OOM/503 errors during the demo window.
3. Groq Free rate limits or network latency make live answers unreliable.
4. The evaluator needs deterministic answers; a recorded video avoids model
   variability.
5. You do not want a public endpoint receiving unknown traffic.
6. You want to avoid any risk of accidental paid upgrades.

The local app remains the primary working prototype; the video can show the same
real UI, guardrails and evidence panel without depending on free-tier hosting.
