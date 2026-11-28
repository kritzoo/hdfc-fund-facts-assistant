# Deployment Checklist — HDFC Fund Facts Assistant

**Status: preparation only.** Nothing here has been deployed, committed,
pushed, or sent to a cloud account. Do not run the Chroma migration or a live
Groq call until you explicitly decide to.

---

## 1. What is ready now

- The existing 27 local Chroma records are untouched.
- Retrieval defaults to local `PersistentClient`; cloud is opt-in.
- A separate migration script copies precomputed vectors without re-embedding.
- FastAPI has configurable CORS, health/readiness, body-size and rate limits.
- Groq credentials are read from host environment first; no `.env` file is
  required on Render.
- The React frontend uses `VITE_API_BASE_URL` with a localhost fallback.
- All Groq/Chroma secrets remain server-side.

---

## 2. GitHub precautions (before the first commit)

Run these from the project root on your Mac:

```bash
cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
git status --short
git check-ignore -v .env .venv data/chroma data/raw frontend/node_modules frontend/dist .DS_Store
git log --all --oneline -- .env
```

Current audit result: there is **no Git history and no remote**, so `.env` was
never tracked. Keep it that way.

Never commit:

| Path / pattern | Why |
|---|---|
| `.env`, `frontend/.env*` | Real credentials |
| `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/` | Local Python state |
| `node_modules/`, `frontend/dist/`, `.vite/` | Generated frontend files |
| `data/chroma/`, `*.sqlite3`, `*.bin` | Local vector database |
| `data/raw/` | Large scraped HTML and robots snapshot |
| `data/embeddings/vectors.npy`, `*.npy`, model binaries | Generated vectors/model files |
| `*.log`, `*.tmp`, `*.bak`, `*.swp`, `.DS_Store` | Temporary/local files |
| `design/stitch-original/*.zip` | Generated design archive; readable design files are kept |
| Any file with personal data | Privacy |

Safe to commit: source code, docs, `config.yaml`, `.env.example` with blank
values, small manifests/JSONL ID maps, `frontend/package-lock.json`, and the
readable Stitch design files.

Recommended private-repo rule: review `git status --short` and
`git diff --cached` before every commit. Do not use `git add .` until you are
comfortable reading the list.

---

## 3. Environment variables

### Render (server-side; never in Vercel)

| Variable | Purpose | Required |
|---|---|---|
| `GROQ_API_KEY` | Groq secret | Yes, for answers |
| `GROQ_MODEL` | Exact Groq model ID | Yes, for answers |
| `CHROMA_MODE` | `local` or `cloud`; default `local` | No locally; `cloud` in target |
| `CHROMA_API_KEY` | Chroma Cloud secret | Only in cloud mode |
| `CHROMA_TENANT` | Chroma Cloud tenant | Only in cloud mode |
| `CHROMA_DATABASE` | Chroma Cloud database | Only in cloud mode |
| `CORS_ALLOWED_ORIGINS` | Comma-separated HTTPS frontend origins | Yes in production |
| `MAX_REQUEST_BYTES` | Body limit; default 8192 | No |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | Per-IP per-process limit; default 60 | No |
| `GROQ_TIMEOUT_SECONDS` | Per-request timeout; default 30 | No |

Do not put any of these in `VITE_` variables.

### Vercel (public browser configuration only)

| Variable | Purpose |
|---|---|
| `VITE_API_BASE_URL` | HTTPS Render API URL, e.g. `https://your-api.onrender.com` |

`VITE_` values are visible to visitors. This one is a URL, not a secret.

---

## 4. Chroma Cloud migration steps

1. Keep the local collection in `data/chroma/` untouched.
2. Create the Chroma Cloud database/tenant in your own account when ready.
3. Set `CHROMA_API_KEY`, `CHROMA_TENANT`, `CHROMA_DATABASE` on your Mac for the
   migration command (or export them in a temporary shell session).
4. Run the safe dry run first:

   ```bash
   source .venv/bin/activate
   python src/migrate_chroma_cloud.py --dry-run
   ```

   Expected: 27 exact IDs, shape `(27, 384)`, approved model and sources, and
   `RESULT: READY`. No cloud client is created.

5. Only if the dry run passes, run the write:

   ```bash
   CHROMA_MODE=cloud \
   CHROMA_API_KEY=... \
   CHROMA_TENANT=... \
   CHROMA_DATABASE=... \
   python src/migrate_chroma_cloud.py --apply
   ```

   The script refuses to overwrite a different non-empty destination and never
   deletes/resets a collection.

6. Set `CHROMA_MODE=cloud` and the three `CHROMA_*` variables on Render.
7. Restart Render and call `GET /api/ready`. It should be `ready`.

No migration has been run. No cloud account was contacted.

---

## 5. Render API settings

Use a **Web Service**, not a static site.

- **Language:** Python
- **Python version:** 3.11 recommended
- **Root directory:** repository root (where `api/` and `requirements.txt` live)
- **Build command:**

  ```bash
  python -m pip install --upgrade pip && python -m pip install -r requirements.txt
  ```

- **Start command:**

  ```bash
  uvicorn api.main:app --host 0.0.0.0 --port $PORT
  ```

- **Health check path:** `/api/health`
- **Readiness check:** `/api/ready` (manual or platform probe after startup)

### Memory and dependency notes

- `sentence-transformers` installs PyTorch, which is large. A small/free
  instance may be slow to build or run out of memory.
- Prefer at least **1 GB RAM** for the demo; 512 MB is likely tight.
- The first real request may download MiniLM from Hugging Face. If your plan
  allows it, add a one-time build-time model download:
  `python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"`.
  That uses build network time but reduces first-request delay.
- No `.env` file is deployed. Credentials come from Render environment
  variables. `config.yaml` and the small manifests must be committed.
- Rate limiting is in-process: it resets on restart and is per instance. If you
  scale to multiple instances, add platform-level/CDN rate limiting.

---

## 6. Vercel frontend settings

- **Framework:** Vite / React
- **Root directory:** `frontend`
- **Build command:** `npm run build`
- **Output directory:** `dist`
- **Environment variable:** `VITE_API_BASE_URL=https://your-api.onrender.com`
- Use HTTPS for the production API URL.
- Add the exact Vercel origin to Render's `CORS_ALLOWED_ORIGINS`, for example
  `https://your-app.vercel.app`. No wildcard.
- Do not add Groq, Chroma or any other secret to Vercel.

The Stitch-inspired CSS/design in `design/stitch-original/` is preserved; no
demo data, Tailwind CDN or fabricated facts were added.

---

## 7. Local validation before any deployment

```bash
cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
source .venv/bin/activate

python -m unittest api.test_api -v
python src/verify_retrieval.py
python src/verify_answers.py
python src/validate_deployment_config.py
python src/migrate_chroma_cloud.py --dry-run
npm --prefix frontend run build
git status --short
git check-ignore -v .env .venv data/chroma data/raw frontend/node_modules frontend/dist
```

Do not run `python src/answer.py --question ...` unless you explicitly approve
a live Groq call.

---

## 8. Costs and limitations

- **Groq:** charged per token; refusals and guardrail blocks make no call.
- **Chroma Cloud:** plan-dependent storage/request charges.
- **Render:** monthly compute; larger RAM costs more. Free instances sleep.
- **Vercel:** static frontend is usually free for a personal demo.
- Only five approved Groww pages are covered. No new URLs were invented.
- Facts can go stale; the displayed timestamp is the saved source time.
- No live Groq answer has been verified in this deployment-prep phase.
- `sources.csv` is missing; `config.yaml` is the five-source inventory.
- `docs/sample_qa.md` is missing; offline verifiers contain mocked cases only.
- Disclaimer is present in backend, API and UI.

---

## 9. Blockers before real deployment

1. Create the private GitHub repo and decide the exact commit set.
2. Create Chroma Cloud credentials and run the migration with `--apply`.
3. Put Groq and Chroma credentials on Render; never in Vercel.
4. Deploy the API and confirm `/api/ready` says `ready`.
5. Deploy the frontend with `VITE_API_BASE_URL` set to the HTTPS API URL.
6. Add the Vercel origin to `CORS_ALLOWED_ORIGINS` and restart Render.
7. Decide whether to accept cold starts/model download on your Render plan.

No deployment, remote resource creation, commit or push has been performed.
