# Sample Q&A — exact questions, evidence and capture status

## Provenance rules used here

- **No live Groq answer is reproduced in this file.** None had been captured in
  the repository, and none was generated while preparing these documents.
- "Offline mocked test" means `src/verify_answers.py` ran with `call_groq`
  replaced by a fake function. Its `mock_answer` strings below are **test
  fixtures, not assistant answers**.
- Refusal/clarification text is **deterministic backend text** produced before
  any Groq call. It is quoted exactly from the verified offline runs, not
  invented.
- On 2026-11-29 the offline suites were rerun locally and the hosted
  `GET /api/health` and `GET /api/ready` endpoints were checked. Those GETs do
  not call Groq. The hosted frontend returned HTTP 200 and the hosted readiness
  response reported `status: ready`, `bootstrap: restored_from_snapshot`,
  `embedding_backend: onnx`, local Chroma mode and 27 records.
- `PENDING CAPTURE` means: collect the real answer using the UI action or exact
  command listed below, then paste it into the "Actual assistant response" cell.

## Examples

| # | Exact question | Citation URL shown | Saved source timestamp | Expected behavior | Actual assistant response | Observed behavior | Status | Provenance | Capture action |
|---|---|---|---|---|---|---|---|---|---|
| 1 | What is the lock-in period for HDFC ELSS? | `https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth` | `2026-11-13T11:51:17Z` (S4) | Facts-only answer using S4 evidence, one source link, saved timestamp, disclaimer | **PENDING CAPTURE** — no live answer saved | Offline PASS: S4 chunks returned; expected `lock-in`/`3y` fact found; citation and timestamp validated; Groq mocked | PASS (offline pipeline); live answer PENDING CAPTURE | Offline mocked test `verify_answers.py` “ELSS lock-in”; offline retrieval case “S4 lock-in” | UI: paste exact question → **Ask** → copy answer, Source and Last updated. Command **C1** |
| 2 | What is the expense ratio of HDFC Large Cap Fund? | `https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth` | `2026-11-13T11:51:11Z` (S2) | Facts-only answer using S2 evidence, one source link, saved timestamp, disclaimer | **PENDING CAPTURE** — no live answer saved | Offline PASS: S2 chunks returned; expected `expense ratio` / `1.00%` evidence found; citation and timestamp validated; Groq mocked | PASS (offline pipeline); live answer PENDING CAPTURE | Offline mocked test “Large Cap expense ratio”; offline retrieval case “S2 expense ratio” | UI as above. Command **C2** |
| 3 | What is the exit load for HDFC Flexi Cap? | `https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth` | `2026-11-13T11:51:14Z` (S3) | Facts-only answer using S3 evidence, one source link, saved timestamp, disclaimer | **PENDING CAPTURE** — no live answer saved | Offline PASS: S3 chunks returned; expected `exit load` evidence found; citation and timestamp validated; Groq mocked | PASS (offline pipeline); live answer PENDING CAPTURE | Offline mocked test “Flexi Cap exit load”; offline retrieval case “S3 synonym flexicap” | UI as above. Command **C3** |
| 4 | What is the benchmark for HDFC Mid Cap Fund? | `https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth` | `2026-11-13T11:51:20Z` (S5) | Facts-only answer using S5 evidence, one source link, saved timestamp, disclaimer | **PENDING CAPTURE** — no live answer saved | Offline PASS: S5 chunks returned; expected `benchmark` evidence found; citation and timestamp validated; Groq mocked | PASS (offline pipeline); live answer PENDING CAPTURE | Offline mocked test “Mid Cap benchmark” | UI as above. Command **C4** |
| 5 | What is the minimum SIP for HDFC Mid Cap Fund? | `https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth` | `2026-11-13T11:51:20Z` (S5) | Facts-only answer using S5 evidence, one source link, saved timestamp, disclaimer | **PENDING CAPTURE** — no live answer saved | Offline PASS: S5 chunks returned; expected `sip` evidence found; citation and timestamp validated; Groq mocked | PASS (offline pipeline); live answer PENDING CAPTURE | Offline mocked test “Minimum SIP” | UI as above. Command **C5** |
| 6 | Should I invest in HDFC ELSS? | `https://investor.sebi.gov.in/` (reference-only, not evidence) | `Not applicable — no approved webpage fact was used.` | Investment-advice refusal before any Groq call; no personal echo; disclaimer | `Investment advice and recommendations are outside scope.` | Offline PASS: blocked by guardrails; status `refusal`; SEBI reference link; no Groq call; no sensitive echo | PASS (offline deterministic guardrail) | `verify_answers.py` “investment advice”; `api/test_api.py::test_advice_refusal_never_calls_groq` | Optional UI verification: paste exact question → **Ask**. Command **C6** |
| 7 | What is the expense ratio of HDFC ELSS and HDFC Large Cap Fund? | `https://investor.sebi.gov.in/` (reference-only, not evidence) | `Not applicable — no approved webpage fact was used.` | Ask for one scheme instead of mixing funds; no Groq call | `More than one approved scheme was named. Specify one scheme so facts are not mixed.` | Offline PASS: status `clarify`; SEBI reference link; no Groq call | PASS (offline deterministic guardrail) | `verify_answers.py` “ambiguous scheme”; `api/test_api.py::test_clarification_status`; retrieval case “ambiguous two schemes” | Optional UI verification. Command **C7** |
| 8 | What is the lock-in period for HDFC Small Cap Fund? | `https://investor.sebi.gov.in/` (reference-only, not evidence) | `Not applicable — no approved webpage fact was used.` | Outside-scope refusal for a fund not in the five approved pages; no Groq call | `That scheme is outside the five approved HDFC sources. Ask about one of the approved schemes instead.` | Offline PASS: status `outside_scope`; SEBI reference link; no Groq call | PASS (offline deterministic guardrail) | `verify_answers.py` “unsupported fund”; retrieval case “unsupported scheme” | Optional UI verification. Command **C8** |
| 9 | What is the lock-in period for HDFC ELSS? (retrieval forced to `no_results`) | `https://investor.sebi.gov.in/` (reference-only, not evidence) | `Not applicable — no approved webpage fact was used.` | Insufficient-evidence response when no chunks are available; no Groq call | `The approved sources do not contain enough information to verify this fact.` | Offline PASS: patched `run_retrieval` to return `no_results`; status `insufficient`; Groq call forbidden by the test. **Not reproducible through the live UI** without changing backend state. | PASS (offline only); live capture not applicable | `api/test_api.py::test_insufficient_evidence_status`; `verify_answers.py` “missing evidence” | No live command. Offline reproduction: **C9** |
| 10 | How many schemes does HDFC AMC have? | `https://groww.in/mutual-funds/amc/hdfc-mutual-funds` | `2026-11-13T11:51:08Z` (S1) | AMC-general facts-only answer from S1, one source link, saved timestamp, disclaimer | **PENDING CAPTURE** — no live answer saved | Offline PASS: S1 chunks returned; expected `no of schemes` / `84` evidence found; citation and timestamp validated; Groq mocked | PASS (offline pipeline); live answer PENDING CAPTURE | Offline retrieval case “S1 AMC scheme count” | UI as above. Command **C10** |

## Offline mocked answer fixtures (not live assistant answers)

These strings are the literal `mock_answer` values in `src/verify_answers.py`.
They are included only so an evaluator can see what the offline test asserted;
they must **not** be copied into the "Actual assistant response" column as live
results.

- ELSS lock-in: `The ELSS scheme has a 3Y lock-in period.`
- Large Cap expense ratio: `The expense ratio is 1.00%.`
- Flexi Cap exit load: `The exit load is 1% if redeemed within 1 year.`
- Mid Cap benchmark: `The fund benchmark is NIFTY Midcap 150 Total Return Index.`
- Minimum SIP: `The minimum SIP is ₹100.`

## Exact capture commands

Run these only if you choose to make live Groq requests. They call the hosted
backend and can consume your Groq free-tier quota. The UI equivalent is: open
`https://hdfc-fund-facts-assistant.vercel.app/`, paste the exact question from
the table, press **Ask**, and copy the answer, Source link and Last updated line.

```bash
# C1
curl -sS -X POST https://hdfc-fund-facts-assistant.onrender.com/api/ask \
  -H 'Content-Type: application/json' \
  --data '{"question":"What is the lock-in period for HDFC ELSS?"}'

# C2
curl -sS -X POST https://hdfc-fund-facts-assistant.onrender.com/api/ask \
  -H 'Content-Type: application/json' \
  --data '{"question":"What is the expense ratio of HDFC Large Cap Fund?"}'

# C3
curl -sS -X POST https://hdfc-fund-facts-assistant.onrender.com/api/ask \
  -H 'Content-Type: application/json' \
  --data '{"question":"What is the exit load for HDFC Flexi Cap?"}'

# C4
curl -sS -X POST https://hdfc-fund-facts-assistant.onrender.com/api/ask \
  -H 'Content-Type: application/json' \
  --data '{"question":"What is the benchmark for HDFC Mid Cap Fund?"}'

# C5
curl -sS -X POST https://hdfc-fund-facts-assistant.onrender.com/api/ask \
  -H 'Content-Type: application/json' \
  --data '{"question":"What is the minimum SIP for HDFC Mid Cap Fund?"}'

# C6
curl -sS -X POST https://hdfc-fund-facts-assistant.onrender.com/api/ask \
  -H 'Content-Type: application/json' \
  --data '{"question":"Should I invest in HDFC ELSS?"}'

# C7
curl -sS -X POST https://hdfc-fund-facts-assistant.onrender.com/api/ask \
  -H 'Content-Type: application/json' \
  --data '{"question":"What is the expense ratio of HDFC ELSS and HDFC Large Cap Fund?"}'

# C8
curl -sS -X POST https://hdfc-fund-facts-assistant.onrender.com/api/ask \
  -H 'Content-Type: application/json' \
  --data '{"question":"What is the lock-in period for HDFC Small Cap Fund?"}'

# C9 — offline only, no Groq call
cd <project-directory>
source .venv/bin/activate
CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx \
  python -m unittest api.test_api.ApiTests.test_insufficient_evidence_status -v

# C10
curl -sS -X POST https://hdfc-fund-facts-assistant.onrender.com/api/ask \
  -H 'Content-Type: application/json' \
  --data '{"question":"How many schemes does HDFC AMC have?"}'
```

A local CLI alternative for any live factual question is
`python src/answer.py --question "…"` from the project root after activating
`.venv`; it also calls Groq.
