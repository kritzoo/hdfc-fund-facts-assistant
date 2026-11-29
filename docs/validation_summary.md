# Validation Summary

**Prepared:** 2026-11-29. **Repository state:** `main` at `0fd152a` before the
documentation files below were added. No application code, embeddings, ChromaDB
records, Groq logic or deployment settings were changed.

This file reports only evidence that exists in the repository or was produced by
the safe checks described here. It separates three kinds of evidence:

1. **Automated offline tests** — rerun locally on 2026-11-29; Groq is mocked or
   not called, and ChromaDB is read through the temporary restored copy.
2. **Safe hosted checks** — public `GET` requests to the deployed endpoints on
   2026-11-29. These did not call Groq and did not post a question.
3. **User-confirmed hosted testing** — reported by the project owner as manual
   live testing of the deployed application. It was not re-created here because
   that would require live Groq requests.

---

## 1. Ingestion artifacts (source validation and pipeline stages)

| Stage | Evidence file | Verified result |
|---|---|---|
| Scraping | `data/scrape_manifest.json` | `5` approved URLs, `5` succeeded, `0` failed; HTTP 200 for each; `robots.txt` checked at `2026-11-13T11:51:05Z`. Retrieval times: S1 `11:51:08Z`, S2 `11:51:11Z`, S3 `11:51:14Z`, S4 `11:51:17Z`, S5 `11:51:20Z` (all 2026-11-13). |
| Loading and cleaning | `data/cleaned/load_manifest.json` | `documents_expected: 5`, `documents_loaded: 5`, `documents_failed: 0`, `sections_total: 27`, `warnings_total: 0`. |
| Section-aware chunking | `data/chunks/chunk_manifest.json` | `chunks_created: 27`; by source S1=3, S2=6, S3=6, S4=6, S5=6; `over_budget: 0`; maximum embedding tokens `220` against a `240` safe budget; one intentionally excluded S1 multi-fund directory section. The manifest records `21` informational warnings for complete atomic sections kept intact, not failures. |
| Embeddings | `data/embeddings/embedding_manifest.json` | `vector_count: 27`, `dimension: 384`, `dtype: float32`, normalized, model `sentence-transformers/all-MiniLM-L6-v2`, `oversized_inputs: 0`. |
| ChromaDB snapshot | `data/snapshot/chroma_v1_manifest.json` and `chroma_v1_records.jsonl` | Collection `hdfc_facts_v1`, `27` records, cosine distance, checksum `sha256:0bbf87bf8b40df25e5aefdb272a1ed93471987d174978b187b11790410a4bafe`; ID/text/metadata/vector comparison exact (max delta `7.5e-09`). |

---

## 2. Automated offline test results (rerun 2026-11-29)

All commands were run from the project root on macOS with `.venv` activated.
Tests used `CHROMA_PERSIST_DIR=data/test_chroma_restore` or a fresh subdirectory
under it, and `EMBEDDING_BACKEND=onnx` where shown. No live Groq question was
asked.

| Check | Command | Result |
|---|---|---|
| Snapshot verification | `python src/chroma_snapshot.py verify` | **6 PASS / 0 FAIL** — manifest, checksum, 27 IDs, source counts, vectors, privacy. |
| Fresh restore then re-check | `CHROMA_PERSIST_DIR=data/test_chroma_restore/doc_check python src/chroma_snapshot.py bootstrap-check` (twice) | First: `restored_from_snapshot`, **1 PASS / 0 FAIL**. Second: `existing_verified`, **1 PASS / 0 FAIL**. Populated records were never overwritten. |
| ONNX consistency | `CHROMA_PERSIST_DIR=data/test_chroma_restore python src/verify_onnx.py` | **19 PASS / 0 FAIL**, `RESULT: READY`. Nine question embeddings: max delta `0.0474`, min cosine `0.966081`; all 17 retrieval cases kept the same order for the original and ONNX backends. |
| Retrieval | `CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx python src/verify_retrieval.py` | **26 PASS / 0 WARNINGS / 0 FAIL**. Guardrails, aliases, all five source IDs, evidence alignment, approved URLs, distance order and unchanged record count. |
| Answer generation and citations (mocked Groq) | `CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx python src/verify_answers.py` | **22 PASS / 0 WARNINGS / 0 FAIL**. Five fact cases, six guard cases, six fail-closed cases, missing evidence/metadata and guardrail probe. |
| API and frontend wiring | `CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx python -m unittest api.test_api -v` | **20 tests, all OK** — 15 API tests and 5 frontend wiring tests. One ChromaDB deprecation warning appeared; no test failure. |
| Deployment configuration | `CHROMA_PERSIST_DIR=data/test_chroma_restore EMBEDDING_BACKEND=onnx python src/validate_deployment_config.py` | **17 PASS / 0 WARNINGS / 0 FAIL**, `RESULT: READY`, after `sources.csv` and `docs/sample_qa.md` were added. Before those files existed the same check reported 15 PASS / 2 warnings / 0 FAIL. |
| Frontend production build | `npm --prefix frontend run build` | **PASS** — Vite 8.4.0, 24 modules transformed, `dist/` produced, built in about 100 ms. |

---

## 3. Safe hosted checks (2026-11-29)

These were ordinary HTTP `GET` requests to public endpoints. No question was
posted and no Groq call was made.

| Endpoint | Result |
|---|---|
| `https://hdfc-fund-facts-assistant.vercel.app/` | HTTP **200** |
| `https://hdfc-fund-facts-assistant.onrender.com/api/health` | HTTP **200**; `{"status":"ok","service":"hdfc-fund-facts-api","knowledge_base":"hdfc_facts_v1","embedding_model_loaded":true}` |
| `https://hdfc-fund-facts-assistant.onrender.com/api/ready` | HTTP **200**; `status: ready`; all six boolean checks `true`; `details.bootstrap: restored_from_snapshot`; `embedding_backend: onnx`; `chroma.mode: local`; `collection: hdfc_facts_v1`; `record_count: 27` / `expected_record_count: 27` |

The readiness response independently confirms the production storage approach:
`CHROMA_MODE=local` with **no `CHROMA_PERSIST_DIR` override**, so the backend
uses the configured `data/chroma` path relative to the Render project root and
restores it from the committed snapshot on a fresh instance. Chroma Cloud is
not used.

## 4. User-confirmed hosted testing

The project owner reported that the live application at the Vercel URL was
manually tested and is working. That confirmation is recorded here as reported;
no live Groq answer was captured into this repository and no live answer text is
claimed in `docs/sample_qa.md`.

---

## 5. Not performed in this phase

- No live Groq answer was generated, so the five factual sample answers and the
  AMC overview answer in `docs/sample_qa.md` remain `PENDING CAPTURE`.
- No scraping, re-chunking, re-embedding, re-indexing or ChromaDB record change
  was performed.
- No commit, push, rebuild or redeployment was performed by this documentation
  work.
- No paid service or billable vector database was used.
