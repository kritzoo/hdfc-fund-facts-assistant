#!/usr/bin/env python3
"""Phase 8 OFFLINE tests for the FastAPI layer.

Every Groq call is mocked. The local embedding model and the existing ChromaDB
collection are read only. No question is logged and no live API request is made.

Run from the project root:

    source .venv/bin/activate
    python -m unittest api.test_api -v
"""

import json
import os
import re
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for _path in (str(SRC_DIR), str(PROJECT_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from fastapi.testclient import TestClient  # noqa: E402

import answer  # noqa: E402
import api.main as api_main  # noqa: E402
import retrieve  # noqa: E402

ELSS_QUESTION = "What is the lock-in period for HDFC ELSS?"
ADVICE_QUESTION = "Should I invest in HDFC ELSS?"
AMBIGUOUS_QUESTION = "What is the expense ratio of HDFC ELSS and HDFC Large Cap Fund?"
PII_QUESTION = "My PAN is ABCDE1234F — can you check my account?"


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        api_main.reset_rate_limits()

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = retrieve.load_config()
        cls.model = retrieve.load_model(cls.config)
        top = retrieve.run_retrieval(ELSS_QUESTION, cls.config, model=cls.model)
        if not top.items:
            raise RuntimeError("Offline fixtures need real ELSS evidence from ChromaDB.")
        cls.top_chunk_id = top.items[0].chunk_id
        cls.expected_chunk_ids = [item.chunk_id for item in top.items]
        cls.expected_url = cls.config["sources"]["S4"]["url"]

        # Reuse the already-loaded model inside the API too; no second load.
        cls.model_patch = patch.object(api_main.retrieve, "load_model", return_value=cls.model)
        cls.model_patch.start()
        api_main.reset_state()
        cls.client = TestClient(api_main.app)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.model_patch.stop()

    def post(self, question, llm_text=None, llm_error=None, forbid_llm=False):
        """Call /api/ask with all external seams replaced by offline fakes."""
        text = llm_text
        if text is None:
            text = "The ELSS scheme has a 3Y lock-in period.\nCHUNK_ID: {}".format(self.top_chunk_id)
        with ExitStack() as stack:
            stack.enter_context(patch.object(
                answer, "load_credentials",
                return_value=("offline-placeholder-key", "offline-placeholder-model"),
            ))
            stack.enter_context(patch.object(answer, "create_client", return_value=object()))
            if forbid_llm:
                stack.enter_context(patch.object(
                    answer, "call_groq",
                    side_effect=AssertionError("Groq must not be called for this request"),
                ))
            elif llm_error is not None:
                stack.enter_context(patch.object(answer, "call_groq", side_effect=RuntimeError(llm_error)))
            else:
                stack.enter_context(patch.object(answer, "call_groq", return_value=text))
            return self.client.post("/api/ask", json={"question": question})

    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["service"], "hdfc-fund-facts-api")
        self.assertEqual(body["knowledge_base"], "hdfc_facts_v1")
        self.assertIn("embedding_model_loaded", body)
        self.assertEqual(set(body), {
            "status", "service", "knowledge_base", "embedding_model_loaded"
        })

    def test_answer_status_citation_timestamp_disclaimer(self):
        response = self.post(ELSS_QUESTION)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "answer")
        self.assertEqual(body["answer"], "The ELSS scheme has a 3Y lock-in period.")
        self.assertEqual(body["citation_url"], self.expected_url)
        self.assertTrue(body["citation_url"].startswith("https://groww.in/mutual-funds/"))
        self.assertRegex(body["last_updated"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        self.assertEqual(body["disclaimer"], "Facts-only. No investment advice.")
        self.assertNotRegex(body["answer"], r"https?://")
        self.assertEqual(len(re.findall(r"https?://", body["citation_url"])), 1)

    def test_evidence_is_real_retrieval_data(self):
        body = self.post(ELSS_QUESTION).json()
        rows = body["evidence"]
        self.assertEqual(len(rows), len(self.expected_chunk_ids))
        self.assertEqual([row["chunk_id"] for row in rows], self.expected_chunk_ids)
        required = {"rank", "chunk_id", "source_id", "scheme_name", "section", "text", "distance"}
        for row in rows:
            self.assertEqual(set(row), required)
            self.assertTrue(row["chunk_id"])
            self.assertTrue(row["source_id"])
            self.assertTrue(row["text"])
            self.assertIsInstance(row["rank"], int)
            self.assertTrue(row["distance"] is None or isinstance(row["distance"], (int, float)))
        self.assertEqual(rows[0]["source_id"], "S4")

    def test_advice_refusal_never_calls_groq(self):
        body = self.post(ADVICE_QUESTION, forbid_llm=True).json()
        self.assertEqual(body["status"], "refusal")
        self.assertEqual(body["citation_url"], answer.SEBI_REFERENCE_URL)
        self.assertEqual(body["last_updated"], answer.LAST_UPDATED_NOT_APPLICABLE)
        self.assertEqual(body["disclaimer"], answer.DISCLAIMER)
        self.assertEqual(body["evidence"], [])
        self.assertIn("advice", body["answer"].lower())

    def test_clarification_status(self):
        body = self.post(AMBIGUOUS_QUESTION, forbid_llm=True).json()
        self.assertEqual(body["status"], "clarify")
        self.assertIn("one", body["answer"].lower())
        self.assertEqual(body["citation_url"], answer.SEBI_REFERENCE_URL)

    def test_insufficient_evidence_status(self):
        no_results = retrieve.RetrievalResult(
            "no_results", retrieve.RetrievalPlan("ready", "S4"), message="no stored chunks"
        )
        with patch.object(answer.retrieve, "run_retrieval", return_value=no_results):
            body = self.post(ELSS_QUESTION, forbid_llm=True).json()
        self.assertEqual(body["status"], "insufficient")
        self.assertEqual(body["citation_url"], answer.SEBI_REFERENCE_URL)
        self.assertEqual(body["evidence"], [])

    def test_pii_is_stopped_and_not_echoed(self):
        response = self.post(PII_QUESTION, forbid_llm=True)
        body = response.json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(body["status"], "refusal")
        self.assertNotIn("ABCDE1234F", response.text)
        self.assertTrue(body["question_display"].startswith("[withheld"))
        self.assertEqual(body["evidence"], [])

    def test_api_error_status_and_no_secret_leak(self):
        body = self.post(ELSS_QUESTION, llm_error="429 rate limit exceeded").json()
        self.assertEqual(body["status"], "error")
        self.assertIn("rate limit", body["answer"].lower())
        self.assertEqual(body["citation_url"], answer.SEBI_REFERENCE_URL)
        self.assertNotIn("offline-placeholder", json.dumps(body))
        self.assertNotIn("GROQ_API_KEY", json.dumps(body))

    def test_empty_question_is_handled_by_backend(self):
        body = self.post("", forbid_llm=True).json()
        self.assertEqual(body["status"], "refusal")
        self.assertIn("enter a question", body["answer"].lower())

    def test_cors_allows_only_vite_origins(self):
        allowed = self.client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        self.assertEqual(allowed.headers.get("access-control-allow-origin"), "http://localhost:5173")
        other = self.client.get("/api/health", headers={"Origin": "http://localhost:8000"})
        self.assertIsNone(other.headers.get("access-control-allow-origin"))

    def test_cors_origins_are_environment_configurable(self):
        with patch.dict(os.environ, {
            "CORS_ALLOWED_ORIGINS": "https://app.example.com, https://www.example.com"
        }):
            self.assertEqual(
                api_main.load_allowed_origins(),
                ["https://app.example.com", "https://www.example.com"],
            )
        with patch.dict(os.environ, {"CORS_ALLOWED_ORIGINS": "https://*"}):
            with self.assertRaises(ValueError):
                api_main.load_allowed_origins()

    def test_ready_endpoint_reports_checks_without_secrets(self):
        response = self.client.get("/api/ready")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn(body["status"], ("ready", "not_ready"))
        self.assertEqual(body["service"], "hdfc-fund-facts-api")
        self.assertIn("checks", body)
        self.assertIn("details", body)
        for key in ("config", "cors_configuration", "chroma_records",
                    "embedding_dependency", "groq_credentials", "snapshot_bootstrap"):
            self.assertIsInstance(body["checks"][key], bool)
        self.assertNotIn("GROQ_API_KEY", response.text)
        self.assertNotIn("CHROMA_API_KEY", response.text)
        self.assertNotIn("question", response.text)

    def test_request_body_is_size_limited(self):
        oversized = ('{"question":"' + ("a" * 9000) + '"}').encode("utf-8")
        response = self.client.post(
            "/api/ask", content=oversized, headers={"Content-Type": "application/json"}
        )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.json()["status"], "error")
        self.assertNotIn("a" * 100, response.text)

    def test_rate_limit_returns_generic_429(self):
        with patch.object(api_main, "RATE_LIMIT_REQUESTS_PER_MINUTE", 1):
            api_main.reset_rate_limits()
            first = self.post(ELSS_QUESTION, forbid_llm=True)
            self.assertEqual(first.status_code, 200)
            second = self.client.post("/api/ask", json={"question": ELSS_QUESTION})
            self.assertEqual(second.status_code, 429)
            self.assertEqual(second.json()["status"], "error")
            self.assertNotIn(ELSS_QUESTION, second.text)
        api_main.reset_rate_limits()

    def test_groq_credentials_can_come_from_environment_only(self):
        fake_env_path = PROJECT_ROOT / "no-env-file-for-this-test"
        with patch.object(answer, "ENV_PATH", fake_env_path), patch.dict(os.environ, {
            "GROQ_API_KEY": "unit-test-key",
            "GROQ_MODEL": "unit-test-model",
        }):
            api_key, model = answer.load_credentials()
        self.assertTrue(api_key)
        self.assertTrue(model)
        self.assertFalse(fake_env_path.exists())


class FrontendWiringTests(unittest.TestCase):
    """Offline source checks: the UI must call the API, not simulate answers."""

    @classmethod
    def setUpClass(cls) -> None:
        src_dir = PROJECT_ROOT / "frontend" / "src"
        cls.files = {
            path.name: path.read_text(encoding="utf-8")
            for path in src_dir.rglob("*")
            if path.is_file()
        }
        cls.all_text = "\n".join(cls.files.values())
        cls.index_html = (PROJECT_ROOT / "frontend" / "index.html").read_text(encoding="utf-8")

    def test_buttons_call_the_real_api(self):
        app = self.files["App.jsx"]
        self.assertIn("fetch(", app)
        self.assertIn("/api/ask", app)
        self.assertIn("JSON.stringify({ question: text })", app)
        self.assertIn("setPhase('loading')", app)
        self.assertNotIn("setTimeout", app)
        self.assertIn("onSubmit(question)", self.files["QuestionForm.jsx"])
        self.assertIn('type="submit"', self.files["QuestionForm.jsx"])
        self.assertIn("onPick(example)", self.files["ExampleQuestions.jsx"])
        self.assertIn("onPick={ask}", app)
        self.assertIn("onRetry={() => ask(lastQuestion)}", app)
        self.assertIn("copyText(text)", app)

    def test_no_stitch_demo_data_or_invented_facts(self):
        banned_literals = (
            "schemeDatabase", "data-target-state", "switchState", "setTimeout",
            "8842", "0.184", "HDFC_ELSS_SID", "ERR_RETRIEVER", "Verified Fact Sheet",
        )
        for literal in banned_literals:
            self.assertNotIn(literal, self.all_text, "demo literal still present: " + literal)
        for pattern in (r"\bSID\b", r"\bKIM\b", r"\bDefen[cs]e\b", r"36 Months", r"₹500"):
            self.assertNotRegex(self.all_text, pattern, "invented claim still present: " + pattern)

    def test_safe_rendering_and_no_browser_storage(self):
        self.assertNotIn("dangerouslySetInnerHTML", self.all_text)
        self.assertNotIn("localStorage", self.all_text)
        self.assertNotIn("sessionStorage", self.all_text)
        self.assertNotIn("innerHTML", self.all_text)

    def test_no_secrets_or_tailwind_cdn(self):
        self.assertNotIn("GROQ_API_KEY", self.all_text)
        self.assertNotIn("VITE_GROQ", self.all_text)
        self.assertNotIn("cdn.tailwindcss.com", self.index_html)
        self.assertIn("VITE_API_BASE_URL", self.files["App.jsx"])

    def test_ranking_wording_and_disclaimer(self):
        panel = re.sub(r"\s+", " ", self.files["RagPanel.jsx"]).lower()
        self.assertIn("ranking measurement", panel)
        self.assertIn("not a confidence percentage", panel)
        self.assertIn("Facts-only. No investment advice.", self.all_text)
        self.assertIn("Last updated from sources:", self.all_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
