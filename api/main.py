"""Deployment-ready FastAPI layer over the validated Phase 7B answer pipeline.

What this file does
-------------------
* ``GET  /api/health``  - simple liveness and configuration check.
* ``GET  /api/ready``   - detailed readiness checks, without loading the model.
* ``POST /api/ask``     - calls ``answer.answer_question()`` directly.

What this file deliberately does NOT do
---------------------------------------
* No CLI subprocess and no parsing of printed stdout.
* No second retrieval, guardrail or citation implementation.
* No logging of the raw question. A question containing personal data must be
  stopped by the existing backend guardrails and never echoed or persisted.
* No Groq key, model ID, prompt text, Chroma credentials or local database path
  in any response.

Deployment notes
----------------
* Secrets come from the host environment (Render dashboard), not from the repo.
* ``CORS_ALLOWED_ORIGINS`` is a comma-separated list of allowed frontend URLs.
* ``CHROMA_MODE=cloud`` switches retrieval to Chroma Cloud; local is default.
* In-process limits are suitable for a single public demo instance. They are
  not a substitute for platform-level rate limiting or a CDN/WAF.

Run locally from the project root:

    source .venv/bin/activate
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for _path in (str(SRC_DIR), str(PROJECT_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import answer  # noqa: E402  (path is prepared above)
import chroma_snapshot  # noqa: E402
import retrieve  # noqa: E402

# Vite's default development origins. No wildcard and no deployed origin until
# one is deliberately supplied through CORS_ALLOWED_ORIGINS.
DEFAULT_ORIGINS: Tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)


def env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    """Read a bounded integer setting. Bad values fall back to the safe default."""
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default
    return max(minimum, min(value, maximum))


def load_allowed_origins() -> List[str]:
    """Read and validate CORS origins. The default is for local development."""
    raw = os.environ.get("CORS_ALLOWED_ORIGINS", "")
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    if not origins:
        return list(DEFAULT_ORIGINS)
    cleaned: List[str] = []
    for origin in origins:
        if "*" in origin:
            raise ValueError("Wildcard CORS origins are not allowed.")
        parsed = urlparse(origin)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("CORS origins must be absolute http(s) URLs.")
        if parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password:
            raise ValueError("CORS origins must not contain paths, queries or credentials.")
        cleaned.append(origin)
    return list(dict.fromkeys(cleaned))


_CORS_ERROR: Optional[str] = None
try:
    ALLOWED_ORIGINS: List[str] = load_allowed_origins()
except ValueError as exc:
    # Fail closed: no browser origin is safer than an accidental localhost
    # production policy. The reason is reported (without secrets) by /api/ready.
    ALLOWED_ORIGINS = []
    _CORS_ERROR = str(exc)

MAX_REQUEST_BYTES = env_int("MAX_REQUEST_BYTES", 8192, 1024, 65536)
RATE_LIMIT_REQUESTS_PER_MINUTE = env_int("RATE_LIMIT_REQUESTS_PER_MINUTE", 60, 1, 600)
RATE_WINDOW_SECONDS = 60.0

app = FastAPI(
    title="HDFC Fund Facts Assistant API",
    version="0.1.0",
    description="Facts-only JSON API. No credentials or raw questions are exposed.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Cached process-local state. The embedding model is large, so it is created
# once on the first real retrieval and reused for every later request. Health
# and readiness checks do not load it.
_CONFIG: Dict[str, Any] | None = None
_MODEL: Any = None
_BOOTSTRAP_STATUS: str = "not_run"

# Simple in-process sliding-window limiter for a single demo instance.
_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)
_RATE_LOCK = threading.Lock()


def get_config() -> Dict[str, Any]:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = retrieve.load_config()
    return _CONFIG


def get_model(config: Dict[str, Any]) -> Any:
    global _MODEL
    if _MODEL is None:
        _MODEL = retrieve.load_model(config)
    return _MODEL


class _LazyEmbeddingModel:
    """Delegate ``encode`` to the cached model, loading it only if needed.

    A blocked question (PII, advice, ambiguity) never reaches retrieval, so it
    should not pay the cost of loading the local embedding model either.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self._config = config

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        return get_model(self._config).encode(*args, **kwargs)


def reset_state() -> None:
    """Test-only helper: forget cached config/model without touching disk."""
    global _CONFIG, _MODEL
    _CONFIG = None
    _MODEL = None


def reset_rate_limits() -> None:
    """Test-only helper: clear the in-process request buckets."""
    with _RATE_LOCK:
        _RATE_BUCKETS.clear()


@app.on_event("startup")
def startup_bootstrap() -> None:
    """Restore the 27-record snapshot only if no populated local collection exists.

    This is a local-filesystem operation. In cloud mode it is skipped because
    Chroma Cloud has its own migration path.
    """
    global _BOOTSTRAP_STATUS
    try:
        config = get_config()
        disabled = os.environ.get("SNAPSHOT_BOOTSTRAP", "1").lower() in ("0", "false", "no")
        if retrieve.get_chroma_mode() != "local" or disabled:
            _BOOTSTRAP_STATUS = "skipped"
            return
        _BOOTSTRAP_STATUS = chroma_snapshot.bootstrap_local_chroma(config)
    except Exception:
        # The reason is available from /api/ready as a failed boolean; no
        # exception detail is printed because it could contain a local path.
        _BOOTSTRAP_STATUS = "failed"


def _limited_response(status_code: int, message: str) -> JSONResponse:
    """Return a generic AskResponse-shaped error with no request details."""
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "error",
            "question_display": "[withheld — request could not be checked safely]",
            "answer": message,
            "citation_url": answer.SEBI_REFERENCE_URL,
            "citation_label": answer.SEBI_LABEL,
            "last_updated": answer.LAST_UPDATED_NOT_APPLICABLE,
            "disclaimer": answer.DISCLAIMER,
            "evidence": [],
        },
    )


@app.middleware("http")
async def request_limits(request: Request, call_next: Any) -> Any:
    """Bound request bodies and question attempts. Never inspect or log content."""
    if request.url.path != "/api/ask":
        return await call_next(request)

    declared = request.headers.get("content-length")
    if declared:
        try:
            if int(declared) > MAX_REQUEST_BYTES:
                return _limited_response(413, "The request is too large. Please ask a shorter question.")
        except ValueError:
            pass

    body = await request.body()
    if len(body) > MAX_REQUEST_BYTES:
        return _limited_response(413, "The request is too large. Please ask a shorter question.")

    client_host = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS[client_host]
        while bucket and now - bucket[0] >= RATE_WINDOW_SECONDS:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_REQUESTS_PER_MINUTE:
            return _limited_response(429, "Too many requests. Please try again shortly.")
        bucket.append(now)

    return await call_next(request)


class AskRequest(BaseModel):
    # Length, PII and scope validation stays in the existing guardrails. An
    # empty string is accepted here so the backend can return a friendly,
    # structured refusal instead of a framework 422.
    question: str = Field(default="", description="Factual question about an approved HDFC scheme.")


class AskResponse(BaseModel):
    status: str
    question_display: str
    answer: str
    citation_url: str
    citation_label: str
    last_updated: str
    disclaimer: str
    evidence: List[Dict[str, Any]] = Field(default_factory=list)


def safe_url(url: str) -> str:
    """Defence in depth: only ever render an absolute http(s) link."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return answer.SEBI_REFERENCE_URL
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return url
    return answer.SEBI_REFERENCE_URL


def api_status(result: answer.AnswerResult) -> str:
    """Map the existing Phase 7B result to the UI's five visible states."""
    if result.status == "answer":
        return "answer"
    if result.status == "error":
        return "error"
    if result.reason == "clarify":
        return "clarify"
    if result.reason == "insufficient":
        return "insufficient"
    return "refusal"


def to_response(result: answer.AnswerResult) -> AskResponse:
    return AskResponse(
        status=api_status(result),
        question_display=result.question_display,
        answer=result.answer_text,
        citation_url=safe_url(result.citation_url),
        citation_label=result.citation_label,
        last_updated=result.last_updated,
        disclaimer=result.disclaimer,
        evidence=result.evidence,
    )


@app.get("/api/health")
def health() -> Dict[str, Any]:
    """No model load, no database write, no request body and no secrets."""
    try:
        config = get_config()
        collection = config["vector_db"]["collection_name"]
        config_ready = True
    except Exception:
        collection = "unavailable"
        config_ready = False
    return {
        "status": "ok" if config_ready else "degraded",
        "service": "hdfc-fund-facts-api",
        "knowledge_base": collection,
        "embedding_model_loaded": _MODEL is not None,
    }


@app.get("/api/ready")
def readiness() -> Dict[str, Any]:
    """Report deployment readiness without loading weights or calling Groq.

    Every value is a boolean, count or fixed label. No secret, raw question or
    local path is returned.
    """
    checks: Dict[str, bool] = {
        "cors_configuration": _CORS_ERROR is None,
        "snapshot_bootstrap": _BOOTSTRAP_STATUS in (
            "existing_verified",
            "restored_from_snapshot",
            "skipped",
        ),
    }
    details: Dict[str, Any] = {"bootstrap": _BOOTSTRAP_STATUS}
    try:
        backend = retrieve.embedding_backend()
        details["embedding_backend"] = backend
    except Exception:
        backend = "unknown"
        details["embedding_backend"] = "unknown"
    config: Optional[Dict[str, Any]] = None

    try:
        config = get_config()
        checks["config"] = True
        details["chroma"] = retrieve.chroma_connection_summary(config)
    except Exception:
        checks["config"] = False
        details["config_error"] = "unavailable"

    if config is not None:
        try:
            collection = retrieve.open_collection(config)
            count = int(collection.count())
            expected = int(config["chroma_manifest"]["expected_count"])
            checks["chroma_records"] = count == expected
            details["record_count"] = count
            details["expected_record_count"] = expected
        except Exception:
            checks["chroma_records"] = False
            details["chroma_error"] = "unavailable"

    try:
        if backend == "onnx":
            import onnxruntime  # noqa: F401  (availability check only)
            import tokenizers  # noqa: F401
        elif backend == "sentence-transformers":
            import sentence_transformers  # noqa: F401
        else:
            raise RuntimeError("unknown embedding backend")
        checks["embedding_dependency"] = True
    except Exception:
        checks["embedding_dependency"] = False

    try:
        answer.load_credentials()
        checks["groq_credentials"] = True
    except Exception:
        checks["groq_credentials"] = False

    return {
        "status": "ready" if all(checks.values()) else "not_ready",
        "service": "hdfc-fund-facts-api",
        "checks": checks,
        "details": details,
    }


@app.post("/api/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """Run one question through the existing backend. Never log the question."""
    try:
        config = get_config()
        result = answer.answer_question(
            payload.question,
            config=config,
            embedding_model=_LazyEmbeddingModel(config),
        )
    except Exception:
        # Fail closed with a generic message. A raw exception could contain
        # user text or an SDK detail, so it is never returned or printed.
        return AskResponse(
            status="error",
            question_display="[withheld — request could not be checked safely]",
            answer="The service could not prepare an answer. Please try again.",
            citation_url=safe_url(answer.SEBI_REFERENCE_URL),
            citation_label=answer.SEBI_LABEL,
            last_updated=answer.LAST_UPDATED_NOT_APPLICABLE,
            disclaimer=answer.DISCLAIMER,
            evidence=[],
        )
    return to_response(result)
