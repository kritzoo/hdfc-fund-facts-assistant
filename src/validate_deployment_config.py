#!/usr/bin/env python3
"""Validate cloud/deployment settings without network calls or model loading.

This script checks files and environment-variable presence only. It never reads
or prints the value of a secret, never creates a cloud client and never calls
Groq or Chroma Cloud.

Run from the project root:

    python src/validate_deployment_config.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for _path in (str(SRC_DIR), str(PROJECT_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import chroma_snapshot  # noqa: E402
import retrieve  # noqa: E402  (path is prepared above)

SECRET_LITERALS = (
    "GROQ_API_KEY",
    "CHROMA_API_KEY",
    "CHROMA_TENANT",
    "CHROMA_DATABASE",
    "VITE_GROQ",
    "VITE_CHROMA",
)


class Report:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.warnings = 0

    def ok(self, label: str, detail: str) -> None:
        self.passed += 1
        print("[PASS]    {}: {}".format(label, detail))

    def warn(self, label: str, detail: str) -> None:
        self.warnings += 1
        print("[WARNING] {}: {}".format(label, detail))

    def fail(self, label: str, detail: str) -> None:
        self.failed += 1
        print("[FAIL]    {}: {}".format(label, detail))

    def summary(self) -> bool:
        print("-" * 64)
        print("PASS:     {}".format(self.passed))
        print("WARNING:  {}".format(self.warnings))
        print("FAIL:     {}".format(self.failed))
        ok = self.failed == 0
        print("RESULT:   {}".format("READY" if ok else "BLOCKED"))
        return ok


def check_required_files(report: Report) -> None:
    required = [
        "config.yaml",
        ".env.example",
        ".gitignore",
        "requirements.txt",
        "requirements-render.txt",
        "api/main.py",
        "frontend/src/App.jsx",
        "frontend/vite.config.js",
        "data/embeddings/embedding_manifest.json",
        "data/chroma_index_manifest.json",
        "data/snapshot/chroma_v1_manifest.json",
        "data/snapshot/chroma_v1_records.jsonl",
        "src/chroma_snapshot.py",
        "src/onnx_embedder.py",
        "models/all-minilm-l6-v2-onnx/config.json",
        "models/all-minilm-l6-v2-onnx/model_quantized.onnx",
        "models/all-minilm-l6-v2-onnx/tokenizer.json",
        "DEPLOYMENT_CHECKLIST.md",
    ]
    missing = [name for name in required if not (PROJECT_ROOT / name).exists()]
    if missing:
        report.fail("required files", "missing: {}".format(", ".join(missing)))
    else:
        report.ok("required files", "all deployment inputs are present")

    optional = {
        "sources.csv": "No CSV source inventory was found; config.yaml remains the source list.",
        "docs/sample_qa.md": "No saved sample Q&A file was found; offline verifiers are the only examples.",
    }
    for name, note in optional.items():
        if (PROJECT_ROOT / name).exists():
            report.ok(name, "present")
        else:
            report.warn(name, note)

    disclaimer_sources = [
        (PROJECT_ROOT / "src" / "answer.py", "Facts-only. No investment advice."),
        (PROJECT_ROOT / "frontend" / "src" / "App.jsx", "Facts-only. No investment advice."),
    ]
    missing_disclaimer = [
        path.name for path, text in disclaimer_sources
        if text not in path.read_text(encoding="utf-8")
    ]
    if missing_disclaimer:
        report.fail("disclaimer", "missing from: {}".format(", ".join(missing_disclaimer)))
    else:
        report.ok("disclaimer", "present in backend and frontend")


def check_env_example(report: Report) -> None:
    path = PROJECT_ROOT / ".env.example"
    if not path.exists():
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    keys = {
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "CHROMA_API_KEY",
        "CHROMA_TENANT",
        "CHROMA_DATABASE",
    }
    bad: List[str] = []
    seen = set()
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key in keys:
            seen.add(key)
            if value.strip():
                bad.append(key)
    if bad:
        report.fail(".env.example", "credentials are not blank: {}".format(", ".join(sorted(bad))))
    elif seen != keys:
        report.warn(".env.example", "missing blank keys: {}".format(", ".join(sorted(keys - seen))))
    else:
        report.ok(".env.example", "all credential values are blank")


def check_frontend(report: Report) -> None:
    frontend = PROJECT_ROOT / "frontend" / "src"
    text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in frontend.rglob("*")
        if path.is_file()
    )
    leaked = [literal for literal in SECRET_LITERALS if literal in text]
    if leaked:
        report.fail("frontend secrets", "remove references to: {}".format(", ".join(leaked)))
    else:
        report.ok("frontend secrets", "no Groq or Chroma variables in browser code")

    app = (PROJECT_ROOT / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8")
    if "VITE_API_BASE_URL" in app and "/api/ask" in app:
        report.ok("frontend API", "configurable VITE_API_BASE_URL is used for /api/ask")
    else:
        report.fail("frontend API", "App.jsx does not use VITE_API_BASE_URL for /api/ask")

    base_url = retrieve.clean_ws(os.environ.get("VITE_API_BASE_URL"))
    if base_url:
        parsed = urlparse(base_url)
        local_dev = parsed.hostname in ("localhost", "127.0.0.1")
        if parsed.scheme == "https" or local_dev:
            report.ok("VITE_API_BASE_URL", "safe production HTTPS or localhost dev URL")
        else:
            report.fail("VITE_API_BASE_URL", "must use HTTPS (or localhost for development)")
    else:
        report.ok("VITE_API_BASE_URL", "unset; local fallback is http://localhost:8000")


def check_chroma(report: Report) -> None:
    config = retrieve.load_config()
    report.ok("config", "five approved sources and validated retrieval settings load")

    mode = retrieve.get_chroma_mode()
    if mode != "local":
        report.fail("chroma mode", "CHROMA_MODE=cloud is billable; zero-cost target requires local")
        return
    report.ok("chroma mode", "local snapshot restore (Chroma Cloud is not used)")
    report.ok("collection", config["retrieval"]["collection_name"])

    summary = retrieve.chroma_connection_summary(config)
    if summary["persist_directory_exists"]:
        report.ok("local store", "persist directory exists; records were not opened or changed")
    else:
        report.fail("local store", "persist directory is missing")


def check_snapshot(report: Report) -> None:
    config = retrieve.load_config()
    try:
        manifest, records = chroma_snapshot.load_snapshot(config)
    except Exception:
        report.fail("snapshot", "the committed 27-record snapshot did not validate")
        return
    report.ok(
        "snapshot",
        "{} records, all five source IDs, checksum {}".format(
            len(records), manifest["records_sha256"]
        ),
    )


def check_embedding_backend(report: Report) -> None:
    backend = retrieve.embedding_backend()
    report.ok("embedding backend", backend)
    if backend != "onnx":
        report.ok("local model", "original sentence-transformers path remains the default")
        return
    raw_dir = retrieve.clean_ws(os.environ.get("ONNX_MODEL_DIR")) or "models/all-minilm-l6-v2-onnx"
    model_dir = retrieve.resolve_project_path(raw_dir, "ONNX_MODEL_DIR")
    config_path = model_dir / "config.json"
    try:
        artifact: Dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        report.fail("onnx artifact", "config.json is missing or invalid")
        return
    if artifact.get("source_model") != retrieve.APPROVED_MODEL_NAME:
        report.fail("onnx artifact", "wrong source model")
    elif artifact.get("embedding_dimension") != 384:
        report.fail("onnx artifact", "wrong embedding dimension")
    elif artifact.get("pooling") != "attention_mask_mean" or artifact.get("normalization") != "l2":
        report.fail("onnx artifact", "pooling/normalization contract mismatch")
    else:
        report.ok("onnx artifact", "approved MiniLM, mean pooling, L2, 384 dimensions")


def check_api_limits(report: Report) -> None:
    try:
        import api.main as api_main
    except Exception as exc:
        report.fail("api import", type(exc).__name__)
        return
    origins = api_main.load_allowed_origins()
    if not origins:
        report.fail("cors", "no valid origins configured")
    elif any("* " in item or "*" in item for item in origins):
        report.fail("cors", "wildcard origins are not allowed")
    else:
        report.ok("cors", "{} explicit origin(s) configured".format(len(origins)))
    report.ok(
        "request limits",
        "max {} bytes, {} requests/minute per process".format(
            api_main.MAX_REQUEST_BYTES, api_main.RATE_LIMIT_REQUESTS_PER_MINUTE
        ),
    )


def main() -> int:
    retrieve.load_local_env_file()
    report = Report()
    try:
        check_required_files(report)
        check_env_example(report)
        check_frontend(report)
        check_chroma(report)
        check_snapshot(report)
        check_embedding_backend(report)
        check_api_limits(report)
    except Exception as exc:
        report.fail("configuration", "unexpected failure ({})".format(type(exc).__name__))
    return 0 if report.summary() else 1


if __name__ == "__main__":
    raise SystemExit(main())
