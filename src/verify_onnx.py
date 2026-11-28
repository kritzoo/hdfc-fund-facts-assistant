#!/usr/bin/env python3
"""Compare the opt-in ONNX backend against the original MiniLM path.

This verifier is deliberately offline and safe:

* It never calls Groq and never opens the original ``data/chroma`` database.
* It uses ``data/test_chroma_restore`` by default, created from the committed
  snapshot if needed.
* It prints case labels only. Questions are never printed or saved.

A pass means the lightweight backend keeps the same retrieval decisions and
top-k chunk order for the existing approved test questions. Small float
differences from int8 quantization are reported but do not by themselves fail
the check.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for _path in (str(SRC_DIR), str(PROJECT_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402

import chroma_snapshot  # noqa: E402
import retrieve  # noqa: E402
from verify_retrieval import CASES  # noqa: E402

SAFE_PERSIST_DIR = "data/test_chroma_restore"
MAX_ABS_DELTA = 0.05
MIN_COSINE = 0.95


class Report:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def ok(self, label: str, detail: str) -> None:
        self.passed += 1
        print("[PASS]    {}: {}".format(label, detail))

    def fail(self, label: str, detail: str) -> None:
        self.failed += 1
        print("[FAIL]    {}: {}".format(label, detail))

    def summary(self) -> bool:
        print("-" * 64)
        print("PASS:     {}".format(self.passed))
        print("FAIL:     {}".format(self.failed))
        ok = self.failed == 0
        print("RESULT:   {}".format("READY" if ok else "BLOCKED"))
        return ok


def prepare_safe_config() -> Dict[str, Any]:
    os.environ.setdefault("CHROMA_PERSIST_DIR", SAFE_PERSIST_DIR)
    config = retrieve.load_config()
    safe_path = retrieve.resolve_project_path(SAFE_PERSIST_DIR, "safe test directory")
    original_path = retrieve.resolve_project_path("data/chroma", "original directory")
    if config["paths"]["persist_directory"] == original_path:
        raise RuntimeError("Refusing to compare against the original data/chroma directory.")
    if config["paths"]["persist_directory"] != safe_path:
        raise RuntimeError("Set CHROMA_PERSIST_DIR=data/test_chroma_restore for this verifier.")
    chroma_snapshot.bootstrap_local_chroma(config)
    return config


def load_models(config: Dict[str, Any]) -> Any:
    from sentence_transformers import SentenceTransformer

    original = SentenceTransformer(config["retrieval"]["model_name"], device="cpu")
    os.environ["EMBEDDING_BACKEND"] = "onnx"
    onnx = retrieve.load_model(config)
    return original, onnx


def compare_embeddings(original: Any, onnx: Any, cases: List[Any], report: Report) -> None:
    texts = [case.question for case in cases if case.expected_status == "results"]
    if not texts:
        report.fail("embedding comparison", "no approved questions were available")
        return
    left = np.asarray(original.encode(
        texts, batch_size=8, show_progress_bar=False,
        convert_to_numpy=True, normalize_embeddings=True,
    ), dtype=np.float32)
    right = np.asarray(onnx.encode(
        texts, batch_size=8, show_progress_bar=False,
        convert_to_numpy=True, normalize_embeddings=True,
    ), dtype=np.float32)
    if left.shape != right.shape or right.shape != (len(texts), 384):
        report.fail("embedding comparison", "unexpected shape {}".format(right.shape))
        return
    norms = np.linalg.norm(right, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        report.fail("embedding comparison", "ONNX vectors are not normalized")
        return
    delta = float(np.max(np.abs(left - right)))
    cosine = float(np.min(np.sum(left * right, axis=1)))
    detail = "{} questions, max delta {:.4g}, min cosine {:.6f}".format(
        len(texts), delta, cosine
    )
    if delta <= MAX_ABS_DELTA and cosine >= MIN_COSINE:
        report.ok("embedding comparison", detail)
    else:
        report.fail("embedding comparison", detail)


def compare_retrieval(config: Dict[str, Any], original: Any, onnx: Any, report: Report) -> None:
    for case in CASES:
        left = retrieve.run_retrieval(case.question, config, model=original)
        right = retrieve.run_retrieval(case.question, config, model=onnx)
        left_ids = [item.chunk_id for item in left.items]
        right_ids = [item.chunk_id for item in right.items]
        same = (
            left.status == right.status
            and left.plan.status == right.plan.status
            and left.plan.source_id == right.plan.source_id
            and left_ids == right_ids
        )
        if same:
            report.ok("retrieval: " + case.label, "status and top-k chunk order match")
        else:
            report.fail("retrieval: " + case.label, "decision or ranked chunks changed")


def main() -> int:
    report = Report()
    try:
        config = prepare_safe_config()
        original, onnx = load_models(config)
        report.ok("backend", "EMBEDDING_BACKEND=onnx loaded the committed artifact")
        compare_embeddings(original, onnx, list(CASES), report)
        compare_retrieval(config, original, onnx, report)
    except Exception as exc:
        report.fail("verification", "{}: {}".format(type(exc).__name__, str(exc)[:120]))
    return 0 if report.summary() else 1


if __name__ == "__main__":
    raise SystemExit(main())
