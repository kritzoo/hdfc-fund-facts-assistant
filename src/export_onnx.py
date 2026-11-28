#!/usr/bin/env python3
"""One-time local export of the approved MiniLM model to ONNX Runtime.

This script is a build-time helper for the zero-cost Render Free backend. It
reads the already-cached ``sentence-transformers/all-MiniLM-L6-v2`` model and
writes a small ONNX deploy artifact. It does not scrape, re-embed, call Groq, or
read the local ChromaDB.

Pooling and normalization are *not* baked into the ONNX graph. The runtime
implementation applies the same attention-mask mean pooling and L2
normalization that sentence-transformers uses, so the exported graph stays a
faithful copy of the approved transformer only.

Run locally (not on Render):

    source .venv/bin/activate
    python src/export_onnx.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for _path in (str(SRC_DIR), str(PROJECT_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402
import retrieve  # noqa: E402


DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "all-minilm-l6-v2-onnx"
INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")
OUTPUT_NAME = "last_hidden_state"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def load_approved_model(model_name: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Export needs the full local requirements.txt (sentence-transformers/PyTorch)."
        ) from exc
    try:
        return SentenceTransformer(model_name, device="cpu")
    except Exception as exc:
        raise RuntimeError("Could not load the approved model from the local cache.") from exc


def export_transformer(model: Any, output_path: Path, opset: int) -> None:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for the one-time ONNX export.") from exc

    transformer = model[0]
    encoder = transformer.auto_model
    encoder.eval()
    encoder.config.use_cache = False

    batch, sequence = 1, 8
    dummy = (
        torch.zeros((batch, sequence), dtype=torch.long),
        torch.ones((batch, sequence), dtype=torch.long),
        torch.zeros((batch, sequence), dtype=torch.long),
    )
    dynamic_axes: Dict[str, Dict[int, str]] = {
        name: {0: "batch", 1: "sequence"} for name in INPUT_NAMES
    }
    dynamic_axes[OUTPUT_NAME] = {0: "batch", 1: "sequence"}

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            encoder,
            dummy,
            str(output_path),
            input_names=list(INPUT_NAMES),
            output_names=[OUTPUT_NAME],
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError("The ONNX export did not produce a model file.")


def quantize_model(source: Path, target: Path) -> None:
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        raise RuntimeError("onnxruntime and onnx are required for quantization.") from exc
    quantize_dynamic(str(source), str(target), weight_type=QuantType.QInt8)
    if not target.exists() or target.stat().st_size == 0:
        raise RuntimeError("The quantized ONNX model was not written.")


def save_tokenizer(model: Any, path: Path) -> None:
    tokenizer = getattr(model[0], "tokenizer", None)
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise RuntimeError("The approved model tokenizer is not available for export.")
    backend.save(str(path))
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError("The tokenizer file was not written.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    config = retrieve.load_config()
    model_name = config["retrieval"]["model_name"]
    if model_name != retrieve.APPROVED_MODEL_NAME:
        raise RuntimeError("config.yaml does not name the approved MiniLM model.")

    model_dir = retrieve.resolve_project_path(args.model_dir, "--model-dir")
    model_dir.mkdir(parents=True, exist_ok=True)
    raw_path = model_dir / "model.onnx"
    quantized_path = model_dir / "model_quantized.onnx"
    tokenizer_path = model_dir / "tokenizer.json"
    config_path = model_dir / "config.json"

    print("Loading approved model from the local cache ...")
    model = load_approved_model(model_name)
    max_sequence_length = int(model.max_seq_length)
    dimension = int(model.get_sentence_embedding_dimension())
    if dimension != retrieve.EXPECTED_DIMENSION:
        raise RuntimeError("Approved model reports {} dimensions, expected 384.".format(dimension))

    print("Exporting transformer to ONNX ...")
    export_transformer(model, raw_path, args.opset)
    print("Quantizing ONNX weights for a small public artifact ...")
    quantize_model(raw_path, quantized_path)
    save_tokenizer(model, tokenizer_path)

    manifest: Dict[str, Any] = {
        "source_model": model_name,
        "max_sequence_length": max_sequence_length,
        "embedding_dimension": dimension,
        "pooling": "attention_mask_mean",
        "normalization": "l2",
        "quantized": True,
        "opset": args.opset,
        "runtime_file": quantized_path.name,
        "tokenizer_file": tokenizer_path.name,
        "runtime_sha256": sha256_file(quantized_path),
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "note": "Transformer weights only; pooling/normalization are applied by src/onnx_embedder.py.",
    }
    config_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("Created {}".format(quantized_path.relative_to(PROJECT_ROOT)))
    print("  size: {:.1f} MB".format(quantized_path.stat().st_size / (1024 * 1024)))
    print("Created {}".format(tokenizer_path.relative_to(PROJECT_ROOT)))
    print("Created {}".format(config_path.relative_to(PROJECT_ROOT)))
    print("Next: python src/verify_onnx.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
