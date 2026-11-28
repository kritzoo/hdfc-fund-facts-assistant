#!/usr/bin/env python3
"""ONNX Runtime implementation of the approved MiniLM sentence embedding.

This is the light production path for a free backend. It uses the *same*
tokenizer, ``max_seq_length=256``, attention-mask mean pooling and L2
normalization as sentence-transformers/all-MiniLM-L6-v2. The ONNX file contains
only the transformer encoder; those final steps are reproduced here in NumPy.

The original ``sentence-transformers`` path in ``src/retrieve.py`` remains the
default. This class is opt-in through ``EMBEDDING_BACKEND=onnx``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np


class OnnxEmbeddingError(Exception):
    """A clear failure for a missing or incompatible ONNX deploy artifact."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


class OnnxMiniLMEmbedder:
    """Drop-in ``encode`` interface matching the needed sentence-transformers API."""

    def __init__(self, model_dir: Path, expected_model_name: str) -> None:
        self.model_dir = Path(model_dir)
        config_path = self.model_dir / "config.json"
        if not config_path.exists():
            raise OnnxEmbeddingError("models/all-minilm-l6-v2-onnx/config.json is missing.")
        try:
            config: Dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise OnnxEmbeddingError("ONNX config.json is not valid JSON.") from exc

        if config.get("source_model") != expected_model_name:
            raise OnnxEmbeddingError("ONNX artifact is not the approved MiniLM model.")
        try:
            self.dimension = int(config["embedding_dimension"])
            self.max_sequence_length = int(config["max_sequence_length"])
        except (KeyError, TypeError, ValueError) as exc:
            raise OnnxEmbeddingError("ONNX config.json has invalid model settings.") from exc
        if self.dimension != 384 or self.max_sequence_length <= 0:
            raise OnnxEmbeddingError("ONNX model settings do not match the approved model.")
        if config.get("pooling") != "attention_mask_mean" or config.get("normalization") != "l2":
            raise OnnxEmbeddingError("ONNX artifact uses unsupported pooling/normalization.")

        model_path = self.model_dir / str(config.get("runtime_file", "model_quantized.onnx"))
        tokenizer_path = self.model_dir / str(config.get("tokenizer_file", "tokenizer.json"))
        for path, label in ((model_path, "ONNX model"), (tokenizer_path, "tokenizer")):
            if not path.is_file():
                raise OnnxEmbeddingError("{} file is missing.".format(label))
        for key, path in (("runtime_sha256", model_path), ("tokenizer_sha256", tokenizer_path)):
            expected = config.get(key)
            if expected and _sha256_file(path) != expected:
                raise OnnxEmbeddingError("{} checksum failed.".format(path.name))

        try:
            from onnxruntime import (
                ExecutionMode,
                GraphOptimizationLevel,
                InferenceSession,
                SessionOptions,
            )
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise OnnxEmbeddingError(
                "onnxruntime and tokenizers are required for EMBEDDING_BACKEND=onnx."
            ) from exc

        try:
            self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        except Exception as exc:
            raise OnnxEmbeddingError("Tokenizer file could not be loaded.") from exc
        self.tokenizer.enable_truncation(max_length=self.max_sequence_length)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        options = SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            self.session = InferenceSession(
                str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:
            raise OnnxEmbeddingError("ONNX model could not be loaded.") from exc

        self.input_names = [item.name for item in self.session.get_inputs()]
        required = {"input_ids", "attention_mask", "token_type_ids"}
        if not required.issubset(set(self.input_names)):
            raise OnnxEmbeddingError("ONNX model has unexpected input names.")
        outputs = [item.name for item in self.session.get_outputs()]
        if "last_hidden_state" not in outputs:
            raise OnnxEmbeddingError("ONNX model has no last_hidden_state output.")
        self.output_name = "last_hidden_state"

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def _encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        try:
            encodings = self.tokenizer.encode_batch(list(texts))
        except Exception as exc:
            raise OnnxEmbeddingError("Tokenization failed.") from exc
        input_ids = np.asarray([item.ids for item in encodings], dtype=np.int64)
        attention_mask = np.asarray([item.attention_mask for item in encodings], dtype=np.int64)
        token_type_ids = np.asarray([item.type_ids for item in encodings], dtype=np.int64)

        feeds = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }
        try:
            token_embeddings = self.session.run([self.output_name], feeds)[0]
        except Exception as exc:
            raise OnnxEmbeddingError("ONNX inference failed.") from exc
        token_embeddings = np.asarray(token_embeddings, dtype=np.float32)
        if token_embeddings.ndim != 3 or token_embeddings.shape[-1] != self.dimension:
            raise OnnxEmbeddingError("ONNX output shape is not (batch, tokens, 384).")

        # Mirrors sentence_transformers.models.Pooling with mean pooling mode.
        mask = np.asarray(attention_mask, dtype=np.float32)[:, :, None]
        summed = np.sum(token_embeddings * mask, axis=1)
        counts = np.clip(np.sum(mask, axis=1), 1e-9, None)
        pooled = summed / counts

        # Mirrors sentence_transformers.models.Normalize (torch.nn.functional.normalize).
        norms = np.linalg.norm(pooled, ord=2, axis=1, keepdims=True)
        normalized = pooled / np.maximum(norms, 1e-12)
        return normalized.astype(np.float32)

    def encode(
        self,
        texts: Iterable[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
        **_: Any,
    ) -> np.ndarray:
        """Encode text with the sentence-transformers-compatible arguments used here."""
        if not convert_to_numpy:
            raise OnnxEmbeddingError("Only convert_to_numpy=True is supported.")
        if not normalize_embeddings:
            raise OnnxEmbeddingError("Only normalized embeddings are supported.")
        try:
            batch = int(batch_size)
        except (TypeError, ValueError):
            batch = 32
        if batch <= 0:
            batch = 32
        items = [str(text).strip() for text in texts]
        if not items:
            return np.empty((0, self.dimension), dtype=np.float32)

        chunks = [items[index:index + batch] for index in range(0, len(items), batch)]
        vectors = [self._encode_batch(chunk) for chunk in chunks]
        return np.concatenate(vectors, axis=0).astype(np.float32)
