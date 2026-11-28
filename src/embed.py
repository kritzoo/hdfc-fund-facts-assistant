#!/usr/bin/env python3
"""Phase 5 embedder for the HDFC Mutual Fund Facts Assistant.

This script turns the 26 already-validated Phase 4 chunks into normalized
numeric vectors. It is deliberately narrow:

* It reads only ``data/chunks/chunks.jsonl``. It does NOT scrape, clean, or
  rewrite any source text.
* It embeds the existing ``retrieval_text`` field, which is exactly
  ``scheme_name | section_heading | source text`` from Phase 4.
* It uses the model named in ``config.yaml``. The approved value is checked
  against a hard-coded allowlist so a config typo cannot silently change the
  model.
* It uses the model's own tokenizer to check whether any input would be
  truncated by the model. If so, it stops BEFORE writing vectors and prints the
  affected chunk IDs.
* It does NOT use Groq, an LLM API, ChromaDB, retrieval, or the UI.

Beginner notes
--------------
* An "embedding" is a list of numbers that represents the meaning of text.
  Similar meanings usually produce similar numbers.
* ``all-MiniLM-L6-v2`` produces 384 numbers per chunk.
* ``normalize_embeddings=True`` scales each vector to length 1. That makes
  later cosine-similarity comparisons fair and reliable.
* The metadata file is the ID map. Row 0 in ``vectors.npy`` belongs to the
  first metadata record, row 1 to the second, and so on.

RUN
---
    cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
    source .venv/bin/activate
    python src/embed.py

Exit code 0 means all artifacts were written successfully.
"""

import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# Independent allowlists. These match config.yaml on purpose: a bad config edit
# must fail loudly instead of quietly embedding the wrong data or model.
APPROVED_SOURCES: Tuple[Dict[str, str], ...] = (
    {
        "id": "S1",
        "scheme_name": "HDFC Mutual Fund AMC Overview",
        "file_id": "s1_hdfc_amc_overview",
        "url": "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
    },
    {
        "id": "S2",
        "scheme_name": "HDFC Large Cap Fund Direct Growth",
        "file_id": "s2_hdfc_large_cap_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
    },
    {
        "id": "S3",
        "scheme_name": "HDFC Flexi Cap Direct Plan Growth",
        "file_id": "s3_hdfc_flexi_cap_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
    },
    {
        "id": "S4",
        "scheme_name": "HDFC ELSS Tax Saver Fund Direct Plan Growth",
        "file_id": "s4_hdfc_elss_tax_saver_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
    },
    {
        "id": "S5",
        "scheme_name": "HDFC Mid Cap Fund Direct Growth",
        "file_id": "s5_hdfc_mid_cap_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
    },
)

APPROVED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_DIMENSION = 384
SUPPORTED_DEVICES = ("cpu", "auto", "cuda", "mps")

REQUIRED_EMBED_KEYS = (
    "chunks_path",
    "chunk_manifest_path",
    "output_dir",
    "vectors_path",
    "metadata_path",
    "manifest_path",
    "preview_path",
    "model_name",
    "batch_size",
    "device",
    "normalize",
    "expected_dimension",
    "embedding_field",
    "check_max_sequence_length",
    "write_preview",
    "preview_values",
    "demo_question",
    "demo_top_k",
    "embedder_version",
)

METADATA_KEYS = (
    "array_row_index",
    "chunk_id",
    "source_id",
    "scheme_name",
    "section_heading",
    "source_url",
    "source_timestamp",
)


class EmbeddingError(Exception):
    """A safe, user-facing Phase 5 failure."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clean_ws(value: Any) -> str:
    return "" if value is None else str(value).strip()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_text(path: Path, label: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EmbeddingError("Could not read {}: {}".format(label, exc))


def read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(read_text(path, label))
    except json.JSONDecodeError as exc:
        raise EmbeddingError("{} is not valid JSON: {}".format(label, exc))


def resolve_project_path(value: Any, label: str) -> Path:
    raw = clean_ws(value)
    if not raw:
        raise EmbeddingError("{} is empty in config.yaml.".format(label))
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if resolved != PROJECT_ROOT and PROJECT_ROOT not in resolved.parents:
        raise EmbeddingError("{} must stay inside the project folder.".format(label))
    return resolved


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


def validate_sources(raw: Dict[str, Any]) -> None:
    items = raw.get("sources")
    if not isinstance(items, list) or len(items) != 5:
        raise EmbeddingError("config.yaml must contain exactly five approved sources.")

    approved_by_id = {item["id"]: item for item in APPROVED_SOURCES}
    seen: List[str] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise EmbeddingError("Source #{} is not a mapping.".format(index))
        source_id = clean_ws(item.get("id"))
        approved = approved_by_id.get(source_id)
        if not approved:
            raise EmbeddingError("Source #{} has an unapproved id {!r}.".format(index, source_id))
        for key in ("scheme_name", "file_id", "url"):
            if clean_ws(item.get(key)) != approved[key]:
                raise EmbeddingError("{} '{}' does not match the approved allowlist.".format(source_id, key))
        seen.append(source_id)

    if seen != [item["id"] for item in APPROVED_SOURCES]:
        raise EmbeddingError("Source order must be S1, S2, S3, S4, S5.")


def load_config() -> Tuple[Dict[str, Any], Dict[str, Path], str]:
    raw_text = read_text(CONFIG_PATH, "config.yaml")
    try:
        raw = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise EmbeddingError("config.yaml could not be parsed: {}".format(exc))
    if not isinstance(raw, dict):
        raise EmbeddingError("config.yaml is not a mapping.")

    allowed_top_level = {"sources", "scraping", "chunking", "embedding", "vector_db", "retrieval"}
    unknown = set(raw.keys()) - allowed_top_level
    if unknown:
        raise EmbeddingError("Unknown top-level config keys: {}.".format(", ".join(sorted(unknown))))

    validate_sources(raw)
    chunking = raw.get("chunking")
    if not isinstance(chunking, dict):
        raise EmbeddingError("config.yaml has no 'chunking' mapping.")

    settings = raw.get("embedding")
    if not isinstance(settings, dict):
        raise EmbeddingError("config.yaml has no 'embedding' mapping.")

    missing = [key for key in REQUIRED_EMBED_KEYS if key not in settings]
    if missing:
        raise EmbeddingError("embedding config is missing: {}.".format(", ".join(missing)))

    normalised = dict(settings)
    for key in ("batch_size", "expected_dimension", "preview_values", "demo_top_k"):
        try:
            normalised[key] = int(settings[key])
        except (TypeError, ValueError):
            raise EmbeddingError("embedding.{} must be an integer.".format(key))
    for key in ("normalize", "check_max_sequence_length", "write_preview"):
        if not isinstance(settings[key], bool):
            raise EmbeddingError("embedding.{} must be true or false.".format(key))

    if normalised["batch_size"] <= 0:
        raise EmbeddingError("embedding.batch_size must be greater than 0.")
    if normalised["preview_values"] <= 0:
        raise EmbeddingError("embedding.preview_values must be greater than 0.")
    if normalised["demo_top_k"] <= 0:
        raise EmbeddingError("embedding.demo_top_k must be greater than 0.")
    if normalised["expected_dimension"] != EXPECTED_DIMENSION:
        raise EmbeddingError(
            "embedding.expected_dimension must be {} for this model.".format(EXPECTED_DIMENSION)
        )
    if not normalised["normalize"]:
        raise EmbeddingError("embedding.normalize must be true; Phase 5 requires normalized vectors.")
    if not normalised["check_max_sequence_length"]:
        raise EmbeddingError(
            "embedding.check_max_sequence_length must be true; silent truncation is not allowed."
        )

    model_name = clean_ws(settings["model_name"])
    if model_name != APPROVED_MODEL_NAME:
        raise EmbeddingError(
            "embedding.model_name must be {!r}; got {!r}.".format(APPROVED_MODEL_NAME, model_name)
        )
    normalised["model_name"] = model_name

    device = clean_ws(settings["device"]).lower()
    if device not in SUPPORTED_DEVICES:
        raise EmbeddingError("embedding.device must be one of: {}.".format(", ".join(SUPPORTED_DEVICES)))
    normalised["device"] = device

    field = clean_ws(settings["embedding_field"])
    if field != "retrieval_text":
        raise EmbeddingError("embedding.embedding_field must be 'retrieval_text'.")
    normalised["embedding_field"] = field

    normalised["demo_question"] = clean_ws(settings["demo_question"])
    if not normalised["demo_question"]:
        raise EmbeddingError("embedding.demo_question must not be empty.")
    normalised["embedder_version"] = clean_ws(settings["embedder_version"])
    if not normalised["embedder_version"]:
        raise EmbeddingError("embedding.embedder_version must not be empty.")

    paths = {
        "chunks_path": resolve_project_path(settings["chunks_path"], "embedding.chunks_path"),
        "chunk_manifest_path": resolve_project_path(
            settings["chunk_manifest_path"], "embedding.chunk_manifest_path"
        ),
        "output_dir": resolve_project_path(settings["output_dir"], "embedding.output_dir"),
        "vectors_path": resolve_project_path(settings["vectors_path"], "embedding.vectors_path"),
        "metadata_path": resolve_project_path(settings["metadata_path"], "embedding.metadata_path"),
        "manifest_path": resolve_project_path(settings["manifest_path"], "embedding.manifest_path"),
        "preview_path": resolve_project_path(settings["preview_path"], "embedding.preview_path"),
    }

    # Never allow a typo to point Phase 5 at a different chunk file.
    expected_chunks = resolve_project_path(chunking.get("chunks_path"), "chunking.chunks_path")
    expected_manifest = resolve_project_path(
        chunking.get("chunk_manifest_path"), "chunking.chunk_manifest_path"
    )
    if paths["chunks_path"] != expected_chunks:
        raise EmbeddingError("embedding.chunks_path must equal chunking.chunks_path.")
    if paths["chunk_manifest_path"] != expected_manifest:
        raise EmbeddingError("embedding.chunk_manifest_path must equal chunking.chunk_manifest_path.")

    return normalised, paths, sha256_text(raw_text)


def load_chunks(path: Path) -> Tuple[List[Dict[str, Any]], str]:
    text = read_text(path, "data/chunks/chunks.jsonl")
    approved_by_id = {item["id"]: item for item in APPROVED_SOURCES}
    chunks: List[Dict[str, Any]] = []
    seen_ids: set = set()

    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EmbeddingError("chunks.jsonl line {} is not valid JSON: {}".format(line_number, exc))
        if not isinstance(row, dict):
            raise EmbeddingError("chunks.jsonl line {} is not an object.".format(line_number))

        chunk_id = clean_ws(row.get("chunk_id"))
        source_id = clean_ws(row.get("source_id"))
        if not chunk_id:
            raise EmbeddingError("chunks.jsonl line {} has no chunk_id.".format(line_number))
        if chunk_id in seen_ids:
            raise EmbeddingError("Duplicate chunk_id {} in chunks.jsonl.".format(chunk_id))
        seen_ids.add(chunk_id)

        approved = approved_by_id.get(source_id)
        if not approved:
            raise EmbeddingError("Chunk {} has unapproved source_id {!r}.".format(chunk_id, source_id))
        if clean_ws(row.get("source_url")) != approved["url"]:
            raise EmbeddingError("Chunk {} has an unapproved source_url.".format(chunk_id))
        if clean_ws(row.get("scheme_name")) != approved["scheme_name"]:
            raise EmbeddingError("Chunk {} has a mismatched scheme_name.".format(chunk_id))
        for key in ("section_heading", "retrieved_at_utc", "scraped_at_utc", "retrieval_text"):
            if not clean_ws(row.get(key)):
                raise EmbeddingError("Chunk {} has no {}.".format(chunk_id, key))
        if row.get("chunk_index") != len(chunks) + 1:
            raise EmbeddingError("Chunk {} has an unexpected chunk_index.".format(chunk_id))

        chunks.append(row)

    if not chunks:
        raise EmbeddingError("chunks.jsonl has no chunks. Run python src/chunk.py first.")
    return chunks, sha256_text(text)


def validate_chunk_manifest(path: Path, chunks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    manifest = read_json(path, "data/chunks/chunk_manifest.json")
    if not isinstance(manifest, dict):
        raise EmbeddingError("chunk_manifest.json is not an object.")
    if manifest.get("chunks_created") != len(chunks):
        raise EmbeddingError("chunk_manifest.json chunks_created does not match chunks.jsonl.")
    expected_ids = [item["id"] for item in APPROVED_SOURCES]
    if manifest.get("source_ids") != expected_ids:
        raise EmbeddingError("chunk_manifest.json source_ids must be S1..S5.")
    counts: Dict[str, int] = {}
    for chunk in chunks:
        source_id = clean_ws(chunk.get("source_id"))
        counts[source_id] = counts.get(source_id, 0) + 1
    if manifest.get("chunks_by_source") != counts:
        raise EmbeddingError("chunk_manifest.json chunks_by_source does not match chunks.jsonl.")
    return manifest


def load_model(settings: Dict[str, Any]) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "sentence-transformers is not installed. Run: python -m pip install -r requirements.txt"
        ) from exc

    # 'auto' maps to None so SentenceTransformer can choose an available device.
    device: Optional[str] = None if settings["device"] == "auto" else settings["device"]
    try:
        model = SentenceTransformer(settings["model_name"], device=device)
    except Exception as exc:
        raise EmbeddingError(
            "Could not load approved model {!r}: {}".format(settings["model_name"], exc)
        ) from exc
    return model


def check_tokenizer_lengths(
    chunks: Sequence[Dict[str, Any]], model: Any, output_dir: Path
) -> Tuple[int, Dict[str, str]]:
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        raise EmbeddingError("The loaded model has no tokenizer; refusing to guess sequence length.")
    try:
        max_length = int(model.max_seq_length)
    except (AttributeError, TypeError, ValueError) as exc:
        raise EmbeddingError("Could not read the model's maximum sequence length.") from exc
    if max_length <= 0:
        raise EmbeddingError("The model reported an invalid maximum sequence length.")

    texts = [clean_ws(chunk.get("retrieval_text")) for chunk in chunks]
    try:
        encoded = tokenizer(
            texts,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_tensors=None,
        )
    except TypeError:
        encoded = tokenizer(
            texts,
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )

    if hasattr(encoded, "get"):
        input_ids = encoded.get("input_ids")
    else:
        input_ids = encoded
    if not isinstance(input_ids, (list, tuple)) or len(input_ids) != len(chunks):
        raise EmbeddingError("Tokenizer output did not match the number of chunks.")

    oversized: List[Dict[str, Any]] = []
    measured: List[int] = []
    for chunk, token_ids in zip(chunks, input_ids):
        count = len(token_ids) if isinstance(token_ids, (list, tuple)) else -1
        if count < 0:
            raise EmbeddingError("Tokenizer returned an unexpected id type for chunk {}.".format(chunk["chunk_id"]))
        measured.append(count)
        if count > max_length:
            oversized.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "source_id": chunk["source_id"],
                    "section_heading": chunk["section_heading"],
                    "tokenizer_tokens": count,
                    "max_supported_tokens": max_length,
                }
            )

    tokenizer_info = {
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_name_or_path": clean_ws(getattr(tokenizer, "name_or_path", "")),
        "max_sequence_length": str(max_length),
        "shortest_input_tokens": str(min(measured)),
        "longest_input_tokens": str(max(measured)),
    }

    if oversized:
        report = {
            "status": "FAIL",
            "reason": "retrieval_text would be truncated by the model tokenizer.",
            "model_name": clean_ws(getattr(model, "name_or_path", "")),
            "max_supported_tokens": max_length,
            "affected_chunk_count": len(oversized),
            "affected_chunks": oversized,
            "action": "Adjust Phase 4 chunking, then rerun Phase 4 verification and Phase 5.",
            "generated_at_utc": utc_now(),
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "oversized_chunks.json"
        atomic_write_text(report_path, json.dumps(report, indent=2, sort_keys=True) + "\n")
        ids = ", ".join(item["chunk_id"] for item in oversized)
        raise EmbeddingError(
            "{} retrieval_text inputs exceed the model's {} token limit: {}. "
            "No vectors were written. Details: {}".format(
                len(oversized), max_length, ids, relative_path(report_path)
            )
        )

    return max_length, tokenizer_info


def encode_chunks(
    chunks: Sequence[Dict[str, Any]], model: Any, settings: Dict[str, Any]
) -> np.ndarray:
    actual_dimension = model.get_sentence_embedding_dimension()
    if actual_dimension != EXPECTED_DIMENSION:
        raise EmbeddingError(
            "Model reports {} dimensions, expected {}.".format(actual_dimension, EXPECTED_DIMENSION)
        )

    texts = [clean_ws(chunk.get("retrieval_text")) for chunk in chunks]
    encoded = model.encode(
        texts,
        batch_size=settings["batch_size"],
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=settings["normalize"],
    )
    vectors = np.asarray(encoded, dtype=np.float32)

    expected_shape = (len(chunks), EXPECTED_DIMENSION)
    if vectors.shape != expected_shape:
        raise EmbeddingError("Unexpected vector shape {}; expected {}.".format(vectors.shape, expected_shape))
    if not np.isfinite(vectors).all():
        raise EmbeddingError("Vectors contain NaN or infinite values; nothing was written.")

    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise EmbeddingError("Normalized vectors do not have length ~1; nothing was written.")
    return vectors


def build_metadata(chunks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for row_index, chunk in enumerate(chunks):
        records.append(
            {
                "array_row_index": row_index,
                "chunk_id": chunk["chunk_id"],
                "source_id": chunk["source_id"],
                "scheme_name": chunk["scheme_name"],
                "section_heading": chunk["section_heading"],
                "section": chunk.get("section"),
                "section_number": chunk.get("section_number"),
                "source_url": chunk["source_url"],
                # The actual retrieval timestamp is the source timestamp used
                # downstream. scraped_at_utc is repeated for easy inspection.
                "source_timestamp": chunk["retrieved_at_utc"],
                "retrieved_at_utc": chunk["retrieved_at_utc"],
                "scraped_at_utc": chunk.get("scraped_at_utc"),
                "original_document_id": chunk.get("original_document_id"),
                "retrieval_text_sha256": "sha256:" + sha256_text(clean_ws(chunk["retrieval_text"])),
            }
        )
    return records


def metadata_text(records: Sequence[Dict[str, Any]]) -> str:
    return "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def atomic_write_vectors(path: Path, vectors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(descriptor)
    try:
        with open(temporary, "wb") as handle:
            np.save(handle, vectors)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def preview_text(chunk: Dict[str, Any], vectors: np.ndarray, settings: Dict[str, Any]) -> str:
    count = min(settings["preview_values"], EXPECTED_DIMENSION)
    lines = [
        "Phase 5 embedding preview (educational only)",
        "=" * 46,
        "This is a numeric representation, not a human-readable fact.",
        "It is shown only so you can confirm the vector file is real.",
        "",
        "chunk_id: {}".format(chunk["chunk_id"]),
        "source_id: {}".format(chunk["source_id"]),
        "scheme_name: {}".format(chunk["scheme_name"]),
        "section_heading: {}".format(chunk["section_heading"]),
        "dimension: {}".format(EXPECTED_DIMENSION),
        "vector_length (L2 norm): {:.8f}".format(float(np.linalg.norm(vectors[0]))),
        "",
        "First {} float32 values:".format(count),
    ]
    for index, value in enumerate(vectors[0][:count]):
        lines.append("  [{:03d}] {:+.8f}".format(index, float(value)))
    return "\n".join(lines) + "\n"


def main() -> int:
    print("Phase 5 — generating embeddings")
    print("=" * 42)

    try:
        settings, paths, config_hash = load_config()
        chunks, chunks_hash = load_chunks(paths["chunks_path"])
        validate_chunk_manifest(paths["chunk_manifest_path"], chunks)

        print("Chunks loaded: {}".format(len(chunks)))
        print("Model from config.yaml: {}".format(settings["model_name"]))
        print("Device: {}".format(settings["device"]))
        print("Batch size: {}".format(settings["batch_size"]))
        print("Embedding field: {}".format(settings["embedding_field"]))

        model = load_model(settings)

        max_length, tokenizer_info = check_tokenizer_lengths(chunks, model, paths["output_dir"])
        print("Tokenizer check: all inputs <= {} tokens.".format(max_length))

        vectors = encode_chunks(chunks, model, settings)
        print("Vectors created: {} x {}".format(vectors.shape[0], vectors.shape[1]))
        print("L2 norm range: {:.8f} to {:.8f}".format(
            float(np.linalg.norm(vectors, axis=1).min()),
            float(np.linalg.norm(vectors, axis=1).max()),
        ))

        records = build_metadata(chunks)
        metadata = metadata_text(records)
        atomic_write_vectors(paths["vectors_path"], vectors)
        atomic_write_text(paths["metadata_path"], metadata)

        if settings["write_preview"]:
            atomic_write_text(paths["preview_path"], preview_text(chunks[0], vectors, settings))

        counts_by_source: Dict[str, int] = {}
        for chunk in chunks:
            source_id = clean_ws(chunk["source_id"])
            counts_by_source[source_id] = counts_by_source.get(source_id, 0) + 1

        manifest = {
            "embedding_manifest_version": 1,
            "embedder_version": settings["embedder_version"],
            "model_name": settings["model_name"],
            "approved_model_name": APPROVED_MODEL_NAME,
            "model_embedding_dimension": EXPECTED_DIMENSION,
            "vector_count": int(vectors.shape[0]),
            "dimension": int(vectors.shape[1]),
            "dtype": str(vectors.dtype),
            "normalization": True,
            "normalize_embeddings": True,
            "created_at_utc": utc_now(),
            "config_file": "config.yaml",
            "config_sha256": "sha256:" + config_hash,
            "chunk_file": relative_path(paths["chunks_path"]),
            "chunks_sha256": "sha256:" + chunks_hash,
            "chunk_manifest_file": relative_path(paths["chunk_manifest_path"]),
            "chunk_manifest_sha256": "sha256:" + sha256_file(paths["chunk_manifest_path"]),
            "vectors_file": relative_path(paths["vectors_path"]),
            "vectors_sha256": "sha256:" + sha256_file(paths["vectors_path"]),
            "metadata_file": relative_path(paths["metadata_path"]),
            "metadata_sha256": "sha256:" + sha256_text(metadata),
            "preview_file": relative_path(paths["preview_path"]) if settings["write_preview"] else None,
            "batch_size": settings["batch_size"],
            "device_requested": settings["device"],
            "embedding_field": settings["embedding_field"],
            "check_max_sequence_length": settings["check_max_sequence_length"],
            "tokenizer_max_sequence_length": max_length,
            "tokenizer_class": tokenizer_info["tokenizer_class"],
            "tokenizer_name_or_path": tokenizer_info["tokenizer_name_or_path"],
            "tokenizer_shortest_input_tokens": int(tokenizer_info["shortest_input_tokens"]),
            "tokenizer_longest_input_tokens": int(tokenizer_info["longest_input_tokens"]),
            "oversized_inputs": 0,
            "source_ids": [item["id"] for item in APPROVED_SOURCES],
            "chunks_by_source": counts_by_source,
        }
        atomic_write_text(
            paths["manifest_path"], json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )

        print("Wrote {}".format(relative_path(paths["vectors_path"])))
        print("Wrote {}".format(relative_path(paths["metadata_path"])))
        print("Wrote {}".format(relative_path(paths["manifest_path"])))
        if settings["write_preview"]:
            print("Wrote {}".format(relative_path(paths["preview_path"])))
        print("RESULT: PASS — embeddings are aligned to the validated chunks.")
        return 0

    except EmbeddingError as exc:
        print("ERROR: {}".format(exc))
        print("RESULT: FAIL — no Phase 5 embedding artifacts were written by this run.")
        return 2
    except KeyboardInterrupt:
        print("\nERROR: interrupted by user.")
        return 130
    except Exception as exc:  # Defensive: never pretend an unexpected error passed.
        print("ERROR: unexpected failure: {}".format(exc))
        print("RESULT: FAIL — fix the issue before Phase 6.")
        return 2


if __name__ == "__main__":
    sys.exit(main())
