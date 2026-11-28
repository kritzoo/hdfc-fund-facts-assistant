#!/usr/bin/env python3
"""Phase 6 indexer: store the already-generated embeddings in local ChromaDB.

This script is intentionally narrow. It does NOT scrape, chunk, embed, contact
Groq, delete data, or reset ChromaDB. It only copies Phase 4/5 artifacts into a
persistent local Chroma collection:

* ``data/chunks/chunks.jsonl`` supplies the searchable ``retrieval_text``.
* ``data/embeddings/vectors.npy`` supplies the 384-number vectors.
* ``data/embeddings/embedding_metadata.jsonl`` tells us which vector row belongs
  to which ``chunk_id``.

Beginner notes
--------------
* A Chroma "collection" is like a table. Each row has an ID, a document, a
  vector, and optional metadata.
* We use the deterministic ``chunk_id`` as the Chroma ID. Rerunning this script
  uses ``upsert``, which updates those IDs instead of adding duplicates.
* We pass ``embedding_function=None`` because the vectors already exist. Chroma
  must not try to embed the text again with a different model.

RUN (after Phase 5 passes)
--------------------------
    cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
    source .venv/bin/activate
    python src/index.py
"""

import hashlib
import inspect
import json
import math
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# Independent allowlist copied from the approved five sources. A config typo
# must fail loudly instead of writing the wrong URL or scheme name to Chroma.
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
SUPPORTED_DISTANCE_METRICS = ("cosine", "l2", "ip")

# Phase 6 adds a top-level config block after Phase 5 already hashed the
# config. That earlier byte-for-byte hash must remain acceptable.
CONFIG_VECTOR_DB_MARKER = "\nvector_db:\n"

REQUIRED_EMBED_KEYS = (
    "chunks_path",
    "chunk_manifest_path",
    "vectors_path",
    "metadata_path",
    "manifest_path",
    "model_name",
    "expected_dimension",
    "normalize",
    "embedding_field",
)

REQUIRED_VECTOR_DB_KEYS = (
    "persist_directory",
    "collection_name",
    "distance_metric",
    "batch_size",
    "manifest_path",
    "indexer_version",
)

REQUIRED_CHUNK_KEYS = (
    "chunk_id",
    "source_id",
    "scheme_name",
    "section_heading",
    "source_url",
    "retrieved_at_utc",
    "retrieval_text",
)

REQUIRED_METADATA_KEYS = (
    "array_row_index",
    "chunk_id",
    "source_id",
    "scheme_name",
    "section_heading",
    "source_url",
    "source_timestamp",
    "retrieval_text_sha256",
)


class Phase6Error(Exception):
    """A clear, user-facing Phase 6 failure."""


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


def config_hashes(raw_text: str) -> Tuple[str, str]:
    """Return (current config hash, pre-vector_db config hash)."""
    full = sha256_text(raw_text)
    legacy_text = (
        raw_text.split(CONFIG_VECTOR_DB_MARKER, 1)[0]
        if CONFIG_VECTOR_DB_MARKER in raw_text
        else raw_text
    )
    return full, sha256_text(legacy_text)


def read_text(path: Path, label: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise Phase6Error("Could not read {}: {}".format(label, exc))


def read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(read_text(path, label))
    except json.JSONDecodeError as exc:
        raise Phase6Error("{} is not valid JSON: {}".format(label, exc))


def resolve_project_path(value: Any, label: str) -> Path:
    raw = clean_ws(value)
    if not raw:
        raise Phase6Error("{} is empty in config.yaml.".format(label))
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if resolved != PROJECT_ROOT and PROJECT_ROOT not in resolved.parents:
        raise Phase6Error("{} must stay inside the project folder.".format(label))
    return resolved


def relative_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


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


def validate_sources(raw: Dict[str, Any]) -> None:
    items = raw.get("sources")
    if not isinstance(items, list) or len(items) != 5:
        raise Phase6Error("config.yaml must contain exactly five approved sources.")
    approved_by_id = {item["id"]: item for item in APPROVED_SOURCES}
    seen: List[str] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise Phase6Error("Source #{} is not a mapping.".format(index))
        source_id = clean_ws(item.get("id"))
        approved = approved_by_id.get(source_id)
        if not approved:
            raise Phase6Error("Source #{} has unapproved id {!r}.".format(index, source_id))
        for key in ("scheme_name", "file_id", "url"):
            if clean_ws(item.get(key)) != approved[key]:
                raise Phase6Error("{} '{}' does not match the approved allowlist.".format(source_id, key))
        seen.append(source_id)
    if seen != [item["id"] for item in APPROVED_SOURCES]:
        raise Phase6Error("Source order must be S1, S2, S3, S4, S5.")


def validate_collection_name(name: str) -> None:
    if not (3 <= len(name) <= 512):
        raise Phase6Error("vector_db.collection_name must be 3-512 characters long.")
    if not name[0].isalnum() or not name[-1].isalnum():
        raise Phase6Error("vector_db.collection_name must start and end with a letter or digit.")
    if not all(char.isalnum() or char in "._-" for char in name):
        raise Phase6Error("vector_db.collection_name may contain only letters, digits, '.', '_' and '-'.")
    if ".." in name:
        raise Phase6Error("vector_db.collection_name cannot contain two consecutive periods.")


def load_config() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Path], Tuple[str, ...]]:
    raw_text = read_text(CONFIG_PATH, "config.yaml")
    try:
        raw = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise Phase6Error("config.yaml could not be parsed: {}".format(exc))
    if not isinstance(raw, dict):
        raise Phase6Error("config.yaml is not a mapping.")

    allowed_top_level = {"sources", "scraping", "chunking", "embedding", "vector_db", "retrieval"}
    unknown = set(raw.keys()) - allowed_top_level
    if unknown:
        raise Phase6Error("Unknown top-level config keys: {}.".format(", ".join(sorted(unknown))))

    validate_sources(raw)
    settings = raw.get("embedding")
    if not isinstance(settings, dict):
        raise Phase6Error("config.yaml has no 'embedding' mapping.")
    vector_settings = raw.get("vector_db")
    if not isinstance(vector_settings, dict):
        raise Phase6Error("config.yaml has no 'vector_db' mapping.")

    missing_embed = [key for key in REQUIRED_EMBED_KEYS if key not in settings]
    if missing_embed:
        raise Phase6Error("embedding config is missing: {}.".format(", ".join(missing_embed)))
    missing_vector = [key for key in REQUIRED_VECTOR_DB_KEYS if key not in vector_settings]
    if missing_vector:
        raise Phase6Error("vector_db config is missing: {}.".format(", ".join(missing_vector)))

    embed = dict(settings)
    model_name = clean_ws(settings["model_name"])
    if model_name != APPROVED_MODEL_NAME:
        raise Phase6Error("embedding.model_name must be {!r}; got {!r}.".format(APPROVED_MODEL_NAME, model_name))
    if clean_ws(settings["embedding_field"]) != "retrieval_text":
        raise Phase6Error("embedding.embedding_field must be 'retrieval_text'.")
    if settings["normalize"] is not True:
        raise Phase6Error("embedding.normalize must be true; stored vectors are normalized.")
    try:
        dimension = int(settings["expected_dimension"])
    except (TypeError, ValueError):
        raise Phase6Error("embedding.expected_dimension must be an integer.")
    if dimension != EXPECTED_DIMENSION:
        raise Phase6Error("embedding.expected_dimension must be {}.".format(EXPECTED_DIMENSION))
    embed["model_name"] = model_name
    embed["expected_dimension"] = dimension

    vector_db = dict(vector_settings)
    collection_name = clean_ws(vector_settings["collection_name"])
    validate_collection_name(collection_name)
    distance = clean_ws(vector_settings["distance_metric"]).lower()
    if distance not in SUPPORTED_DISTANCE_METRICS:
        raise Phase6Error(
            "vector_db.distance_metric must be one of: {}.".format(", ".join(SUPPORTED_DISTANCE_METRICS))
        )
    try:
        batch_size = int(vector_settings["batch_size"])
    except (TypeError, ValueError):
        raise Phase6Error("vector_db.batch_size must be an integer.")
    if batch_size <= 0:
        raise Phase6Error("vector_db.batch_size must be greater than 0.")
    indexer_version = clean_ws(vector_settings["indexer_version"])
    if not indexer_version:
        raise Phase6Error("vector_db.indexer_version must not be empty.")
    vector_db["collection_name"] = collection_name
    vector_db["distance_metric"] = distance
    vector_db["batch_size"] = batch_size
    vector_db["indexer_version"] = indexer_version

    paths = {
        "chunks_path": resolve_project_path(settings["chunks_path"], "embedding.chunks_path"),
        "chunk_manifest_path": resolve_project_path(
            settings["chunk_manifest_path"], "embedding.chunk_manifest_path"
        ),
        "vectors_path": resolve_project_path(settings["vectors_path"], "embedding.vectors_path"),
        "metadata_path": resolve_project_path(settings["metadata_path"], "embedding.metadata_path"),
        "embedding_manifest_path": resolve_project_path(
            settings["manifest_path"], "embedding.manifest_path"
        ),
        "persist_directory": resolve_project_path(
            vector_settings["persist_directory"], "vector_db.persist_directory"
        ),
        "chroma_manifest_path": resolve_project_path(
            vector_settings["manifest_path"], "vector_db.manifest_path"
        ),
    }
    if paths["persist_directory"] == PROJECT_ROOT:
        raise Phase6Error("vector_db.persist_directory must be a subdirectory, not the project root.")

    return embed, vector_db, paths, config_hashes(raw_text)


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
            raise Phase6Error("chunks.jsonl line {} is not valid JSON: {}".format(line_number, exc))
        if not isinstance(row, dict):
            raise Phase6Error("chunks.jsonl line {} is not an object.".format(line_number))

        missing = [key for key in REQUIRED_CHUNK_KEYS if not clean_ws(row.get(key))]
        if missing:
            raise Phase6Error("chunks.jsonl line {} is missing: {}.".format(line_number, ", ".join(missing)))

        chunk_id = clean_ws(row["chunk_id"])
        if chunk_id in seen_ids:
            raise Phase6Error("Duplicate chunk_id {} in chunks.jsonl.".format(chunk_id))
        seen_ids.add(chunk_id)

        source_id = clean_ws(row["source_id"])
        approved = approved_by_id.get(source_id)
        if not approved:
            raise Phase6Error("Chunk {} has unapproved source_id {!r}.".format(chunk_id, source_id))
        if clean_ws(row["source_url"]) != approved["url"]:
            raise Phase6Error("Chunk {} has an unapproved source_url.".format(chunk_id))
        if clean_ws(row["scheme_name"]) != approved["scheme_name"]:
            raise Phase6Error("Chunk {} has a mismatched scheme_name.".format(chunk_id))
        if row.get("chunk_index") != len(chunks) + 1:
            raise Phase6Error("Chunk {} has an unexpected chunk_index.".format(chunk_id))
        chunks.append(row)

    if not chunks:
        raise Phase6Error("chunks.jsonl has no chunks. Run Phase 4 first; nothing was indexed.")
    return chunks, sha256_text(text)


def validate_chunk_manifest(path: Path, chunks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    manifest = read_json(path, "data/chunks/chunk_manifest.json")
    if not isinstance(manifest, dict):
        raise Phase6Error("chunk_manifest.json is not an object.")
    if manifest.get("chunks_created") != len(chunks):
        raise Phase6Error("chunk_manifest.json chunks_created does not match chunks.jsonl.")
    if manifest.get("source_ids") != [item["id"] for item in APPROVED_SOURCES]:
        raise Phase6Error("chunk_manifest.json source_ids must be S1..S5.")
    counts: Dict[str, int] = {}
    for chunk in chunks:
        source_id = clean_ws(chunk["source_id"])
        counts[source_id] = counts.get(source_id, 0) + 1
    if manifest.get("chunks_by_source") != counts:
        raise Phase6Error("chunk_manifest.json chunks_by_source does not match chunks.jsonl.")
    return manifest


def load_metadata(path: Path) -> Tuple[List[Dict[str, Any]], str]:
    text = read_text(path, "data/embeddings/embedding_metadata.jsonl")
    records: List[Dict[str, Any]] = []
    seen_ids: set = set()

    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise Phase6Error("embedding_metadata.jsonl line {} is not valid JSON: {}".format(line_number, exc))
        if not isinstance(row, dict):
            raise Phase6Error("embedding_metadata.jsonl line {} is not an object.".format(line_number))
        missing = [key for key in REQUIRED_METADATA_KEYS if key not in row]
        if missing:
            raise Phase6Error("embedding_metadata.jsonl line {} is missing: {}.".format(line_number, ", ".join(missing)))
        if row.get("array_row_index") != len(records):
            raise Phase6Error("embedding_metadata.jsonl line {} has wrong array_row_index.".format(line_number))
        for key in REQUIRED_METADATA_KEYS:
            if key != "array_row_index" and not clean_ws(row.get(key)):
                raise Phase6Error("embedding_metadata.jsonl line {} has empty {}.".format(line_number, key))
        chunk_id = clean_ws(row["chunk_id"])
        if chunk_id in seen_ids:
            raise Phase6Error("Duplicate chunk_id {} in embedding_metadata.jsonl.".format(chunk_id))
        seen_ids.add(chunk_id)
        records.append(row)

    if not records:
        raise Phase6Error("embedding_metadata.jsonl is empty; nothing was indexed.")
    return records, sha256_text(text)


def load_vectors(path: Path) -> Tuple[np.ndarray, str]:
    if not path.exists():
        raise Phase6Error("vectors.npy is missing. Run Phase 5 first; nothing was indexed.")
    try:
        vectors = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise Phase6Error("Could not load vectors.npy: {}".format(exc))
    if vectors.ndim != 2:
        raise Phase6Error("vectors.npy is not a 2D matrix; got shape {}.".format(vectors.shape))
    if vectors.shape[1] != EXPECTED_DIMENSION:
        raise Phase6Error("vectors.npy has {} dimensions, expected {}.".format(vectors.shape[1], EXPECTED_DIMENSION))
    if str(vectors.dtype) != "float32":
        raise Phase6Error("vectors.npy dtype is {}, expected float32.".format(vectors.dtype))
    if not np.isfinite(vectors).all():
        raise Phase6Error("vectors.npy contains NaN or infinite values; nothing was indexed.")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise Phase6Error("vectors.npy is not normalized; nothing was indexed.")
    return vectors, sha256_file(path)


def validate_embedding_manifest(
    path: Path,
    settings: Dict[str, Any],
    paths: Dict[str, Path],
    hashes: Tuple[str, ...],
    chunks: Sequence[Dict[str, Any]],
    records: Sequence[Dict[str, Any]],
    vectors: np.ndarray,
    chunks_hash: str,
    metadata_hash: str,
    vectors_hash: str,
) -> Dict[str, Any]:
    manifest = read_json(path, "data/embeddings/embedding_manifest.json")
    if not isinstance(manifest, dict):
        raise Phase6Error("embedding_manifest.json is not an object.")

    counts: Dict[str, int] = {}
    for chunk in chunks:
        source_id = clean_ws(chunk["source_id"])
        counts[source_id] = counts.get(source_id, 0) + 1

    accepted_config = {"sha256:" + value for value in hashes}
    checks = (
        (manifest.get("model_name") == APPROVED_MODEL_NAME, "model_name is not the approved model."),
        (manifest.get("model_name") == settings["model_name"], "model_name does not match config.yaml."),
        (manifest.get("approved_model_name") == APPROVED_MODEL_NAME, "approved_model_name is wrong."),
        (manifest.get("vector_count") == vectors.shape[0], "vector_count does not match vectors.npy."),
        (manifest.get("vector_count") == len(chunks), "vector_count does not match chunk count."),
        (manifest.get("dimension") == EXPECTED_DIMENSION, "dimension is not 384."),
        (manifest.get("model_embedding_dimension") == EXPECTED_DIMENSION, "model_embedding_dimension is not 384."),
        (manifest.get("dtype") == "float32", "dtype is not float32."),
        (manifest.get("normalization") is True, "normalization is not true."),
        (manifest.get("normalize_embeddings") is True, "normalize_embeddings is not true."),
        (manifest.get("embedding_field") == "retrieval_text", "embedding_field is not retrieval_text."),
        (manifest.get("chunks_sha256") == "sha256:" + chunks_hash, "chunks_sha256 does not match chunks.jsonl."),
        (manifest.get("vectors_sha256") == "sha256:" + vectors_hash, "vectors_sha256 does not match vectors.npy."),
        (manifest.get("metadata_sha256") == "sha256:" + metadata_hash, "metadata_sha256 does not match metadata."),
        (
            manifest.get("chunk_manifest_sha256") == "sha256:" + sha256_file(paths["chunk_manifest_path"]),
            "chunk_manifest_sha256 does not match chunk_manifest.json.",
        ),
        (manifest.get("config_sha256") in accepted_config, "config_sha256 does not match config.yaml."),
        (manifest.get("source_ids") == [item["id"] for item in APPROVED_SOURCES], "source_ids must be S1..S5."),
        (manifest.get("chunks_by_source") == counts, "chunks_by_source does not match chunks.jsonl."),
        (bool(clean_ws(manifest.get("created_at_utc"))), "created_at_utc is missing."),
        (bool(clean_ws(manifest.get("embedder_version"))), "embedder_version is missing."),
        (manifest.get("oversized_inputs") == 0, "manifest records oversized inputs."),
        (len(records) == vectors.shape[0], "metadata record count does not match vector rows."),
    )
    failures = [message for ok, message in checks if not ok]
    if failures:
        raise Phase6Error("embedding_manifest.json is inconsistent: " + "; ".join(failures))
    return manifest


def align_rows(
    chunks: Sequence[Dict[str, Any]],
    records: Sequence[Dict[str, Any]],
    vectors: np.ndarray,
) -> None:
    if len(chunks) != len(records) or len(chunks) != vectors.shape[0]:
        raise Phase6Error(
            "Row count mismatch: chunks={}, metadata={}, vectors={}.".format(
                len(chunks), len(records), vectors.shape[0]
            )
        )

    for index, (chunk, record, vector) in enumerate(zip(chunks, records, vectors)):
        chunk_id = clean_ws(chunk["chunk_id"])
        if record.get("array_row_index") != index:
            raise Phase6Error("Metadata row {} has wrong array_row_index.".format(index))
        if clean_ws(record["chunk_id"]) != chunk_id:
            raise Phase6Error(
                "Vector row {} maps to {}, expected {}.".format(index, clean_ws(record["chunk_id"]), chunk_id)
            )
        comparisons = (
            ("source_id", "source_id"),
            ("scheme_name", "scheme_name"),
            ("section_heading", "section_heading"),
            ("source_url", "source_url"),
            ("source_timestamp", "retrieved_at_utc"),
        )
        for metadata_key, chunk_key in comparisons:
            if clean_ws(record.get(metadata_key)) != clean_ws(chunk.get(chunk_key)):
                raise Phase6Error("Row {} metadata {} no longer matches the chunk.".format(index, metadata_key))
        expected_hash = "sha256:" + sha256_text(clean_ws(chunk["retrieval_text"]))
        if clean_ws(record["retrieval_text_sha256"]) != expected_hash:
            raise Phase6Error("Row {} retrieval_text checksum does not match the chunk.".format(index))
        if not np.isfinite(vector).all():
            raise Phase6Error("Vector row {} contains NaN or infinite values.".format(index))


def scalar_metadata(value: Any) -> Any:
    """Chroma metadata must be scalar; drop null/empty values instead of guessing."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return None


def build_record_metadata(
    chunk: Dict[str, Any], record: Dict[str, Any], model_name: str
) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {}

    def add(key: str, value: Any) -> None:
        scalar = scalar_metadata(value)
        if scalar is not None:
            metadata[key] = scalar

    # Required, source-backed fields. Nothing here is invented.
    add("chunk_id", chunk.get("chunk_id"))
    add("source_id", chunk.get("source_id"))
    add("source_url", chunk.get("source_url"))
    add("scheme_name", chunk.get("scheme_name"))
    add("section_heading", chunk.get("section_heading"))
    # source_timestamp in Phase 5 is the original retrieved_at_utc.
    add("source_timestamp", record.get("source_timestamp"))
    add("retrieved_at_utc", chunk.get("retrieved_at_utc"))
    add("retrieval_text_sha256", record.get("retrieval_text_sha256"))
    add("embedding_model", model_name)

    # Optional fields: include only if the source artifact actually has them.
    add("section", chunk.get("section"))
    add("section_number", chunk.get("section_number"))
    add("scraped_at_utc", chunk.get("scraped_at_utc"))
    add("original_document_id", chunk.get("original_document_id"))
    add("chunk_index", chunk.get("chunk_index"))
    add("content_hash", chunk.get("content_hash"))
    return metadata


def build_collection_identity(
    settings: Dict[str, Any],
    vector_db: Dict[str, Any],
    embedding_manifest: Dict[str, Any],
    chunks_hash: str,
    chunk_count: int,
) -> Dict[str, Any]:
    return {
        "embedding_model": settings["model_name"],
        "embedding_dimension": EXPECTED_DIMENSION,
        "embedding_normalized": True,
        "embedder_version": clean_ws(embedding_manifest.get("embedder_version")),
        "chroma_indexer_version": vector_db["indexer_version"],
        "chunk_count": int(chunk_count),
        "source_checksum": "sha256:" + chunks_hash,
    }


def space_from_dict(value: Any) -> Optional[str]:
    if not isinstance(value, dict):
        return None
    if "hnsw:space" in value:
        return clean_ws(value.get("hnsw:space")).lower() or None
    hnsw = value.get("hnsw")
    if isinstance(hnsw, dict) and "space" in hnsw:
        return clean_ws(hnsw.get("space")).lower() or None
    if "spann" in value:
        return "spann"
    return None


def collection_distance(collection: Any) -> Optional[str]:
    """Read the distance metric from old-style metadata or new-style config."""
    metadata = getattr(collection, "metadata", None)
    found = space_from_dict(metadata)
    if found:
        return found

    configuration = getattr(collection, "configuration", None)
    found = space_from_dict(configuration)
    if found:
        return found

    if configuration is not None:
        for converter in ("dict", "model_dump"):
            method = getattr(configuration, converter, None)
            if callable(method):
                try:
                    found = space_from_dict(method())
                except Exception:
                    found = None
                if found:
                    return found
        attributes = getattr(configuration, "__dict__", None)
        found = space_from_dict(attributes)
        if found:
            return found
    return None


def open_collection(
    client: Any, name: str, identity: Dict[str, Any], distance: str
) -> Any:
    """Get or create the collection without deleting/resetting anything."""
    metadata = dict(identity)
    kwargs: Dict[str, Any] = {
        "name": name,
        "metadata": metadata,
        "embedding_function": None,
    }
    try:
        parameters = inspect.signature(client.get_or_create_collection).parameters
    except (TypeError, ValueError):
        parameters = {}

    if "configuration" in parameters:
        kwargs["configuration"] = {"hnsw": {"space": distance}}
    else:
        # Older Chroma versions store HNSW settings in collection metadata.
        metadata["hnsw:space"] = distance

    try:
        collection = client.get_or_create_collection(**kwargs)
    except TypeError as exc:
        raise Phase6Error(
            "This ChromaDB version did not accept the collection options: {}. "
            "Install the supported range with: python -m pip install 'chromadb>=0.5,<2.0'".format(exc)
        )

    metadata_read = getattr(collection, "metadata", None)
    if not isinstance(metadata_read, dict):
        raise Phase6Error(
            "Could not read collection metadata. Refusing to index because model identity cannot be confirmed."
        )

    problems: List[str] = []
    for key, expected in identity.items():
        if key not in metadata_read:
            problems.append("missing {}".format(key))
        elif metadata_read.get(key) != expected:
            problems.append("{} is {!r}, expected {!r}".format(key, metadata_read.get(key), expected))
    actual_distance = collection_distance(collection)
    if actual_distance is None:
        problems.append("distance metric cannot be confirmed")
    elif actual_distance != distance:
        problems.append("distance is {!r}, expected {!r}".format(actual_distance, distance))
    if problems:
        raise Phase6Error(
            "Existing collection {!r} is incompatible: {}. Nothing was deleted, reset, or written.".format(
                name, "; ".join(problems)
            )
        )
    return collection


def all_record_ids(collection: Any) -> List[str]:
    try:
        result = collection.get(include=[])
    except Exception:
        # Some Chroma versions reject an empty include list; IDs are always
        # returned by get(), so retry without the option.
        result = collection.get()
    ids = result.get("ids") if isinstance(result, dict) else None
    if ids is None:
        raise Phase6Error("ChromaDB did not return record IDs; nothing was written.")
    return [clean_ws(value) for value in ids]


def main() -> int:
    print("Phase 6 — storing existing embeddings in ChromaDB")
    print("=" * 54)

    try:
        settings, vector_db, paths, hashes = load_config()
        chunks, chunks_hash = load_chunks(paths["chunks_path"])
        validate_chunk_manifest(paths["chunk_manifest_path"], chunks)
        records, metadata_hash = load_metadata(paths["metadata_path"])
        vectors, vectors_hash = load_vectors(paths["vectors_path"])
        embedding_manifest = validate_embedding_manifest(
            paths["embedding_manifest_path"],
            settings,
            paths,
            hashes,
            chunks,
            records,
            vectors,
            chunks_hash,
            metadata_hash,
            vectors_hash,
        )
        align_rows(chunks, records, vectors)

        expected_ids = [clean_ws(chunk["chunk_id"]) for chunk in chunks]
        print("Validated chunks / vectors: {}".format(len(expected_ids)))
        print("Vector shape: {}".format(vectors.shape))
        print("Model: {}".format(settings["model_name"]))
        print("Row alignment: PASS — every vector row maps to its chunk_id.")
        print("Collection: {}".format(vector_db["collection_name"]))
        print("Storage directory: {}".format(relative_path(paths["persist_directory"])))

        try:
            import chromadb
        except ImportError as exc:
            raise Phase6Error(
                "chromadb is not installed. Run: python -m pip install -r requirements.txt"
            ) from exc

        paths["persist_directory"].mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(paths["persist_directory"]))
        identity = build_collection_identity(
            settings, vector_db, embedding_manifest, chunks_hash, len(chunks)
        )
        collection = open_collection(
            client, vector_db["collection_name"], identity, vector_db["distance_metric"]
        )

        existing_ids = all_record_ids(collection)
        if len(existing_ids) != len(set(existing_ids)):
            raise Phase6Error(
                "ChromaDB contains duplicate record IDs. Nothing was written; inspect the collection manually."
            )
        unexpected = sorted(set(existing_ids) - set(expected_ids))
        if unexpected:
            preview = ", ".join(unexpected[:10])
            raise Phase6Error(
                "ChromaDB contains {} unexpected/stale record(s): {}. "
                "Refusing to write. No collection was deleted or reset.".format(
                    len(unexpected), preview
                )
            )

        existing_set = set(existing_ids)
        to_insert = [chunk_id for chunk_id in expected_ids if chunk_id not in existing_set]
        to_update = [chunk_id for chunk_id in expected_ids if chunk_id in existing_set]
        print(
            "Existing expected records: {} (will update); new records: {} (will insert).".format(
                len(to_update), len(to_insert)
            )
        )

        batch_size = vector_db["batch_size"]
        for start in range(0, len(expected_ids), batch_size):
            end = min(start + batch_size, len(expected_ids))
            row_indices = list(range(start, end))
            collection.upsert(
                ids=[expected_ids[row] for row in row_indices],
                documents=[clean_ws(chunks[row]["retrieval_text"]) for row in row_indices],
                embeddings=[vectors[row].tolist() for row in row_indices],
                metadatas=[
                    build_record_metadata(chunks[row], records[row], settings["model_name"])
                    for row in row_indices
                ],
            )

        persist = getattr(client, "persist", None)
        if callable(persist):
            try:
                persist()
            except Exception as exc:
                print("WARNING: client.persist() was unavailable ({}); PersistentClient writes to disk automatically.".format(exc))

        final_count = int(collection.count())
        if final_count != len(expected_ids):
            raise Phase6Error(
                "Final collection count is {}, expected {}. No deletion was performed.".format(
                    final_count, len(expected_ids)
                )
            )

        manifest = {
            "chroma_index_manifest_version": 1,
            "indexer_version": vector_db["indexer_version"],
            "indexed_at_utc": utc_now(),
            "collection_name": vector_db["collection_name"],
            "persist_directory": relative_path(paths["persist_directory"]),
            "distance_metric": vector_db["distance_metric"],
            "expected_count": len(expected_ids),
            "expected_ids": expected_ids,
            "id_order": "array_row_index",
            "model_name": settings["model_name"],
            "embedding_dimension": EXPECTED_DIMENSION,
            "normalization": True,
            "source_checksum": "sha256:" + chunks_hash,
            "chunks_sha256": "sha256:" + chunks_hash,
            "vectors_sha256": "sha256:" + vectors_hash,
            "embedding_metadata_sha256": "sha256:" + metadata_hash,
            "embedding_manifest_sha256": "sha256:" + sha256_file(paths["embedding_manifest_path"]),
            "embedding_config_sha256": embedding_manifest.get("config_sha256"),
            "inserted": len(to_insert),
            "updated": len(to_update),
            "final_collection_count": final_count,
        }
        atomic_write_text(
            paths["chroma_manifest_path"], json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )

        print("Inserted: {}".format(len(to_insert)))
        print("Updated:  {}".format(len(to_update)))
        print("Final collection count: {}".format(final_count))
        print("Wrote {}".format(relative_path(paths["chroma_manifest_path"])))
        print("RESULT: PASS — existing embeddings are stored in local ChromaDB.")
        return 0

    except Phase6Error as exc:
        print("ERROR: {}".format(exc))
        print("RESULT: FAIL — Phase 6 did not complete; no ChromaDB deletion or reset was performed.")
        return 2
    except KeyboardInterrupt:
        print("\nERROR: interrupted by user. No deletion or reset was performed.")
        return 130
    except Exception as exc:
        print("ERROR: unexpected failure: {}".format(exc))
        print("RESULT: FAIL — fix the issue before using ChromaDB.")
        return 2


if __name__ == "__main__":
    sys.exit(main())
