#!/usr/bin/env python3
"""Phase 6 verifier for the local ChromaDB collection.

This script is READ-ONLY. It reopens the persisted ChromaDB from disk and checks
the stored records against the original Phase 4/5 artifacts. It does NOT scrape,
embed, delete, reset, query Groq, or write any files.

WHAT IT CHECKS
--------------
1. Every expected chunk_id is present in Chroma.
2. Chroma has no unexpected/stale IDs.
3. The Chroma count equals the validated vector count.
4. Every stored embedding has 384 dimensions.
5. Every stored embedding matches its saved vector (small numerical tolerance).
6. Every stored document matches the correct ``retrieval_text``.
7. Stored source URLs, scheme names, headings and timestamps match the chunks.
8. Records cover all five approved source documents.
9. The model and index manifest agree with the input artifacts.
10. The collection can be reopened from disk.
11. A nearest-neighbor smoke test returns the record's own chunk_id.

RUN
---
    cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
    source .venv/bin/activate
    python src/verify_chroma.py
"""

import hashlib
import inspect
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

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
VECTOR_TOLERANCE = 1e-5
SUPPORTED_DISTANCE_METRICS = ("cosine", "l2", "ip")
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
REQUIRED_CHROMA_MANIFEST_KEYS = (
    "collection_name",
    "expected_count",
    "expected_ids",
    "model_name",
    "embedding_dimension",
    "normalization",
    "source_checksum",
    "indexed_at_utc",
    "inserted",
    "updated",
    "final_collection_count",
)


class Report:
    """Simple PASS/WARNING/FAIL reporter."""

    def __init__(self) -> None:
        self.passed = 0
        self.warnings = 0
        self.failed = 0

    def ok(self, source: str, message: str) -> None:
        self.passed += 1
        print("[PASS]    {}: {}".format(source, message))

    def warn(self, source: str, message: str) -> None:
        self.warnings += 1
        print("[WARNING] {}: {}".format(source, message))

    def fail(self, source: str, message: str) -> None:
        self.failed += 1
        print("[FAIL]    {}: {}".format(source, message))

    def summary(self) -> None:
        print("-" * 58)
        print("PASS:     {}".format(self.passed))
        print("WARNINGS: {}".format(self.warnings))
        print("FAIL:     {}".format(self.failed))
        if self.failed:
            print("RESULT: FAIL — do not use this ChromaDB collection in Phase 7.")
        else:
            print("RESULT: PASS — ChromaDB records match the validated Phase 5 embeddings.")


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
    full = sha256_text(raw_text)
    legacy_text = (
        raw_text.split(CONFIG_VECTOR_DB_MARKER, 1)[0]
        if CONFIG_VECTOR_DB_MARKER in raw_text
        else raw_text
    )
    return full, sha256_text(legacy_text)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def read_json(path: Path, label: str, report: Report) -> Any:
    if not path.exists():
        report.fail(label, "missing file: {}".format(relative_path(path)))
        return None
    try:
        return json.loads(read_text(path))
    except (OSError, json.JSONDecodeError) as exc:
        report.fail(label, "could not parse {}: {}".format(path.name, exc))
        return None


def resolve_project_path(value: Any, label: str, report: Report) -> Optional[Path]:
    raw = clean_ws(value)
    if not raw:
        report.fail("config", "{} is empty.".format(label))
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if resolved != PROJECT_ROOT and PROJECT_ROOT not in resolved.parents:
        report.fail("config", "{} must stay inside the project folder.".format(label))
        return None
    return resolved


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def scalar_metadata(value: Any) -> Any:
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


def validate_sources(raw: Dict[str, Any], report: Report) -> bool:
    items = raw.get("sources")
    if not isinstance(items, list) or len(items) != 5:
        report.fail("config", "config.yaml must contain exactly five approved sources.")
        return False
    approved_by_id = {item["id"]: item for item in APPROVED_SOURCES}
    seen: List[str] = []
    valid = True
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            report.fail("config", "Source #{} is not a mapping.".format(index))
            valid = False
            continue
        source_id = clean_ws(item.get("id"))
        approved = approved_by_id.get(source_id)
        if not approved:
            report.fail("config", "Source #{} has unapproved id {!r}.".format(index, source_id))
            valid = False
            continue
        for key in ("scheme_name", "file_id", "url"):
            if clean_ws(item.get(key)) != approved[key]:
                report.fail("config", "{} '{}' does not match the approved allowlist.".format(source_id, key))
                valid = False
        seen.append(source_id)
    if seen != [item["id"] for item in APPROVED_SOURCES]:
        report.fail("config", "Source order must be S1..S5.")
        valid = False
    return valid


def validate_collection_name(name: str, report: Report) -> bool:
    if not (3 <= len(name) <= 512):
        report.fail("config", "vector_db.collection_name must be 3-512 characters long.")
        return False
    if not name[0].isalnum() or not name[-1].isalnum():
        report.fail("config", "vector_db.collection_name must start and end with a letter or digit.")
        return False
    if not all(char.isalnum() or char in "._-" for char in name):
        report.fail("config", "vector_db.collection_name has invalid characters.")
        return False
    if ".." in name:
        report.fail("config", "vector_db.collection_name cannot contain two consecutive periods.")
        return False
    return True


def load_config(
    report: Report,
) -> Tuple[
    Optional[Dict[str, Any]],
    Optional[Dict[str, Any]],
    Optional[Dict[str, Path]],
    Optional[Tuple[str, ...]],
]:
    if not CONFIG_PATH.exists():
        report.fail("config", "config.yaml is missing.")
        return None, None, None, None
    try:
        raw_text = read_text(CONFIG_PATH)
        raw = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as exc:
        report.fail("config", "config.yaml could not be read: {}".format(exc))
        return None, None, None, None
    if not isinstance(raw, dict):
        report.fail("config", "config.yaml is not a mapping.")
        return None, None, None, None

    allowed = {"sources", "scraping", "chunking", "embedding", "vector_db", "retrieval"}
    unknown = set(raw.keys()) - allowed
    if unknown:
        report.fail("config", "Unknown top-level keys: {}.".format(", ".join(sorted(unknown))))

    sources_ok = validate_sources(raw, report)
    settings = raw.get("embedding")
    if not isinstance(settings, dict):
        report.fail("config", "config.yaml has no 'embedding' mapping.")
        return None, None, None, None
    vector_settings = raw.get("vector_db")
    if not isinstance(vector_settings, dict):
        report.fail("config", "config.yaml has no 'vector_db' mapping.")
        return None, None, None, None

    missing_embed = [key for key in REQUIRED_EMBED_KEYS if key not in settings]
    if missing_embed:
        report.fail("config", "embedding config is missing: {}.".format(", ".join(missing_embed)))
    missing_vector = [key for key in REQUIRED_VECTOR_DB_KEYS if key not in vector_settings]
    if missing_vector:
        report.fail("config", "vector_db config is missing: {}.".format(", ".join(missing_vector)))

    embed = dict(settings)
    model_name = clean_ws(settings.get("model_name"))
    if model_name != APPROVED_MODEL_NAME:
        report.fail("config", "embedding.model_name must be {!r}.".format(APPROVED_MODEL_NAME))
    if clean_ws(settings.get("embedding_field")) != "retrieval_text":
        report.fail("config", "embedding.embedding_field must be 'retrieval_text'.")
    if settings.get("normalize") is not True:
        report.fail("config", "embedding.normalize must be true.")
    try:
        dimension = int(settings.get("expected_dimension"))
    except (TypeError, ValueError):
        dimension = -1
    if dimension != EXPECTED_DIMENSION:
        report.fail("config", "embedding.expected_dimension must be {}.".format(EXPECTED_DIMENSION))
    embed["model_name"] = model_name
    embed["expected_dimension"] = dimension

    vector_db = dict(vector_settings)
    collection_name = clean_ws(vector_settings.get("collection_name"))
    if not collection_name:
        report.fail("config", "vector_db.collection_name must not be empty.")
    elif not validate_collection_name(collection_name, report):
        pass
    distance = clean_ws(vector_settings.get("distance_metric")).lower()
    if distance not in SUPPORTED_DISTANCE_METRICS:
        report.fail(
            "config",
            "vector_db.distance_metric must be one of: {}.".format(", ".join(SUPPORTED_DISTANCE_METRICS)),
        )
    try:
        batch_size = int(vector_settings.get("batch_size"))
    except (TypeError, ValueError):
        batch_size = -1
    if batch_size <= 0:
        report.fail("config", "vector_db.batch_size must be greater than 0.")
    indexer_version = clean_ws(vector_settings.get("indexer_version"))
    if not indexer_version:
        report.fail("config", "vector_db.indexer_version must not be empty.")
    vector_db["collection_name"] = collection_name
    vector_db["distance_metric"] = distance
    vector_db["batch_size"] = batch_size
    vector_db["indexer_version"] = indexer_version

    paths: Dict[str, Path] = {}
    path_specs = (
        ("chunks_path", settings, "chunks_path", "embedding.chunks_path"),
        ("chunk_manifest_path", settings, "chunk_manifest_path", "embedding.chunk_manifest_path"),
        ("vectors_path", settings, "vectors_path", "embedding.vectors_path"),
        ("metadata_path", settings, "metadata_path", "embedding.metadata_path"),
        ("embedding_manifest_path", settings, "manifest_path", "embedding.manifest_path"),
        ("persist_directory", vector_settings, "persist_directory", "vector_db.persist_directory"),
        ("chroma_manifest_path", vector_settings, "manifest_path", "vector_db.manifest_path"),
    )
    for target_key, source, source_key, label in path_specs:
        resolved = resolve_project_path(source.get(source_key), label, report)
        if resolved is None:
            return None, None, None, None
        paths[target_key] = resolved
    if paths["persist_directory"] == PROJECT_ROOT:
        report.fail("config", "vector_db.persist_directory must be a subdirectory, not the project root.")

    if not sources_ok:
        return None, None, None, None
    if report.failed == 0:
        report.ok("config", "five approved sources, embedding settings and vector_db settings are valid.")
    else:
        report.fail("config", "configuration has errors; see the messages above.")
    return embed, vector_db, paths, config_hashes(raw_text)


def load_chunks(path: Path, report: Report) -> Optional[List[Dict[str, Any]]]:
    if not path.exists():
        report.fail("chunks", "chunks.jsonl is missing.")
        return None
    try:
        text = read_text(path)
    except OSError as exc:
        report.fail("chunks", "could not read chunks.jsonl: {}".format(exc))
        return None

    approved_by_id = {item["id"]: item for item in APPROVED_SOURCES}
    chunks: List[Dict[str, Any]] = []
    seen_ids: set = set()
    valid = True
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            report.fail("chunks", "line {} is not valid JSON: {}".format(line_number, exc))
            return None
        if not isinstance(row, dict):
            report.fail("chunks", "line {} is not an object.".format(line_number))
            return None
        missing = [key for key in REQUIRED_CHUNK_KEYS if not clean_ws(row.get(key))]
        if missing:
            report.fail("chunks", "line {} is missing: {}.".format(line_number, ", ".join(missing)))
            valid = False
            continue
        chunk_id = clean_ws(row["chunk_id"])
        if chunk_id in seen_ids:
            report.fail("chunks", "duplicate chunk_id {}.".format(chunk_id))
            valid = False
        seen_ids.add(chunk_id)
        source_id = clean_ws(row["source_id"])
        approved = approved_by_id.get(source_id)
        if not approved:
            report.fail(chunk_id, "unapproved source_id {!r}.".format(source_id))
            valid = False
        else:
            if clean_ws(row["source_url"]) != approved["url"]:
                report.fail(chunk_id, "source_url is not the approved URL for {}.".format(source_id))
                valid = False
            if clean_ws(row["scheme_name"]) != approved["scheme_name"]:
                report.fail(chunk_id, "scheme_name does not match {}.".format(source_id))
                valid = False
        if row.get("chunk_index") != len(chunks) + 1:
            report.fail(chunk_id, "chunk_index is not the expected file order.")
            valid = False
        chunks.append(row)

    if not chunks:
        report.fail("chunks", "chunks.jsonl is empty.")
        return None
    if not valid:
        return None
    report.ok("chunks", "{} unique validated chunk IDs loaded.".format(len(chunks)))
    return chunks


def validate_chunk_manifest(
    path: Path, chunks: Sequence[Dict[str, Any]], report: Report
) -> Optional[Dict[str, Any]]:
    manifest = read_json(path, "chunk_manifest", report)
    if not isinstance(manifest, dict):
        return None
    valid = True

    def require(condition: bool, message: str) -> None:
        nonlocal valid
        if not condition:
            report.fail("chunk_manifest", message)
            valid = False

    counts: Dict[str, int] = {}
    for chunk in chunks:
        source_id = clean_ws(chunk["source_id"])
        counts[source_id] = counts.get(source_id, 0) + 1
    require(manifest.get("chunks_created") == len(chunks), "chunks_created does not match chunks.jsonl.")
    require(manifest.get("source_ids") == [item["id"] for item in APPROVED_SOURCES], "source_ids must be S1..S5.")
    require(manifest.get("chunks_by_source") == counts, "chunks_by_source does not match chunks.jsonl.")
    if not valid:
        return None
    report.ok("chunk_manifest", "chunk count and per-source counts agree with chunks.jsonl.")
    return manifest


def load_metadata(path: Path, report: Report) -> Optional[List[Dict[str, Any]]]:
    if not path.exists():
        report.fail("metadata", "embedding_metadata.jsonl is missing.")
        return None
    try:
        text = read_text(path)
    except OSError as exc:
        report.fail("metadata", "could not read metadata file: {}".format(exc))
        return None

    records: List[Dict[str, Any]] = []
    valid = True
    seen_ids: set = set()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            report.fail("metadata", "line {} is not valid JSON: {}".format(line_number, exc))
            return None
        if not isinstance(row, dict):
            report.fail("metadata", "line {} is not an object.".format(line_number))
            return None
        missing = [key for key in REQUIRED_METADATA_KEYS if key not in row]
        if missing:
            report.fail("metadata", "line {} is missing: {}.".format(line_number, ", ".join(missing)))
            valid = False
        if row.get("array_row_index") != len(records):
            report.fail("metadata", "line {} has wrong array_row_index.".format(line_number))
            valid = False
        chunk_id = clean_ws(row.get("chunk_id"))
        if chunk_id in seen_ids:
            report.fail("metadata", "duplicate chunk_id {}.".format(chunk_id))
            valid = False
        seen_ids.add(chunk_id)
        records.append(row)

    if not records:
        report.fail("metadata", "embedding_metadata.jsonl is empty.")
        return None
    if not valid:
        return None
    report.ok("metadata", "{} records loaded with complete required fields.".format(len(records)))
    return records


def load_vectors(path: Path, report: Report, expected_count: Optional[int]) -> Optional[np.ndarray]:
    if not path.exists():
        report.fail("vectors", "vectors.npy is missing.")
        return None
    try:
        vectors = np.load(path, allow_pickle=False)
    except Exception as exc:
        report.fail("vectors", "could not load vectors.npy: {}".format(exc))
        return None
    if vectors.ndim != 2:
        report.fail("vectors", "expected a 2D matrix, got shape {}.".format(vectors.shape))
        return None
    if vectors.shape[1] != EXPECTED_DIMENSION:
        report.fail("vectors", "dimension is {}, expected {}.".format(vectors.shape[1], EXPECTED_DIMENSION))
        return None
    if expected_count is not None and vectors.shape[0] != expected_count:
        report.fail(
            "vectors",
            "vector count {} does not match {} chunks.".format(vectors.shape[0], expected_count),
        )
        return None
    if str(vectors.dtype) != "float32":
        report.fail("vectors", "dtype is {}, expected float32.".format(vectors.dtype))
        return None
    if not np.isfinite(vectors).all():
        report.fail("vectors", "NaN or infinite values found.")
        return None
    report.ok("vectors", "shape {}, float32, finite.".format(vectors.shape))
    return vectors


def validate_alignment(
    chunks: Sequence[Dict[str, Any]],
    records: Sequence[Dict[str, Any]],
    vectors: np.ndarray,
    report: Report,
) -> bool:
    if len(chunks) != len(records) or len(chunks) != vectors.shape[0]:
        report.fail(
            "alignment",
            "row counts differ: chunks={}, metadata={}, vectors={}.".format(
                len(chunks), len(records), vectors.shape[0]
            ),
        )
        return False
    valid = True
    for index, (chunk, record) in enumerate(zip(chunks, records)):
        chunk_id = clean_ws(chunk["chunk_id"])
        if record.get("array_row_index") != index:
            report.fail("alignment", "row {} has wrong array_row_index.".format(index))
            valid = False
        if clean_ws(record.get("chunk_id")) != chunk_id:
            report.fail("alignment", "row {} maps to the wrong chunk_id.".format(index))
            valid = False
        expected_hash = "sha256:" + sha256_text(clean_ws(chunk["retrieval_text"]))
        if clean_ws(record.get("retrieval_text_sha256")) != expected_hash:
            report.fail(chunk_id, "retrieval_text checksum does not match the chunk.")
            valid = False
    if valid:
        report.ok("alignment", "every vector row maps to the correct chunk_id and text checksum.")
    return valid


def validate_embedding_manifest(
    manifest: Optional[Dict[str, Any]],
    settings: Dict[str, Any],
    paths: Dict[str, Path],
    hashes: Tuple[str, ...],
    chunks: Sequence[Dict[str, Any]],
    records: Sequence[Dict[str, Any]],
    vectors: np.ndarray,
    chunks_hash: str,
    metadata_hash: str,
    vectors_hash: str,
    report: Report,
) -> bool:
    if not isinstance(manifest, dict):
        return False
    valid = True

    def require(condition: bool, message: str) -> None:
        nonlocal valid
        if not condition:
            report.fail("embedding_manifest", message)
            valid = False

    counts: Dict[str, int] = {}
    for chunk in chunks:
        source_id = clean_ws(chunk["source_id"])
        counts[source_id] = counts.get(source_id, 0) + 1
    accepted_config = {"sha256:" + value for value in hashes}
    require(manifest.get("model_name") == APPROVED_MODEL_NAME, "model_name is not the approved model.")
    require(manifest.get("model_name") == settings["model_name"], "model_name does not match config.yaml.")
    require(manifest.get("vector_count") == vectors.shape[0], "vector_count does not match vectors.npy.")
    require(manifest.get("vector_count") == len(chunks), "vector_count does not match chunk count.")
    require(manifest.get("dimension") == EXPECTED_DIMENSION, "dimension is not 384.")
    require(manifest.get("dtype") == "float32", "dtype is not float32.")
    require(manifest.get("normalization") is True, "normalization is not true.")
    require(manifest.get("chunks_sha256") == "sha256:" + chunks_hash, "chunks_sha256 does not match chunks.jsonl.")
    require(manifest.get("vectors_sha256") == "sha256:" + vectors_hash, "vectors_sha256 does not match vectors.npy.")
    require(manifest.get("metadata_sha256") == "sha256:" + metadata_hash, "metadata_sha256 does not match metadata.")
    require(
        manifest.get("chunk_manifest_sha256") == "sha256:" + sha256_file(paths["chunk_manifest_path"]),
        "chunk_manifest_sha256 does not match chunk_manifest.json.",
    )
    require(manifest.get("config_sha256") in accepted_config, "config_sha256 does not match config.yaml.")
    require(manifest.get("embedding_field") == "retrieval_text", "embedding_field is not retrieval_text.")
    require(manifest.get("source_ids") == [item["id"] for item in APPROVED_SOURCES], "source_ids must be S1..S5.")
    require(manifest.get("chunks_by_source") == counts, "chunks_by_source does not match chunks.jsonl.")
    require(len(records) == vectors.shape[0], "metadata record count does not match vector rows.")
    if valid:
        report.ok("embedding_manifest", "model, counts, checksums and config agree with input artifacts.")
    return valid


def validate_chroma_manifest(
    manifest: Optional[Dict[str, Any]],
    settings: Dict[str, Any],
    vector_db: Dict[str, Any],
    embedding_manifest: Dict[str, Any],
    expected_ids: Sequence[str],
    actual_count: int,
    actual_ids: Sequence[str],
    vectors_hash: str,
    metadata_hash: str,
    report: Report,
) -> bool:
    if not isinstance(manifest, dict):
        return False
    valid = True

    def require(condition: bool, message: str) -> None:
        nonlocal valid
        if not condition:
            report.fail("chroma_manifest", message)
            valid = False

    missing = [key for key in REQUIRED_CHROMA_MANIFEST_KEYS if key not in manifest]
    if missing:
        report.fail("chroma_manifest", "missing keys: {}.".format(", ".join(missing)))
        return False
    require(manifest.get("collection_name") == vector_db["collection_name"], "collection_name does not match config.")
    require(manifest.get("expected_count") == len(expected_ids), "expected_count does not match validated chunks.")
    require(manifest.get("expected_ids") == list(expected_ids), "expected_ids do not match validated chunks.")
    require(manifest.get("model_name") == settings["model_name"], "model_name does not match config.yaml.")
    require(manifest.get("model_name") == APPROVED_MODEL_NAME, "model_name is not the approved model.")
    require(manifest.get("embedding_dimension") == EXPECTED_DIMENSION, "embedding_dimension is not 384.")
    require(manifest.get("normalization") is True, "normalization must be true.")
    require(manifest.get("source_checksum") == embedding_manifest.get("chunks_sha256"), "source_checksum does not match embedding_manifest.json.")
    require(manifest.get("vectors_sha256") == "sha256:" + vectors_hash, "vectors_sha256 does not match vectors.npy.")
    require(manifest.get("embedding_metadata_sha256") == "sha256:" + metadata_hash, "metadata checksum does not match.")
    require(manifest.get("final_collection_count") == actual_count, "final_collection_count does not match ChromaDB.")
    require(manifest.get("distance_metric") == vector_db["distance_metric"], "distance_metric does not match config.")
    require(manifest.get("indexer_version") == vector_db["indexer_version"], "indexer_version does not match config.")
    require(
        (manifest.get("inserted", 0) + manifest.get("updated", 0)) == len(expected_ids),
        "inserted + updated does not equal expected_count.",
    )
    require(bool(clean_ws(manifest.get("indexed_at_utc"))), "indexed_at_utc is missing.")
    require(set(actual_ids) == set(expected_ids), "record IDs in ChromaDB do not match the manifest.")
    if valid:
        report.ok("chroma_manifest", "collection, model, count, IDs and source checksum agree.")
    return valid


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
        found = space_from_dict(getattr(configuration, "__dict__", None))
        if found:
            return found
    return None


def get_collection(client: Any, name: str, report: Report, label: str) -> Optional[Any]:
    try:
        parameters = inspect.signature(client.get_collection).parameters
    except (TypeError, ValueError):
        parameters = {}
    try:
        if "embedding_function" in parameters:
            return client.get_collection(name=name, embedding_function=None)
        return client.get_collection(name=name)
    except Exception as exc:
        report.fail(label, "could not open collection {!r}: {}".format(name, exc))
        return None


def raw_ids(collection: Any) -> Optional[List[str]]:
    try:
        try:
            result = collection.get(include=[])
        except TypeError:
            result = collection.get()
    except Exception:
        return None
    if not isinstance(result, dict) or "ids" not in result:
        return None
    return [clean_ws(value) for value in result["ids"]]


def check_collection_identity(
    collection: Any,
    settings: Dict[str, Any],
    vector_db: Dict[str, Any],
    embedding_manifest: Dict[str, Any],
    chunks_hash: str,
    chunk_count: int,
    report: Report,
) -> bool:
    metadata = getattr(collection, "metadata", None)
    if not isinstance(metadata, dict):
        report.fail("collection", "collection metadata is missing; model identity cannot be confirmed.")
        return False
    expected = {
        "embedding_model": settings["model_name"],
        "embedding_dimension": EXPECTED_DIMENSION,
        "embedding_normalized": True,
        "embedder_version": clean_ws(embedding_manifest.get("embedder_version")),
        "chroma_indexer_version": vector_db["indexer_version"],
        "chunk_count": int(chunk_count),
        "source_checksum": "sha256:" + chunks_hash,
    }
    valid = True
    for key, value in expected.items():
        if key not in metadata:
            report.fail("collection", "metadata is missing {}.".format(key))
            valid = False
        elif metadata.get(key) != value:
            report.fail(
                "collection",
                "metadata {} is {!r}, expected {!r}.".format(key, metadata.get(key), value),
            )
            valid = False
    distance = collection_distance(collection)
    if distance is None:
        report.fail("collection", "distance metric cannot be confirmed.")
        valid = False
    elif distance != vector_db["distance_metric"]:
        report.fail(
            "collection",
            "distance is {!r}, expected {!r}.".format(distance, vector_db["distance_metric"]),
        )
        valid = False
    if valid:
        report.ok("collection", "model identity and distance metric match config and input artifacts.")
    return valid


def check_stored_records(
    collection: Any,
    chunks: Sequence[Dict[str, Any]],
    records: Sequence[Dict[str, Any]],
    vectors: np.ndarray,
    settings: Dict[str, Any],
    report: Report,
) -> bool:
    expected_ids = [clean_ws(chunk["chunk_id"]) for chunk in chunks]
    try:
        result = collection.get(
            ids=expected_ids,
            include=["embeddings", "documents", "metadatas"],
        )
    except Exception as exc:
        report.fail("records", "could not read stored records: {}".format(exc))
        return False
    if not isinstance(result, dict):
        report.fail("records", "ChromaDB returned an unexpected result shape.")
        return False

    ids = [clean_ws(value) for value in (result.get("ids") or [])]
    stored_embeddings = result.get("embeddings")
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    if stored_embeddings is None:
        stored_embeddings = [None] * len(ids)
    if not (len(ids) == len(stored_embeddings) == len(documents) == len(metadatas)):
        report.fail("records", "ChromaDB returned mismatched ID/vector/document/metadata lists.")
        return False

    by_id: Dict[str, Dict[str, Any]] = {}
    for index, chunk_id in enumerate(ids):
        by_id[chunk_id] = {
            "embedding": stored_embeddings[index],
            "document": documents[index],
            "metadata": metadatas[index],
        }

    dimension_issues: List[str] = []
    vector_issues: List[str] = []
    document_issues: List[str] = []
    metadata_issues: List[str] = []
    optional_issues: List[str] = []
    max_difference = 0.0
    stored_sources: Dict[str, int] = {}

    for row, (chunk, record, chunk_id) in enumerate(zip(chunks, records, expected_ids)):
        entry = by_id.get(chunk_id)
        if not entry:
            continue
        embedding = entry["embedding"]
        if embedding is None:
            dimension_issues.append("{} has no embedding".format(chunk_id))
        else:
            try:
                array = np.asarray(embedding, dtype=np.float32)
            except (TypeError, ValueError):
                array = np.asarray([], dtype=np.float32)
            if array.shape != (EXPECTED_DIMENSION,):
                dimension_issues.append("{} has dimension {}".format(chunk_id, array.shape))
            else:
                difference = float(np.max(np.abs(array - vectors[row])))
                max_difference = max(max_difference, difference)
                if difference > VECTOR_TOLERANCE:
                    vector_issues.append("{} diff={:.8f}".format(chunk_id, difference))

        expected_document = clean_ws(chunk["retrieval_text"])
        if entry["document"] != expected_document:
            document_issues.append(chunk_id)

        metadata = entry["metadata"]
        if not isinstance(metadata, dict):
            metadata_issues.append("{} has no metadata".format(chunk_id))
            continue
        required_fields = (
            ("chunk_id", chunk_id),
            ("source_id", clean_ws(chunk["source_id"])),
            ("source_url", clean_ws(chunk["source_url"])),
            ("scheme_name", clean_ws(chunk["scheme_name"])),
            ("section_heading", clean_ws(chunk["section_heading"])),
            ("source_timestamp", clean_ws(record["source_timestamp"])),
            ("retrieved_at_utc", clean_ws(chunk["retrieved_at_utc"])),
            ("retrieval_text_sha256", clean_ws(record["retrieval_text_sha256"])),
            ("embedding_model", settings["model_name"]),
        )
        for key, expected_value in required_fields:
            if metadata.get(key) != expected_value:
                metadata_issues.append("{} {} mismatch".format(chunk_id, key))
        source_id = clean_ws(metadata.get("source_id"))
        if source_id:
            stored_sources[source_id] = stored_sources.get(source_id, 0) + 1

        optional_fields = (
            ("section", chunk.get("section")),
            ("section_number", chunk.get("section_number")),
            ("scraped_at_utc", chunk.get("scraped_at_utc")),
            ("original_document_id", chunk.get("original_document_id")),
            ("chunk_index", chunk.get("chunk_index")),
            ("content_hash", chunk.get("content_hash")),
        )
        for key, raw_value in optional_fields:
            expected_value = scalar_metadata(raw_value)
            if expected_value is not None and metadata.get(key) != expected_value:
                optional_issues.append("{} {} mismatch".format(chunk_id, key))

    if dimension_issues:
        report.fail("embeddings", "{} stored embedding(s) have wrong dimensions: {}.".format(
            len(dimension_issues), ", ".join(dimension_issues[:5])
        ))
    else:
        report.ok("embeddings", "all {} stored embeddings have {} dimensions.".format(len(expected_ids), EXPECTED_DIMENSION))

    if vector_issues:
        report.fail("embeddings", "{} vector(s) differ from vectors.npy: {}.".format(
            len(vector_issues), ", ".join(vector_issues[:5])
        ))
    else:
        report.ok("embeddings", "all stored vectors match vectors.npy (max diff {:.8f}, tolerance {:.8f}).".format(
            max_difference, VECTOR_TOLERANCE
        ))

    if document_issues:
        report.fail("documents", "{} stored document(s) do not match retrieval_text: {}.".format(
            len(document_issues), ", ".join(document_issues[:5])
        ))
    else:
        report.ok("documents", "all stored documents match their chunk retrieval_text exactly.")

    if metadata_issues:
        report.fail("metadata", "{} stored record(s) have wrong required metadata: {}.".format(
            len(metadata_issues), ", ".join(metadata_issues[:5])
        ))
    else:
        report.ok("metadata", "source URLs, schemes, headings and timestamps match the original chunks.")

    expected_sources = {item["id"] for item in APPROVED_SOURCES}
    if set(stored_sources) != expected_sources:
        report.fail(
            "sources",
            "stored source IDs are {}, expected S1..S5.".format(sorted(stored_sources)),
        )
    else:
        report.ok("sources", "records cover all five approved source documents: {}.".format(
            ", ".join(sorted(stored_sources))
        ))

    if optional_issues:
        report.warn("metadata", "{} optional metadata value(s) differ: {}.".format(
            len(optional_issues), ", ".join(optional_issues[:5])
        ))
    return not (dimension_issues or vector_issues or document_issues or metadata_issues or (set(stored_sources) != expected_sources))


def check_reopen(
    paths: Dict[str, Path], vector_db: Dict[str, Any], actual_ids: Sequence[str], report: Report
) -> bool:
    try:
        import chromadb
    except ImportError:
        report.fail("reopen", "chromadb is not installed.")
        return False
    try:
        second_client = chromadb.PersistentClient(path=str(paths["persist_directory"]))
    except Exception as exc:
        report.fail("reopen", "could not open the database a second time: {}".format(exc))
        return False
    second = get_collection(second_client, vector_db["collection_name"], report, "reopen")
    if second is None:
        return False
    try:
        second_ids = raw_ids(second)
        second_count = int(second.count())
    except Exception as exc:
        report.fail("reopen", "could not read the reopened collection: {}".format(exc))
        return False
    if second_ids is None:
        report.fail("reopen", "reopened collection did not return IDs.")
        return False
    if second_count != len(actual_ids) or set(second_ids) != set(actual_ids):
        report.fail("reopen", "reopened collection has different count or IDs.")
        return False
    report.ok("reopen", "collection reopened from disk with the same {} records.".format(second_count))
    return True


def check_smoke_query(collection: Any, vectors: np.ndarray, expected_ids: Sequence[str], report: Report) -> bool:
    try:
        result = collection.query(
            query_embeddings=[vectors[0].tolist()],
            n_results=1,
            include=["distances"],
        )
    except Exception as exc:
        report.fail("smoke", "nearest-neighbor query failed: {}".format(exc))
        return False
    ids = result.get("ids") if isinstance(result, dict) else None
    if not ids or not ids[0]:
        report.fail("smoke", "query returned no IDs.")
        return False
    top_id = clean_ws(ids[0][0])
    if top_id != expected_ids[0]:
        report.fail("smoke", "saved vector for {} returned {!r} as nearest neighbor.".format(expected_ids[0], top_id))
        return False
    report.ok("smoke", "saved vector for {} returned its own record.".format(top_id))
    distances = result.get("distances") if isinstance(result, dict) else None
    if distances and distances[0]:
        try:
            distance = abs(float(distances[0][0]))
        except (TypeError, ValueError):
            report.warn("smoke", "distance was not numeric; ID check still passed.")
            return True
        if distance <= 1e-3:
            report.ok("smoke", "self-distance is {:.8f} (close to zero).".format(distance))
        else:
            report.warn("smoke", "self-distance is {:.8f}, larger than expected.".format(distance))
    return True


def main() -> int:
    print("Phase 6 — ChromaDB verification")
    print("=" * 58)
    report = Report()

    try:
        settings, vector_db, paths, hashes = load_config(report)
        if not (settings and vector_db and paths and hashes):
            report.summary()
            return 1

        chunks_hash = sha256_text(read_text(paths["chunks_path"])) if paths["chunks_path"].exists() else ""
        metadata_hash = sha256_text(read_text(paths["metadata_path"])) if paths["metadata_path"].exists() else ""
        vectors_hash = sha256_file(paths["vectors_path"]) if paths["vectors_path"].exists() else ""

        chunks = load_chunks(paths["chunks_path"], report)
        records = load_metadata(paths["metadata_path"], report)
        vectors = load_vectors(paths["vectors_path"], report, len(chunks) if chunks else None)
        chunk_manifest = validate_chunk_manifest(paths["chunk_manifest_path"], chunks or [], report)
        embedding_manifest = read_json(paths["embedding_manifest_path"], "embedding_manifest", report)
        chroma_manifest = read_json(paths["chroma_manifest_path"], "chroma_manifest", report)

        if not (chunks and records and vectors is not None and chunk_manifest):
            report.summary()
            return 1
        if not validate_alignment(chunks, records, vectors, report):
            report.summary()
            return 1
        if not validate_embedding_manifest(
            embedding_manifest,
            settings,
            paths,
            hashes,
            chunks,
            records,
            vectors,
            chunks_hash,
            metadata_hash,
            vectors_hash,
            report,
        ):
            report.summary()
            return 1

        try:
            import chromadb
        except ImportError:
            report.fail("chromadb", "chromadb is not installed. Run: python -m pip install -r requirements.txt")
            report.summary()
            return 1

        if not paths["persist_directory"].exists():
            report.fail("collection", "storage directory {} is missing. Run python src/index.py first.".format(relative_path(paths["persist_directory"])))
            report.summary()
            return 1

        client = chromadb.PersistentClient(path=str(paths["persist_directory"]))
        collection = get_collection(client, vector_db["collection_name"], report, "collection")
        if collection is None:
            report.summary()
            return 1

        expected_ids = [clean_ws(chunk["chunk_id"]) for chunk in chunks]
        if not check_collection_identity(
            collection, settings, vector_db, embedding_manifest, chunks_hash, len(chunks), report
        ):
            report.summary()
            return 1

        try:
            actual_count = int(collection.count())
        except Exception as exc:
            report.fail("collection", "could not read collection count: {}".format(exc))
            report.summary()
            return 1
        actual_ids = raw_ids(collection)
        if actual_ids is None:
            report.fail("collection", "could not read stored IDs.")
            report.summary()
            return 1

        if actual_count == vectors.shape[0]:
            report.ok("count", "Chroma record count {} equals validated embedding count.".format(actual_count))
        else:
            report.fail("count", "Chroma count is {}, expected {}.".format(actual_count, vectors.shape[0]))
        if len(actual_ids) == actual_count:
            report.ok("ids", "Chroma returned {} record IDs.".format(len(actual_ids)))
        else:
            report.fail("ids", "Chroma returned {} IDs but count is {}.".format(len(actual_ids), actual_count))
        if len(actual_ids) == len(set(actual_ids)):
            report.ok("ids", "Chroma record IDs are unique.")
        else:
            report.fail("ids", "Chroma returned duplicate record IDs.")

        missing = sorted(set(expected_ids) - set(actual_ids))
        unexpected = sorted(set(actual_ids) - set(expected_ids))
        if missing:
            report.fail("ids", "{} expected chunk ID(s) are missing: {}.".format(len(missing), ", ".join(missing[:10])))
        else:
            report.ok("ids", "every expected chunk ID is present in ChromaDB.")
        if unexpected:
            report.fail("ids", "{} unexpected/stale ID(s) found: {}.".format(len(unexpected), ", ".join(unexpected[:10])))
        else:
            report.ok("ids", "Chroma contains no unexpected IDs.")

        records_ok = check_stored_records(collection, chunks, records, vectors, settings, report)
        manifest_ok = validate_chroma_manifest(
            chroma_manifest,
            settings,
            vector_db,
            embedding_manifest,
            expected_ids,
            actual_count,
            actual_ids,
            vectors_hash,
            metadata_hash,
            report,
        )
        reopen_ok = check_reopen(paths, vector_db, actual_ids, report)
        smoke_ok = check_smoke_query(collection, vectors, expected_ids, report)

        print("\nCollection: {}".format(vector_db["collection_name"]))
        print("Expected records: {}".format(len(expected_ids)))
        print("Stored records:   {}".format(actual_count))
        if hasattr(collection, "metadata") and isinstance(collection.metadata, dict):
            print("Model metadata:   {}".format(collection.metadata.get("embedding_model")))
        if records_ok and manifest_ok and reopen_ok and smoke_ok and report.failed == 0:
            report.summary()
            return 0
        report.summary()
        return 1

    except KeyboardInterrupt:
        print("\nERROR: interrupted by user.")
        report.summary()
        return 130
    except Exception as exc:
        report.fail("unexpected", "unexpected failure: {}".format(exc))
        report.summary()
        return 1


if __name__ == "__main__":
    sys.exit(main())
