#!/usr/bin/env python3
"""Phase 5 embedding verifier for the HDFC Mutual Fund Facts Assistant.

This script is read-only. It checks the Phase 5 artifacts against the
Phase 4-validated chunks and config.yaml. It does NOT import or trust
``src/embed.py``, does NOT use ChromaDB, Groq, or any LLM API.

WHAT IT CHECKS
--------------
1. config.yaml has exactly five approved sources and a valid embedding section.
2. Vector count equals the number of unique validated chunk IDs.
3. Every vector is exactly 384 dimensions and float32.
4. No NaN or infinite values exist.
5. Normalized vectors have L2 magnitude approximately 1.
6. Metadata IDs match all chunk IDs exactly, in order, with no extras.
7. Metadata preserves source URL, scheme name, section heading and timestamp.
8. Manifest model, normalization, counts, checksums and config are consistent.

Optional educational demo
-------------------------
    python src/verify_embeddings.py --demo

That embeds one local test question with the SAME model and prints the closest
chunk IDs using plain NumPy. It is not retrieval and does not touch ChromaDB.

RUN
---
    cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
    source .venv/bin/activate
    python src/verify_embeddings.py
"""

import argparse
import hashlib
import json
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

REQUIRED_CHUNK_KEYS = (
    "chunk_id",
    "source_id",
    "scheme_name",
    "section_heading",
    "source_url",
    "retrieved_at_utc",
    "scraped_at_utc",
    "retrieval_text",
    "chunk_index",
)

REQUIRED_METADATA_KEYS = (
    "array_row_index",
    "chunk_id",
    "source_id",
    "scheme_name",
    "section_heading",
    "source_url",
    "source_timestamp",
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
            print("RESULT: FAIL — do not use these embeddings in Phase 6.")
        else:
            print("RESULT: PASS — embeddings are aligned to validated chunks.")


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


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def read_json(path: Path, label: str, report: Report) -> Any:
    if not path.exists():
        report.fail(label, "missing file: {}".format(path.relative_to(PROJECT_ROOT)))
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
    return path.resolve().relative_to(PROJECT_ROOT).as_posix()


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


def load_config(
    report: Report,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Path]], Optional[Tuple[str, ...]]]:
    if not CONFIG_PATH.exists():
        report.fail("config", "config.yaml is missing.")
        return None, None, None
    try:
        raw_text = read_text(CONFIG_PATH)
        raw = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as exc:
        report.fail("config", "config.yaml could not be read: {}".format(exc))
        return None, None, None
    if not isinstance(raw, dict):
        report.fail("config", "config.yaml is not a mapping.")
        return None, None, None

    allowed = {"sources", "scraping", "chunking", "embedding", "vector_db", "retrieval"}
    unknown = set(raw.keys()) - allowed
    if unknown:
        report.fail("config", "Unknown top-level keys: {}.".format(", ".join(sorted(unknown))))

    sources_ok = validate_sources(raw, report)
    chunking = raw.get("chunking")
    if not isinstance(chunking, dict):
        report.fail("config", "config.yaml has no 'chunking' mapping.")
        return None, None, None

    settings = raw.get("embedding")
    if not isinstance(settings, dict):
        report.fail("config", "config.yaml has no 'embedding' mapping.")
        return None, None, None

    missing = [key for key in REQUIRED_EMBED_KEYS if key not in settings]
    if missing:
        report.fail("config", "embedding config is missing: {}.".format(", ".join(missing)))
        return None, None, None

    normalised = dict(settings)
    for key in ("batch_size", "expected_dimension", "preview_values", "demo_top_k"):
        try:
            normalised[key] = int(settings[key])
        except (TypeError, ValueError):
            report.fail("config", "embedding.{} must be an integer.".format(key))
    for key in ("normalize", "check_max_sequence_length", "write_preview"):
        if not isinstance(settings[key], bool):
            report.fail("config", "embedding.{} must be true or false.".format(key))

    if normalised.get("batch_size", 0) <= 0:
        report.fail("config", "embedding.batch_size must be greater than 0.")
    if normalised.get("preview_values", 0) <= 0:
        report.fail("config", "embedding.preview_values must be greater than 0.")
    if normalised.get("demo_top_k", 0) <= 0:
        report.fail("config", "embedding.demo_top_k must be greater than 0.")
    if normalised.get("expected_dimension") != EXPECTED_DIMENSION:
        report.fail("config", "embedding.expected_dimension must be {}.".format(EXPECTED_DIMENSION))
    if normalised.get("normalize") is not True:
        report.fail("config", "embedding.normalize must be true.")
    if normalised.get("check_max_sequence_length") is not True:
        report.fail("config", "embedding.check_max_sequence_length must be true.")
    if clean_ws(settings.get("model_name")) != APPROVED_MODEL_NAME:
        report.fail("config", "embedding.model_name must be {!r}.".format(APPROVED_MODEL_NAME))
    if clean_ws(settings.get("embedding_field")) != "retrieval_text":
        report.fail("config", "embedding.embedding_field must be 'retrieval_text'.")
    if clean_ws(settings.get("device")).lower() not in SUPPORTED_DEVICES:
        report.fail("config", "embedding.device must be one of: {}.".format(", ".join(SUPPORTED_DEVICES)))
    if not clean_ws(settings.get("demo_question")):
        report.fail("config", "embedding.demo_question must not be empty.")
    if not clean_ws(settings.get("embedder_version")):
        report.fail("config", "embedding.embedder_version must not be empty.")

    normalised["model_name"] = clean_ws(settings.get("model_name"))
    normalised["embedding_field"] = clean_ws(settings.get("embedding_field"))
    normalised["device"] = clean_ws(settings.get("device")).lower()
    normalised["demo_question"] = clean_ws(settings.get("demo_question"))
    normalised["embedder_version"] = clean_ws(settings.get("embedder_version"))

    path_keys = (
        "chunks_path",
        "chunk_manifest_path",
        "output_dir",
        "vectors_path",
        "metadata_path",
        "manifest_path",
        "preview_path",
    )
    paths: Dict[str, Path] = {}
    for key in path_keys:
        resolved = resolve_project_path(settings.get(key), "embedding.{}".format(key), report)
        if resolved is None:
            return None, None, None
        paths[key] = resolved

    expected_chunks = resolve_project_path(chunking.get("chunks_path"), "chunking.chunks_path", report)
    expected_manifest = resolve_project_path(
        chunking.get("chunk_manifest_path"), "chunking.chunk_manifest_path", report
    )
    if expected_chunks and paths["chunks_path"] != expected_chunks:
        report.fail("config", "embedding.chunks_path must equal chunking.chunks_path.")
    if expected_manifest and paths["chunk_manifest_path"] != expected_manifest:
        report.fail("config", "embedding.chunk_manifest_path must equal chunking.chunk_manifest_path.")

    if not sources_ok:
        return None, None, None
    report.ok("config", "five approved sources and embedding settings are valid.")

    # Phase 6 appends a `vector_db:` block to config.yaml after Phase 5 has
    # already written the embedding manifest. Accept the exact original bytes
    # too, but still compare every Phase 5 setting field-by-field above.
    full_hash = sha256_text(raw_text)
    marker = "\nvector_db:\n"
    legacy_text = raw_text.split(marker, 1)[0] if marker in raw_text else raw_text
    legacy_hash = sha256_text(legacy_text)
    return normalised, paths, (full_hash, legacy_hash)


def load_chunks(path: Path, report: Report) -> Optional[List[Dict[str, Any]]]:
    if not path.exists():
        report.fail("chunks", "data/chunks/chunks.jsonl is missing. Run python src/chunk.py first.")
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

        for key in REQUIRED_CHUNK_KEYS:
            if key not in row or (key != "chunk_index" and not clean_ws(row.get(key))):
                report.fail("chunks", "line {} lacks {}.".format(line_number, key))
                valid = False

        chunk_id = clean_ws(row.get("chunk_id"))
        if chunk_id in seen_ids:
            report.fail("chunks", "duplicate chunk_id {}.".format(chunk_id))
            valid = False
        seen_ids.add(chunk_id)

        source_id = clean_ws(row.get("source_id"))
        approved = approved_by_id.get(source_id)
        if approved:
            if clean_ws(row.get("source_url")) != approved["url"]:
                report.fail(chunk_id, "source_url is not the approved URL for {}.".format(source_id))
                valid = False
            if clean_ws(row.get("scheme_name")) != approved["scheme_name"]:
                report.fail(chunk_id, "scheme_name does not match {}.".format(source_id))
                valid = False
        else:
            report.fail(chunk_id, "unapproved source_id {!r}.".format(source_id))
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


def load_vectors(path: Path, report: Report, expected_count: Optional[int]) -> Optional[np.ndarray]:
    if not path.exists():
        report.fail("vectors", "data/embeddings/vectors.npy is missing. Run python src/embed.py first.")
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
            "vector count {} does not match {} unique chunk IDs.".format(vectors.shape[0], expected_count),
        )
        return None
    if str(vectors.dtype) != "float32":
        report.fail("vectors", "dtype is {}, expected float32.".format(vectors.dtype))
        return None
    if not np.isfinite(vectors).all():
        report.fail("vectors", "NaN or infinite values found.")
        return None

    norms = np.linalg.norm(vectors, axis=1)
    minimum, maximum = float(norms.min()), float(norms.max())
    if not np.allclose(norms, 1.0, atol=1e-5):
        report.fail("vectors", "L2 norms are not ~1: {:.8f} to {:.8f}.".format(minimum, maximum))
        return None

    report.ok(
        "vectors",
        "shape {}, float32, finite, L2 {:.8f}–{:.8f}.".format(vectors.shape, minimum, maximum),
    )
    return vectors


def load_metadata(path: Path, report: Report) -> Optional[List[Dict[str, Any]]]:
    if not path.exists():
        report.fail("metadata", "data/embeddings/embedding_metadata.jsonl is missing.")
        return None
    try:
        text = read_text(path)
    except OSError as exc:
        report.fail("metadata", "could not read metadata file: {}".format(exc))
        return None

    records: List[Dict[str, Any]] = []
    valid = True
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
        for key in REQUIRED_METADATA_KEYS:
            if key not in row or (key != "array_row_index" and not clean_ws(row.get(key))):
                report.fail("metadata", "line {} lacks {}.".format(line_number, key))
                valid = False
        if row.get("array_row_index") != len(records):
            report.fail("metadata", "line {} has wrong array_row_index.".format(line_number))
            valid = False
        records.append(row)

    if not records:
        report.fail("metadata", "embedding_metadata.jsonl is empty.")
        return None
    if not valid:
        return None
    report.ok("metadata", "{} records loaded with complete required fields.".format(len(records)))
    return records


def check_metadata_alignment(
    chunks: Sequence[Dict[str, Any]], records: Sequence[Dict[str, Any]], report: Report
) -> None:
    if len(records) != len(chunks):
        report.fail("metadata", "record count {} does not match chunk count {}.".format(len(records), len(chunks)))
        return

    approved_by_id = {item["id"]: item for item in APPROVED_SOURCES}
    valid = True
    for index, (chunk, record) in enumerate(zip(chunks, records)):
        chunk_id = clean_ws(chunk.get("chunk_id"))
        if clean_ws(record.get("chunk_id")) != chunk_id:
            report.fail("metadata", "row {} maps to {}, expected {}.".format(index, record.get("chunk_id"), chunk_id))
            valid = False
        if record.get("array_row_index") != index:
            report.fail("metadata", "row {} has array_row_index {}.".format(index, record.get("array_row_index")))
            valid = False

        approved = approved_by_id.get(clean_ws(chunk.get("source_id")))
        comparisons = (
            ("source_id", "source_id"),
            ("scheme_name", "scheme_name"),
            ("section_heading", "section_heading"),
            ("source_url", "source_url"),
            ("source_timestamp", "retrieved_at_utc"),
        )
        for metadata_key, chunk_key in comparisons:
            if clean_ws(record.get(metadata_key)) != clean_ws(chunk.get(chunk_key)):
                report.fail(chunk_id, "metadata {} no longer matches the chunk.".format(metadata_key))
                valid = False

        if approved and clean_ws(record.get("source_url")) != approved["url"]:
            report.fail(chunk_id, "metadata source_url is not approved.")
            valid = False
        if approved and clean_ws(record.get("scheme_name")) != approved["scheme_name"]:
            report.fail(chunk_id, "metadata scheme_name does not match the approved identity.")
            valid = False

        expected_hash = "sha256:" + sha256_text(clean_ws(chunk.get("retrieval_text")))
        if record.get("retrieval_text_sha256") and clean_ws(record.get("retrieval_text_sha256")) != expected_hash:
            report.fail(chunk_id, "metadata retrieval text checksum does not match the chunk.")
            valid = False

    if valid:
        report.ok("metadata", "IDs, row order, URLs, schemes, sections and timestamps all match chunks.")


def check_manifest(
    manifest: Optional[Dict[str, Any]],
    settings: Dict[str, Any],
    paths: Dict[str, Path],
    config_hashes: Tuple[str, ...],
    chunks: Sequence[Dict[str, Any]],
    vectors: np.ndarray,
    records: Sequence[Dict[str, Any]],
    report: Report,
) -> None:
    if manifest is None:
        return
    valid = True

    def require(condition: bool, message: str) -> None:
        nonlocal valid
        if not condition:
            report.fail("manifest", message)
            valid = False

    require(manifest.get("model_name") == settings["model_name"], "model_name does not match config.yaml.")
    require(manifest.get("model_name") == APPROVED_MODEL_NAME, "model_name is not the approved model.")
    require(manifest.get("normalization") is True, "normalization must be true.")
    require(manifest.get("normalize_embeddings") is True, "normalize_embeddings must be true.")
    require(manifest.get("vector_count") == vectors.shape[0], "vector_count does not match vectors.npy.")
    require(manifest.get("vector_count") == len(chunks), "vector_count does not match chunk count.")
    require(manifest.get("dimension") == EXPECTED_DIMENSION, "dimension is not 384.")
    require(manifest.get("dtype") == str(vectors.dtype), "dtype does not match vectors.npy.")
    accepted_config_hashes = {"sha256:" + value for value in config_hashes}
    require(
        manifest.get("config_sha256") in accepted_config_hashes,
        "config_sha256 does not match config.yaml.",
    )
    require(manifest.get("chunk_file") == relative_path(paths["chunks_path"]), "chunk_file path is wrong.")
    require(manifest.get("vectors_file") == relative_path(paths["vectors_path"]), "vectors_file path is wrong.")
    require(manifest.get("metadata_file") == relative_path(paths["metadata_path"]), "metadata_file path is wrong.")
    require(manifest.get("embedding_field") == settings["embedding_field"], "embedding_field does not match config.")
    require(manifest.get("check_max_sequence_length") is True, "max-length checking was not recorded.")
    require(manifest.get("oversized_inputs") == 0, "manifest records oversized inputs.")
    require(bool(clean_ws(manifest.get("created_at_utc"))), "created_at_utc is missing.")
    require(bool(clean_ws(manifest.get("embedder_version"))), "embedder_version is missing.")
    require(manifest.get("device_requested") in SUPPORTED_DEVICES, "device_requested is invalid.")
    require(
        isinstance(manifest.get("batch_size"), int) and manifest["batch_size"] == settings["batch_size"],
        "batch_size does not match config.yaml.",
    )
    max_sequence = manifest.get("tokenizer_max_sequence_length")
    longest_input = manifest.get("tokenizer_longest_input_tokens")
    require(
        isinstance(max_sequence, int) and max_sequence > 0,
        "tokenizer_max_sequence_length is missing or invalid.",
    )
    require(
        isinstance(longest_input, int) and isinstance(max_sequence, int) and longest_input <= max_sequence,
        "manifest records a tokenized input longer than the model limit.",
    )
    require(manifest.get("source_ids") == [item["id"] for item in APPROVED_SOURCES], "source_ids must be S1..S5.")

    counts: Dict[str, int] = {}
    for chunk in chunks:
        source_id = clean_ws(chunk.get("source_id"))
        counts[source_id] = counts.get(source_id, 0) + 1
    require(manifest.get("chunks_by_source") == counts, "chunks_by_source does not match chunks.jsonl.")

    expected_hashes = (
        ("chunks_sha256", paths["chunks_path"]),
        ("vectors_sha256", paths["vectors_path"]),
        ("metadata_sha256", paths["metadata_path"]),
        ("chunk_manifest_sha256", paths["chunk_manifest_path"]),
    )
    for key, path in expected_hashes:
        if not path.exists():
            require(False, "{} cannot be checked because its file is missing.".format(key))
            continue
        require(manifest.get(key) == "sha256:" + sha256_file(path), "{} does not match the file.".format(key))

    require(len(records) == vectors.shape[0], "metadata record count does not match vector rows.")
    if valid:
        report.ok("manifest", "model, counts, normalization, checksums and config are consistent.")


def run_similarity_demo(
    settings: Optional[Dict[str, Any]],
    vectors: Optional[np.ndarray],
    records: Optional[List[Dict[str, Any]]],
    report: Report,
    enabled: bool,
    question_override: Optional[str],
) -> None:
    if not enabled:
        print("Similarity demo: skipped (add --demo to run it; no ChromaDB or Groq is used).")
        return
    if settings is None or vectors is None or records is None:
        report.warn("demo", "cannot run because Phase 5 artifacts did not validate.")
        return

    question = clean_ws(question_override) or settings["demo_question"]
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        report.warn("demo", "sentence-transformers is not installed; demo skipped.")
        return

    device: Optional[str] = None if settings["device"] == "auto" else settings["device"]
    try:
        model = SentenceTransformer(settings["model_name"], device=device)
        query_vector = model.encode(
            [question],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
    except Exception as exc:
        report.warn("demo", "could not embed the test question: {}".format(exc))
        return

    query_vector = np.asarray(query_vector, dtype=np.float32)
    if query_vector.shape != (1, EXPECTED_DIMENSION):
        report.warn("demo", "unexpected question vector shape {}.".format(query_vector.shape))
        return

    scores = vectors @ query_vector[0]
    top_k = min(settings["demo_top_k"], len(vectors))
    indices = np.argsort(-scores)[:top_k]

    print("\nOptional local similarity demo")
    print("-" * 58)
    print("Question: {}".format(question))
    print("This is plain NumPy similarity, not retrieval and not an answer.")
    for rank, index in enumerate(indices, start=1):
        record = records[index]
        print(
            "  {}. score={:.4f} | {} | {} | {}".format(
                rank,
                float(scores[index]),
                record["chunk_id"],
                record["scheme_name"],
                record["section_heading"],
            )
        )
    report.ok("demo", "{} closest chunks shown from locally generated vectors.".format(top_k))


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 5 embedding artifacts.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="show a local NumPy cosine-similarity example (no ChromaDB or Groq)",
    )
    parser.add_argument(
        "--question",
        default=None,
        help="optional question for --demo; defaults to embedding.demo_question in config.yaml",
    )
    args = parser.parse_args()

    print("Phase 5 — embedding verification")
    print("=" * 58)
    report = Report()

    settings, paths, config_hashes = load_config(report)
    chunks: List[Dict[str, Any]] = []
    vectors: Optional[np.ndarray] = None
    records: Optional[List[Dict[str, Any]]] = None
    manifest: Optional[Dict[str, Any]] = None

    if paths:
        chunks = load_chunks(paths["chunks_path"], report) or []
        vectors = load_vectors(paths["vectors_path"], report, len(chunks) if chunks else None)
        records = load_metadata(paths["metadata_path"], report)
        manifest = read_json(paths["manifest_path"], "manifest", report)

    if chunks and records:
        check_metadata_alignment(chunks, records, report)
    if settings and paths and chunks and vectors is not None and records and config_hashes:
        check_manifest(manifest, settings, paths, config_hashes, chunks, vectors, records, report)

    run_similarity_demo(settings, vectors, records, report, args.demo, args.question)

    print("\nVectors checked: {}".format(vectors.shape[0] if vectors is not None else 0))
    print("Chunk IDs checked: {}".format(len(chunks)))
    print("Metadata records checked: {}".format(len(records) if records else 0))
    report.summary()
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
