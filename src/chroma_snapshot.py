#!/usr/bin/env python3
"""Portable, version-controlled snapshot of the 27 validated Chroma records.

Why this exists
---------------
Render Free has an ephemeral filesystem and no persistent Chroma database. This
module exports the already-verified local records into small text files that
can be committed to GitHub. At API startup, the hosted app restores that
snapshot into a fresh local ChromaDB only when no populated collection exists.

Safety rules
------------
* Export reads the existing local ChromaDB; it never re-embeds or scrapes.
* Export writes only IDs, retrieval text, metadata and precomputed vectors.
* No raw HTML, .env values, user questions, chat history or personal data.
* Bootstrap never overwrites a populated collection. It verifies an existing
  one and leaves it untouched, or restores only an absent/empty collection.
* Original local data/chroma/ is never reset or deleted.

Files
-----
* data/snapshot/chroma_v1_manifest.json  - identity, counts and checksums
* data/snapshot/chroma_v1_records.jsonl  - 27 inspectable JSON lines

CLI
---
    python src/chroma_snapshot.py export
    python src/chroma_snapshot.py verify
    python src/chroma_snapshot.py bootstrap-check
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
for _path in (str(SRC_DIR), str(PROJECT_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import retrieve  # noqa: E402  (path is prepared above)

SNAPSHOT_VERSION = 1
SNAPSHOT_DIR = PROJECT_ROOT / "data" / "snapshot"
MANIFEST_PATH = SNAPSHOT_DIR / "chroma_v1_manifest.json"
RECORDS_PATH = SNAPSHOT_DIR / "chroma_v1_records.jsonl"
EXPECTED_COUNT = 27
VECTOR_DTYPE = "<f4"
VECTOR_TOLERANCE = 1e-6
NORM_TOLERANCE = 1e-3

REQUIRED_METADATA = (
    "chunk_id",
    "source_id",
    "source_url",
    "scheme_name",
    "section_heading",
    "source_timestamp",
    "embedding_model",
)

SECRET_MARKERS = (
    "GROQ_API_KEY",
    "CHROMA_API_KEY",
    "sk-",
    "replace_me",
)


class SnapshotError(Exception):
    """A clear failure that stops export, verification or restore."""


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


def sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def encode_vector(vector: np.ndarray) -> Tuple[str, str]:
    raw = np.asarray(vector, dtype=VECTOR_DTYPE).tobytes()
    return base64.b64encode(raw).decode("ascii"), sha256_bytes(raw)


def decode_vector(encoded: str) -> np.ndarray:
    try:
        raw = base64.b64decode(encoded, validate=True)
    except Exception as exc:
        raise SnapshotError("A vector is not valid base64.") from exc
    vector = np.frombuffer(raw, dtype=VECTOR_DTYPE)
    if vector.shape != (retrieve.EXPECTED_DIMENSION,):
        raise SnapshotError(
            "A vector has dimension {}; expected {}.".format(
                vector.shape[0], retrieve.EXPECTED_DIMENSION
            )
        )
    if not np.isfinite(vector).all():
        raise SnapshotError("A vector contains NaN or infinite values.")
    return np.asarray(vector, dtype=np.float32)


def approved_urls(config: Dict[str, Any]) -> set:
    return {item["url"] for item in config["sources"].values()}


def metadata_privacy_text(metadata: Dict[str, Any]) -> str:
    """Only scan human-facing fields; SHA hashes are not personal data."""
    safe_keys = (
        "chunk_id",
        "source_id",
        "source_url",
        "scheme_name",
        "section",
        "section_heading",
        "source_timestamp",
        "retrieved_at_utc",
        "scraped_at_utc",
        "embedding_model",
        "original_document_id",
    )
    return " ".join(
        str(metadata[key]) for key in safe_keys if metadata.get(key) is not None
    )


def privacy_scan(text: str, label: str) -> None:
    """Refuse to export obvious secret markers or personal-data patterns."""
    upper = text.upper()
    for marker in SECRET_MARKERS:
        if marker.upper() in upper:
            raise SnapshotError("{} contains a secret marker; export stopped.".format(label))
    for name, pattern in retrieve.PII_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            raise SnapshotError(
                "{} contains a possible personal-data pattern ({}).".format(label, name)
            )


def read_local_records(config: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Read the 27 records from local ChromaDB, preserving stored vectors."""
    if int(config["chroma_manifest"].get("expected_count", -1)) != EXPECTED_COUNT:
        raise SnapshotError("The saved manifest does not expect exactly 27 records.")

    client = retrieve.create_chroma_client(config, mode="local")
    collection = retrieve.get_existing_collection(client, config["retrieval"]["collection_name"])
    retrieve.check_collection(collection, config)

    raw = collection.get(include=["documents", "metadatas", "embeddings"])
    ids = list(raw.get("ids") or [])
    documents = list(raw.get("documents") or [])
    metadatas = list(raw.get("metadatas") or [])
    expected_ids = list(config["chroma_manifest"].get("expected_ids") or [])

    if len(ids) != EXPECTED_COUNT or sorted(ids) != sorted(expected_ids):
        raise SnapshotError("Local ChromaDB IDs do not match the validated manifest.")
    if len(documents) != EXPECTED_COUNT or len(metadatas) != EXPECTED_COUNT:
        raise SnapshotError("Local documents/metadatas are misaligned.")
    try:
        vectors = np.asarray(raw.get("embeddings"), dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise SnapshotError("Local vectors could not be read.") from exc
    if vectors.shape != (EXPECTED_COUNT, retrieve.EXPECTED_DIMENSION):
        raise SnapshotError("Local vector shape is {}.".format(vectors.shape))

    urls = approved_urls(config)
    model = config["retrieval"]["model_name"]
    records: Dict[str, Dict[str, Any]] = {}
    for index, chunk_id in enumerate(ids):
        metadata = metadatas[index]
        if not isinstance(metadata, dict) or not isinstance(documents[index], str):
            raise SnapshotError("Record {} is incomplete.".format(index))
        for key in REQUIRED_METADATA:
            if not retrieve.clean_ws(metadata.get(key)):
                raise SnapshotError("Record {} is missing metadata {}.".format(index, key))
        if metadata.get("embedding_model") != model:
            raise SnapshotError("Record {} has the wrong embedding model.".format(index))
        if metadata.get("source_url") not in urls:
            raise SnapshotError("Record {} has an unapproved source URL.".format(index))
        privacy_scan(documents[index], "Document {}".format(index))
        privacy_scan(metadata_privacy_text(metadata), "Metadata {}".format(index))

        encoded, vector_hash = encode_vector(vectors[index])
        records[chunk_id] = {
            "id": chunk_id,
            "document": documents[index],
            "metadata": dict(metadata),
            "embedding_dtype": "float32-little-endian",
            "embedding_dimension": retrieve.EXPECTED_DIMENSION,
            "embedding_base64": encoded,
            "embedding_sha256": vector_hash,
            "embedding_preview": [round(float(value), 6) for value in vectors[index][:12]],
        }
    return records, dict(getattr(collection, "metadata") or {})


def export_snapshot(config: Dict[str, Any], quiet: bool = False) -> Dict[str, Any]:
    """Write the snapshot files. Existing snapshot files are replaced atomically-ish."""
    records, collection_metadata = read_local_records(config)
    ordered_ids = sorted(records)
    lines = [json.dumps(records[chunk_id], sort_keys=True, ensure_ascii=False) for chunk_id in ordered_ids]
    records_text = "\n".join(lines) + "\n"
    records_hash = sha256_text(records_text)

    source_counts: Dict[str, int] = {}
    for record in records.values():
        source_id = str(record["metadata"]["source_id"])
        source_counts[source_id] = source_counts.get(source_id, 0) + 1
    if sorted(source_counts) != list(retrieve.SOURCE_IDS) or len(records) != EXPECTED_COUNT:
        raise SnapshotError("Snapshot must contain exactly S1-S5 and 27 records.")

    manifest: Dict[str, Any] = {
        "snapshot_version": SNAPSHOT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "collection_name": config["retrieval"]["collection_name"],
        "collection_metadata": collection_metadata,
        "distance_metric": config["vector_db"].get("distance_metric", "cosine"),
        "embedding_model": config["retrieval"]["model_name"],
        "embedding_dimension": retrieve.EXPECTED_DIMENSION,
        "embedding_normalized": True,
        "expected_count": EXPECTED_COUNT,
        "source_ids": source_counts,
        "ids": ordered_ids,
        "records_file": "data/snapshot/chroma_v1_records.jsonl",
        "records_sha256": records_hash,
        "source_checksum": config["embedding_manifest"]["chunks_sha256"],
        "vectors_sha256": config["embedding_manifest"].get("vectors_sha256"),
        "export_note": "Precomputed local Chroma records only; no raw HTML, secrets or user questions.",
    }

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    RECORDS_PATH.write_text(records_text, encoding="utf-8")
    if not quiet:
        print("Wrote {} ({} records)".format(RECORDS_PATH.relative_to(PROJECT_ROOT), len(records)))
        print("Wrote {}".format(MANIFEST_PATH.relative_to(PROJECT_ROOT)))
        print("records_sha256: {}".format(records_hash))
    return manifest


def load_snapshot(config: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Read and fully validate the committed snapshot."""
    if not MANIFEST_PATH.exists() or not RECORDS_PATH.exists():
        raise SnapshotError("Snapshot files are missing. Run: python src/chroma_snapshot.py export")
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SnapshotError("Snapshot manifest is not valid JSON.") from exc
    records_text = RECORDS_PATH.read_text(encoding="utf-8")
    if sha256_text(records_text) != manifest.get("records_sha256"):
        raise SnapshotError("records.jsonl checksum does not match the manifest.")

    if manifest.get("snapshot_version") != SNAPSHOT_VERSION:
        raise SnapshotError("Unsupported snapshot version.")
    if manifest.get("expected_count") != EXPECTED_COUNT:
        raise SnapshotError("Snapshot count is not 27.")
    if config is not None:
        if manifest.get("collection_name") != config["retrieval"]["collection_name"]:
            raise SnapshotError("Snapshot collection name does not match config.yaml.")
        if manifest.get("embedding_model") != config["retrieval"]["model_name"]:
            raise SnapshotError("Snapshot embedding model does not match config.yaml.")
        if manifest.get("embedding_dimension") != retrieve.EXPECTED_DIMENSION:
            raise SnapshotError("Snapshot dimension is not 384.")
        if manifest.get("source_checksum") != config["embedding_manifest"]["chunks_sha256"]:
            raise SnapshotError("Snapshot source checksum does not match the saved artifacts.")
        expected_vectors = config["embedding_manifest"].get("vectors_sha256")
        if expected_vectors and manifest.get("vectors_sha256") != expected_vectors:
            raise SnapshotError("Snapshot vector checksum does not match the saved artifacts.")

    records: Dict[str, Dict[str, Any]] = {}
    for line_number, line in enumerate(records_text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SnapshotError("Snapshot line {} is not valid JSON.".format(line_number)) from exc
        chunk_id = str(record.get("id") or "")
        if not chunk_id or chunk_id in records:
            raise SnapshotError("Snapshot has a missing or duplicate ID on line {}.".format(line_number))
        records[chunk_id] = record

    ids = list(manifest.get("ids") or [])
    if len(records) != EXPECTED_COUNT or sorted(ids) != sorted(records):
        raise SnapshotError("Snapshot IDs do not match the manifest.")
    if config is not None:
        expected_ids = list(config["chroma_manifest"].get("expected_ids") or [])
        if sorted(expected_ids) != sorted(records):
            raise SnapshotError("Snapshot IDs do not match the validated local manifest.")

    source_counts: Dict[str, int] = {}
    urls = approved_urls(config) if config is not None else None
    for chunk_id, record in records.items():
        if record.get("id") != chunk_id:
            raise SnapshotError("A record ID does not match its key.")
        document = record.get("document")
        metadata = record.get("metadata")
        if not isinstance(document, str) or not document.strip() or not isinstance(metadata, dict):
            raise SnapshotError("Record {} is incomplete.".format(chunk_id))
        for key in REQUIRED_METADATA:
            if not retrieve.clean_ws(metadata.get(key)):
                raise SnapshotError("Record {} is missing metadata {}.".format(chunk_id, key))
        if metadata.get("chunk_id") != chunk_id:
            raise SnapshotError("Record {} has a mismatched chunk_id.".format(chunk_id))
        if config is not None:
            if metadata.get("embedding_model") != config["retrieval"]["model_name"]:
                raise SnapshotError("Record {} has the wrong model.".format(chunk_id))
            if urls is not None and metadata.get("source_url") not in urls:
                raise SnapshotError("Record {} has an unapproved URL.".format(chunk_id))
        privacy_scan(document, "Record {}".format(chunk_id))
        privacy_scan(metadata_privacy_text(metadata), "Record {} metadata".format(chunk_id))

        if record.get("embedding_sha256") != sha256_bytes(
            base64.b64decode(record["embedding_base64"], validate=True)
        ):
            raise SnapshotError("Record {} vector checksum failed.".format(chunk_id))
        vector = decode_vector(record["embedding_base64"])
        norm = float(np.linalg.norm(vector))
        if abs(norm - 1.0) > NORM_TOLERANCE:
            raise SnapshotError("Record {} vector is not normalized.".format(chunk_id))
        source_id = str(metadata["source_id"])
        source_counts[source_id] = source_counts.get(source_id, 0) + 1

    if sorted(source_counts) != list(retrieve.SOURCE_IDS):
        raise SnapshotError("Snapshot must include all five approved source IDs.")
    if source_counts != manifest.get("source_ids"):
        raise SnapshotError("Snapshot source counts do not match the manifest.")
    return manifest, records


def compare_collection(
    collection: Any, records: Dict[str, Dict[str, Any]], label: str, report: Report
) -> None:
    raw = collection.get(include=["documents", "metadatas", "embeddings"])
    ids = list(raw.get("ids") or [])
    if sorted(ids) != sorted(records):
        raise SnapshotError("{} IDs do not match the snapshot.".format(label))
    documents = list(raw.get("documents") or [])
    metadatas = list(raw.get("metadatas") or [])
    embeddings = raw.get("embeddings")
    max_delta = 0.0
    for index, chunk_id in enumerate(ids):
        expected = records[chunk_id]
        if documents[index] != expected["document"]:
            raise SnapshotError("{} text differs for {}.".format(label, chunk_id))
        if metadatas[index] != expected["metadata"]:
            raise SnapshotError("{} metadata differs for {}.".format(label, chunk_id))
        actual = decode_vector(base64.b64encode(
            np.asarray(embeddings[index], dtype=VECTOR_DTYPE).tobytes()
        ).decode("ascii"))
        wanted = decode_vector(expected["embedding_base64"])
        delta = float(np.max(np.abs(actual - wanted)))
        max_delta = max(max_delta, delta)
        if delta > VECTOR_TOLERANCE:
            raise SnapshotError("{} vector differs for {}.".format(label, chunk_id))
    report.ok("{} comparison".format(label), "IDs, text, metadata and vectors exact (max delta {:.2g})".format(max_delta))


def create_collection_from_snapshot(client: Any, manifest: Dict[str, Any], config: Dict[str, Any]) -> Any:
    name = manifest["collection_name"]
    metadata = dict(manifest.get("collection_metadata") or {})
    metadata.pop("hnsw:space", None)
    kwargs: Dict[str, Any] = {
        "name": name,
        "metadata": metadata,
        "embedding_function": None,
    }
    try:
        parameters = retrieve.inspect_signature_parameters(client.get_or_create_collection)
        if "configuration" in parameters:
            kwargs["configuration"] = {"hnsw": {"space": manifest["distance_metric"]}}
        elif "hnsw:space" not in kwargs["metadata"]:
            kwargs["metadata"]["hnsw:space"] = manifest["distance_metric"]
        return client.get_or_create_collection(**kwargs)
    except Exception as exc:
        raise SnapshotError("Restored collection could not be created ({}).".format(type(exc).__name__)) from exc


def bootstrap_local_chroma(config: Dict[str, Any]) -> str:
    """Ensure the local ChromaDB is ready, restoring only if it is absent/empty.

    Returns one of: ``existing_verified`` or ``restored_from_snapshot``.
    """
    manifest, records = load_snapshot(config)
    config["paths"]["persist_directory"].mkdir(parents=True, exist_ok=True)
    client = retrieve.create_chroma_client(config, mode="local")
    name = manifest["collection_name"]
    try:
        collection = retrieve.get_existing_collection(client, name)
    except Exception:
        collection = None

    if collection is not None:
        count = int(collection.count())
        if count > 0:
            if count != EXPECTED_COUNT:
                raise SnapshotError(
                    "Existing collection has {} records; refusing to overwrite it.".format(count)
                )
            retrieve.check_collection(collection, config)
            compare_collection(collection, records, "existing collection", Report())
            return "existing_verified"

    collection = create_collection_from_snapshot(client, manifest, config)
    ordered_ids = sorted(records)
    collection.upsert(
        ids=ordered_ids,
        documents=[records[chunk_id]["document"] for chunk_id in ordered_ids],
        metadatas=[records[chunk_id]["metadata"] for chunk_id in ordered_ids],
        embeddings=[decode_vector(records[chunk_id]["embedding_base64"]).tolist() for chunk_id in ordered_ids],
    )

    verify = client.get_collection(
        name=name,
        **({"embedding_function": None} if "embedding_function" in
           retrieve.inspect_signature_parameters(client.get_collection) else {}),
    )
    if int(verify.count()) != EXPECTED_COUNT:
        raise SnapshotError("Restored collection count is wrong.")
    retrieve.check_collection(verify, config)
    compare_collection(verify, records, "restored collection", Report())
    return "restored_from_snapshot"


def verify_command(config: Dict[str, Any], report: Report) -> bool:
    manifest, records = load_snapshot(config)
    report.ok("manifest", "version {}, {} records, {} model".format(
        manifest["snapshot_version"], manifest["expected_count"], manifest["embedding_model"]
    ))
    report.ok("checksum", manifest["records_sha256"])
    report.ok("ids", "{} exact IDs match config.yaml manifests".format(len(records)))
    report.ok("sources", "source counts: {}".format(
        ", ".join("{}={}".format(key, manifest["source_ids"][key]) for key in retrieve.SOURCE_IDS)
    ))
    report.ok("vectors", "all 27 vectors are 384-dimensional float32 and normalized")
    report.ok("privacy", "no secret markers or personal-data patterns in exported text")


def bootstrap_check_command(config: Dict[str, Any], report: Report) -> bool:
    try:
        status = bootstrap_local_chroma(config)
        report.ok("bootstrap", status)
    except SnapshotError as exc:
        report.fail("bootstrap", str(exc))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "verify", "bootstrap-check"))
    args = parser.parse_args()
    report = Report()
    try:
        config = retrieve.load_config()
        if args.command == "export":
            export_snapshot(config)
            verify_command(config, report)
        elif args.command == "verify":
            verify_command(config, report)
        else:
            bootstrap_check_command(config, report)
    except (retrieve.RetrievalError, SnapshotError) as exc:
        report.fail("snapshot", str(exc))
    except Exception as exc:
        report.fail("snapshot", "unexpected failure ({})".format(type(exc).__name__))
    ok = report.summary()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
