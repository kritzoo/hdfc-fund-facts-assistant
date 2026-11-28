#!/usr/bin/env python3
"""Copy the 27 validated local Chroma records to Chroma Cloud, unchanged.

Safety rules
------------
* Source is always the existing local ``PersistentClient`` collection.
* Destination is Chroma Cloud, used only with ``--apply``.
* No scraping, chunking, re-embedding, reset or delete is performed.
* The default run is a dry run: it reads local files only and writes nothing.
* Cloud credentials are read from CHROMA_API_KEY, CHROMA_TENANT and
  CHROMA_DATABASE. Their values are never printed.

Verify
------
The script checks exact IDs, documents, metadata, vector dimensions, vector
values (with a tight tolerance) and embedding-model identity before and after
the copy. It refuses to overwrite a non-empty, different destination.

RUN (safe; no cloud calls)
-------------------------
    python src/migrate_chroma_cloud.py --dry-run

RUN ONLY WHEN READY (writes to Chroma Cloud)
-------------------------------------------
    CHROMA_MODE=cloud \
    CHROMA_API_KEY=... CHROMA_TENANT=... CHROMA_DATABASE=... \
    python src/migrate_chroma_cloud.py --apply
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import retrieve  # noqa: E402  (path is prepared above)

EXPECTED_COUNT = 27
VECTOR_TOLERANCE = 1e-6
IDENTITY_KEYS = (
    "embedding_model",
    "embedding_dimension",
    "embedding_normalized",
    "chunk_count",
    "source_checksum",
)


class MigrationError(Exception):
    """A clear failure that stops the migration before unsafe writes."""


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


def read_json(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MigrationError("Could not read {}: {}".format(path.name, type(exc).__name__)) from exc
    if not isinstance(data, dict):
        raise MigrationError("{} must contain a JSON object.".format(path.name))
    return data


def read_source_records(config: Dict[str, Any], report: Report) -> Dict[str, Dict[str, Any]]:
    """Read the local collection with precomputed vectors, text and metadata."""
    manifest = config["chroma_manifest"]
    if int(manifest.get("expected_count", -1)) != EXPECTED_COUNT:
        raise MigrationError("Expected exactly {} local records in the manifest.".format(EXPECTED_COUNT))

    collection = retrieve.open_collection(config, mode="local")
    raw = collection.get(include=["documents", "metadatas", "embeddings"])
    ids = list(raw.get("ids") or [])
    documents = list(raw.get("documents") or [])
    metadatas = list(raw.get("metadatas") or [])
    embeddings = raw.get("embeddings")

    if len(ids) != EXPECTED_COUNT:
        raise MigrationError("Local collection has {} records; expected {}.".format(len(ids), EXPECTED_COUNT))
    if len(set(ids)) != len(ids):
        raise MigrationError("Local collection contains duplicate IDs.")
    if len(documents) != len(ids) or len(metadatas) != len(ids):
        raise MigrationError("Local collection documents/metadatas are misaligned with IDs.")

    expected_ids = list(manifest.get("expected_ids") or [])
    if sorted(expected_ids) != sorted(ids):
        raise MigrationError("Local IDs do not exactly match chroma_index_manifest.json.")
    report.ok("source ids", "{} exact IDs match the saved manifest".format(len(ids)))

    try:
        vectors = np.asarray(embeddings, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise MigrationError("Local embeddings could not be read as numbers.") from exc
    if vectors.shape != (EXPECTED_COUNT, retrieve.EXPECTED_DIMENSION):
        raise MigrationError(
            "Local embedding shape is {}; expected ({}, {}).".format(
                vectors.shape, EXPECTED_COUNT, retrieve.EXPECTED_DIMENSION
            )
        )
    if not np.isfinite(vectors).all():
        raise MigrationError("Local embeddings contain NaN or infinite values.")
    report.ok("source vectors", "shape {}; no re-embedding needed".format(vectors.shape))

    records: Dict[str, Dict[str, Any]] = {}
    model = config["retrieval"]["model_name"]
    for index, chunk_id in enumerate(ids):
        metadata = metadatas[index]
        if not isinstance(metadata, dict):
            raise MigrationError("Record {} has no metadata object.".format(index))
        if not isinstance(documents[index], str) or not documents[index].strip():
            raise MigrationError("Record {} has no stored document text.".format(index))
        if metadata.get("embedding_model") != model:
            raise MigrationError("Record {} has a different embedding_model.".format(index))
        source_url = str(metadata.get("source_url") or "")
        if source_url not in {item["url"] for item in config["sources"].values()}:
            raise MigrationError("Record {} has an unapproved source_url.".format(index))
        records[chunk_id] = {
            "document": documents[index],
            "metadata": dict(metadata),
            "vector": vectors[index].copy(),
        }
    report.ok("source metadata", "all records carry the approved model and source URLs")
    return records


def check_collection_identity(
    collection: Any, config: Dict[str, Any], label: str, report: Report
) -> Dict[str, Any]:
    """Check collection-level identity using the same rules as retrieval."""
    try:
        retrieve.check_collection(collection, config)
    except Exception as exc:
        raise MigrationError("{} collection identity failed: {}".format(label, type(exc).__name__)) from exc
    metadata = dict(getattr(collection, "metadata") or {})
    for key in IDENTITY_KEYS:
        if key not in metadata:
            raise MigrationError("{} collection metadata is missing {}.".format(label, key))
    report.ok("{} identity".format(label), "model, dimension, count and checksum match")
    return metadata


def compare_records(
    records: Dict[str, Dict[str, Any]],
    raw: Dict[str, Any],
    label: str,
    report: Report,
) -> None:
    """Compare exact IDs, text, metadata and vectors with the source records."""
    ids = list(raw.get("ids") or [])
    documents = list(raw.get("documents") or [])
    metadatas = list(raw.get("metadatas") or [])
    if len(ids) != EXPECTED_COUNT or sorted(ids) != sorted(records):
        raise MigrationError("{} IDs do not exactly match the source.".format(label))
    report.ok("{} ids".format(label), "{} exact IDs".format(len(ids)))

    max_delta = 0.0
    for index, chunk_id in enumerate(ids):
        expected = records[chunk_id]
        if documents[index] != expected["document"]:
            raise MigrationError("{} document text differs for one record.".format(label))
        if metadatas[index] != expected["metadata"]:
            raise MigrationError("{} metadata differs for one record.".format(label))
        try:
            actual_vector = np.asarray(raw["embeddings"][index], dtype=np.float32)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise MigrationError("{} embeddings could not be read.".format(label)) from exc
        if actual_vector.shape != (retrieve.EXPECTED_DIMENSION,):
            raise MigrationError("{} vector dimension differs for one record.".format(label))
        delta = float(np.max(np.abs(actual_vector - expected["vector"])))
        max_delta = max(max_delta, delta)
        if delta > VECTOR_TOLERANCE:
            raise MigrationError("{} vector values differ for one record.".format(label))
    report.ok("{} content".format(label), "text and metadata are exact; max vector delta {:.2g}".format(max_delta))


def collection_metadata_without_hnsw(metadata: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = dict(metadata)
    cleaned.pop("hnsw:space", None)
    return cleaned


def create_destination(
    client: Any, name: str, metadata: Dict[str, Any], distance: str
) -> Any:
    kwargs: Dict[str, Any] = {
        "name": name,
        "metadata": collection_metadata_without_hnsw(metadata),
        "embedding_function": None,
    }
    try:
        parameters = retrieve.inspect_signature_parameters(client.get_or_create_collection)
        if "configuration" in parameters:
            kwargs["configuration"] = {"hnsw": {"space": distance}}
        elif "hnsw:space" not in kwargs["metadata"]:
            kwargs["metadata"]["hnsw:space"] = distance
        return client.get_or_create_collection(**kwargs)
    except Exception as exc:
        raise MigrationError("Destination collection could not be created ({}).".format(type(exc).__name__)) from exc


def cloud_credentials_status() -> Tuple[bool, List[str]]:
    """Return presence only; never return values."""
    retrieve.load_local_env_file()
    missing = [
        key for key in retrieve.CHROMA_CREDENTIAL_KEYS
        if not retrieve.clean_ws(os.environ.get(key))
    ]
    return not missing, missing


def run(config: Dict[str, Any], apply: bool, report: Report) -> bool:
    name = config["retrieval"]["collection_name"]
    distance = config["vector_db"].get("distance_metric", "cosine")
    source_records = read_source_records(config, report)
    source_collection = retrieve.open_collection(config, mode="local")
    source_metadata = check_collection_identity(source_collection, config, "source", report)

    credentials_ready, missing = cloud_credentials_status()
    if credentials_ready:
        report.ok("cloud credentials", "all three CHROMA_* variables are set")
    elif apply:
        raise MigrationError("Chroma credentials are missing: {}.".format(", ".join(missing)))
    else:
        report.warn("cloud credentials", "missing: {} (not needed for dry run)".format(", ".join(missing)))

    if not apply:
        report.ok("dry run", "no cloud client was created and nothing was written")
        return True

    cloud_client = retrieve.create_chroma_client(config, mode="cloud")
    try:
        destination = retrieve.get_existing_collection(cloud_client, name)
        existing = destination.get(include=["documents", "metadatas", "embeddings"])
        existing_ids = list(existing.get("ids") or [])
        if existing_ids and sorted(existing_ids) != sorted(source_records):
            raise MigrationError(
                "Destination already has different records. Nothing was deleted or overwritten."
            )
        if existing_ids:
            compare_records(source_records, existing, "destination before write", report)
            check_collection_identity(destination, config, "destination", report)
            report.ok("destination", "already migrated; no write needed")
            return True
    except retrieve.RetrievalError:
        destination = None
    except MigrationError:
        raise
    except Exception as exc:
        raise MigrationError(
            "Destination could not be inspected ({}). Nothing was written.".format(type(exc).__name__)
        ) from exc

    if destination is None:
        destination = create_destination(cloud_client, name, source_metadata, distance)
        check_collection_identity(destination, config, "destination", report)

    ids = sorted(source_records)
    destination.upsert(
        ids=ids,
        documents=[source_records[chunk_id]["document"] for chunk_id in ids],
        metadatas=[source_records[chunk_id]["metadata"] for chunk_id in ids],
        embeddings=[source_records[chunk_id]["vector"].tolist() for chunk_id in ids],
    )
    report.ok("write", "{} precomputed vectors upserted; no re-embedding".format(len(ids)))

    count = int(destination.count())
    if count != EXPECTED_COUNT:
        raise MigrationError("Destination count is {}; expected {}.".format(count, EXPECTED_COUNT))
    report.ok("destination count", "{} records".format(count))
    after = destination.get(include=["documents", "metadatas", "embeddings"])
    compare_records(source_records, after, "destination after write", report)
    check_collection_identity(destination, config, "destination", report)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read local records and validate them. This is the default and writes nothing.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually connect to Chroma Cloud and copy the records. Requires CHROMA_* credentials.",
    )
    args = parser.parse_args()
    if args.dry_run and args.apply:
        parser.error("Use either --dry-run or --apply, not both.")

    apply = args.apply
    print("MODE: {}".format("APPLY (cloud write allowed)" if apply else "DRY RUN (no cloud writes)"))
    report = Report()
    try:
        config = retrieve.load_config()
        run(config, apply, report)
    except (retrieve.RetrievalError, MigrationError) as exc:
        report.fail("migration", str(exc))
    except Exception as exc:
        report.fail("migration", "unexpected failure ({})".format(type(exc).__name__))
    ok = report.summary()
    if apply and ok:
        print("Next: point the API at CHROMA_MODE=cloud and call GET /api/ready.")
    elif not apply and ok:
        print("Next: set CHROMA_* credentials, then run this script with --apply.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
