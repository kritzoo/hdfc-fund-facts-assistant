#!/usr/bin/env python3
"""Phase 7A: retrieve evidence from ChromaDB, without any LLM.

This is a retrieval-only script. It does NOT call Groq, does NOT generate a
financial answer, and does NOT change ChromaDB. It embeds one question with the
same approved MiniLM model used in Phase 5, then asks the existing collection
for the nearest stored chunks.

Beginner notes
--------------
* "Embedding a question" means turning the question into 384 numbers so it can
  be compared with the 27 saved chunk vectors.
* "Retrieving" means returning the closest stored chunks as evidence. It does
  not decide whether the evidence is true and it does not write an answer.
* ``distance`` is a ranking number. For cosine distance, smaller usually means
  closer. It is NOT a percentage confidence score.
* Personal/advice/performance questions are stopped before embedding. The raw
  question is never printed, logged or written to a file.

RUN
---
    cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
    source .venv/bin/activate
    python src/retrieve.py --question "What is the lock-in period for HDFC ELSS?"
"""

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
ENV_PATH = PROJECT_ROOT / ".env"

CHROMA_MODES: Tuple[str, ...] = ("local", "cloud")
CHROMA_CREDENTIAL_KEYS: Tuple[str, ...] = (
    "CHROMA_API_KEY",
    "CHROMA_TENANT",
    "CHROMA_DATABASE",
)

APPROVED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_DIMENSION = 384
SOURCE_IDS: Tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5")
ALLOWED_TOP_LEVEL = {"sources", "scraping", "chunking", "embedding", "vector_db", "retrieval"}
REQUIRED_RETRIEVAL_KEYS = (
    "model_name",
    "collection_name",
    "persist_directory",
    "top_k",
    "question_max_chars",
    "scheme_aliases",
    "amc_general_keywords",
    "scheme_specific_keywords",
    "unsupported_scheme_patterns",
    "advice_phrases",
    "personal_data_phrases",
    "performance_phrases",
    "injection_phrases",
)

# These are pattern checks, not printed values. No matched personal text is
# ever echoed back to the user.
PII_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("email-like text", r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}"),
    ("phone-like number", r"(?:\+?91[\s-]?)?[6-9]\d{9}"),
    ("PAN-like identifier", r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    ("Aadhaar-like identifier", r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"),
    ("account number", r"\baccount\s*(?:number|no\.?)\s*[:#]?\s*\d{6,}\b"),
)


class RetrievalError(Exception):
    """A clear, user-facing Phase 7A failure."""


@dataclass
class RetrievalPlan:
    """The safe decision made before any model or database call."""

    status: str  # ready | clarify | outside_scope | scope_block | empty
    source_id: Optional[str] = None
    reason: str = ""
    matched_alias: Optional[str] = None


@dataclass
class EvidenceItem:
    """One retrieved chunk, formatted with the real Chroma metadata fields."""

    rank: int
    chunk_id: str
    source_id: str
    scheme_name: str
    section: str
    document: str
    source_url: str
    distance: Optional[float]


@dataclass
class RetrievalResult:
    status: str  # results | no_results | clarify | outside_scope | scope_block | empty
    plan: RetrievalPlan
    items: List[EvidenceItem] = field(default_factory=list)
    message: str = ""


def clean_ws(value: Any) -> str:
    return "" if value is None else str(value).strip()


def normalize_text(value: str) -> str:
    """LowerCase and turn punctuation into spaces for phrase matching."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", clean_ws(value).lower())).strip()


def phrase_present(normalized_text: str, normalized_phrase: str) -> bool:
    if not normalized_phrase:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(normalized_phrase) + r"(?![a-z0-9])"
    return re.search(pattern, normalized_text) is not None


def first_matching_phrase(normalized_text: str, phrases: Sequence[str]) -> Optional[str]:
    for phrase in phrases:
        normalized_phrase = normalize_text(phrase)
        if phrase_present(normalized_text, normalized_phrase):
            return phrase
    return None


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RetrievalError("Could not read {}: {}".format(path.name, exc))


def read_json(path: Path, label: str) -> Any:
    if not path.exists():
        raise RetrievalError("{} is missing: {}".format(label, path.relative_to(PROJECT_ROOT)))
    try:
        return json.loads(read_text(path))
    except json.JSONDecodeError as exc:
        raise RetrievalError("{} is not valid JSON: {}".format(label, exc))


def resolve_project_path(value: Any, label: str) -> Path:
    raw = clean_ws(value)
    if not raw:
        raise RetrievalError("{} is empty in config.yaml.".format(label))
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    if resolved != PROJECT_ROOT and PROJECT_ROOT not in resolved.parents:
        raise RetrievalError("{} must stay inside the project folder.".format(label))
    return resolved


def validate_sources(raw: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    items = raw.get("sources")
    if not isinstance(items, list) or len(items) != 5:
        raise RetrievalError("config.yaml must contain exactly five approved sources.")
    by_id: Dict[str, Dict[str, str]] = {}
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise RetrievalError("Source #{} is not a mapping.".format(index))
        source_id = clean_ws(item.get("id"))
        if source_id not in SOURCE_IDS:
            raise RetrievalError("Source #{} has unapproved id {!r}.".format(index, source_id))
        by_id[source_id] = {
            "id": source_id,
            "scheme_name": clean_ws(item.get("scheme_name")),
            "url": clean_ws(item.get("url")),
        }
    if list(by_id) != list(SOURCE_IDS):
        raise RetrievalError("Source order must be S1..S5.")
    return by_id


def string_list(value: Any, label: str) -> List[str]:
    if not isinstance(value, list):
        raise RetrievalError("{} must be a list.".format(label))
    items = [clean_ws(item) for item in value]
    return [item for item in items if item]


def load_config() -> Dict[str, Any]:
    load_local_env_file()
    try:
        raw = yaml.safe_load(read_text(CONFIG_PATH))
    except yaml.YAMLError as exc:
        raise RetrievalError("config.yaml could not be parsed: {}".format(exc))
    if not isinstance(raw, dict):
        raise RetrievalError("config.yaml is not a mapping.")

    unknown = set(raw.keys()) - ALLOWED_TOP_LEVEL
    if unknown:
        raise RetrievalError("Unknown top-level config keys: {}.".format(", ".join(sorted(unknown))))

    sources_by_id = validate_sources(raw)
    embedding = raw.get("embedding")
    vector_db = raw.get("vector_db")
    retrieval = raw.get("retrieval")
    if not isinstance(embedding, dict):
        raise RetrievalError("config.yaml has no 'embedding' mapping.")
    if not isinstance(vector_db, dict):
        raise RetrievalError("config.yaml has no 'vector_db' mapping.")
    if not isinstance(retrieval, dict):
        raise RetrievalError("config.yaml has no 'retrieval' mapping.")

    missing = [key for key in REQUIRED_RETRIEVAL_KEYS if key not in retrieval]
    if missing:
        raise RetrievalError("retrieval config is missing: {}.".format(", ".join(missing)))

    if clean_ws(embedding.get("model_name")) != APPROVED_MODEL_NAME:
        raise RetrievalError("embedding.model_name is not the approved model.")
    if embedding.get("normalize") is not True:
        raise RetrievalError("embedding.normalize must be true; stored vectors are normalized.")
    try:
        if int(embedding.get("expected_dimension")) != EXPECTED_DIMENSION:
            raise RetrievalError("embedding.expected_dimension must be {}.".format(EXPECTED_DIMENSION))
    except (TypeError, ValueError):
        raise RetrievalError("embedding.expected_dimension must be an integer.")

    model_name = clean_ws(retrieval["model_name"])
    if model_name != APPROVED_MODEL_NAME:
        raise RetrievalError("retrieval.model_name must be {!r}.".format(APPROVED_MODEL_NAME))
    if model_name != clean_ws(embedding["model_name"]):
        raise RetrievalError("retrieval.model_name does not match embedding.model_name.")

    collection_name = clean_ws(retrieval["collection_name"])
    if collection_name != clean_ws(vector_db.get("collection_name")):
        raise RetrievalError("retrieval.collection_name does not match vector_db.collection_name.")
    if not collection_name:
        raise RetrievalError("retrieval.collection_name must not be empty.")

    persist_directory = resolve_project_path(retrieval["persist_directory"], "retrieval.persist_directory")
    if persist_directory != resolve_project_path(vector_db.get("persist_directory"), "vector_db.persist_directory"):
        raise RetrievalError("retrieval.persist_directory does not match vector_db.persist_directory.")

    try:
        top_k = int(retrieval["top_k"])
    except (TypeError, ValueError):
        raise RetrievalError("retrieval.top_k must be an integer.")
    if top_k <= 0:
        raise RetrievalError("retrieval.top_k must be greater than 0.")
    try:
        max_chars = int(retrieval["question_max_chars"])
    except (TypeError, ValueError):
        raise RetrievalError("retrieval.question_max_chars must be an integer.")
    if max_chars <= 0:
        raise RetrievalError("retrieval.question_max_chars must be greater than 0.")

    aliases_raw = retrieval["scheme_aliases"]
    if not isinstance(aliases_raw, dict) or set(aliases_raw) != set(SOURCE_IDS):
        raise RetrievalError("retrieval.scheme_aliases must contain exactly S1..S5.")
    aliases: Dict[str, List[str]] = {}
    for source_id in SOURCE_IDS:
        aliases[source_id] = [normalize_text(item) for item in string_list(
            aliases_raw[source_id], "retrieval.scheme_aliases.{}".format(source_id)
        )]
        if not aliases[source_id]:
            raise RetrievalError("retrieval.scheme_aliases.{} must not be empty.".format(source_id))

    settings = {
        "model_name": model_name,
        "collection_name": collection_name,
        "top_k": top_k,
        "question_max_chars": max_chars,
        "aliases": aliases,
        "device": clean_ws(embedding.get("device")).lower() or "cpu",
    }
    for key in (
        "amc_general_keywords",
        "scheme_specific_keywords",
        "unsupported_scheme_patterns",
        "advice_phrases",
        "personal_data_phrases",
        "performance_phrases",
        "injection_phrases",
    ):
        settings[key] = string_list(retrieval[key], "retrieval.{}".format(key))

    paths = {
        "persist_directory": persist_directory,
        "embedding_manifest": resolve_project_path(embedding.get("manifest_path"), "embedding.manifest_path"),
        "chroma_manifest": resolve_project_path(vector_db.get("manifest_path"), "vector_db.manifest_path"),
    }
    embedding_manifest = read_json(paths["embedding_manifest"], "embedding_manifest.json")
    chroma_manifest = read_json(paths["chroma_manifest"], "chroma_index_manifest.json")
    if not isinstance(embedding_manifest, dict) or not isinstance(chroma_manifest, dict):
        raise RetrievalError("input manifests must be JSON objects.")

    if embedding_manifest.get("model_name") != model_name:
        raise RetrievalError("embedding_manifest.json model does not match retrieval.model_name.")
    if embedding_manifest.get("dimension") != EXPECTED_DIMENSION:
        raise RetrievalError("embedding_manifest.json dimension is not {}.".format(EXPECTED_DIMENSION))
    if embedding_manifest.get("normalization") is not True:
        raise RetrievalError("embedding_manifest.json normalization is not true.")
    if chroma_manifest.get("model_name") != model_name:
        raise RetrievalError("chroma_index_manifest.json model does not match retrieval.model_name.")
    if chroma_manifest.get("collection_name") != collection_name:
        raise RetrievalError("chroma_index_manifest.json collection does not match config.")
    if chroma_manifest.get("source_checksum") != embedding_manifest.get("chunks_sha256"):
        raise RetrievalError("Chroma and embedding source checksums disagree.")

    # Optional local path override. The hosted app can point at an ephemeral
    # directory; tests can use a temporary copy without touching the original
    # data/chroma folder. It does not change the saved source manifests.
    persist_override = clean_ws(os.environ.get("CHROMA_PERSIST_DIR"))
    if persist_override:
        paths["persist_directory"] = resolve_project_path(
            persist_override, "CHROMA_PERSIST_DIR"
        )

    return {
        "sources": sources_by_id,
        "embedding": embedding,
        "vector_db": vector_db,
        "retrieval": settings,
        "paths": paths,
        "embedding_manifest": embedding_manifest,
        "chroma_manifest": chroma_manifest,
    }


def plan_request(question: str, config: Dict[str, Any]) -> RetrievalPlan:
    """Decide what is allowed before loading any model or touching ChromaDB."""
    text = clean_ws(question)
    settings = config["retrieval"]
    if not text:
        return RetrievalPlan("empty", reason="The question is empty.")
    if len(text) > settings["question_max_chars"]:
        return RetrievalPlan(
            "scope_block",
            reason="The question is longer than the configured limit; please ask a shorter question.",
        )

    # Never echo or store the question when personal data patterns are found.
    for _, pattern in PII_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return RetrievalPlan(
                "scope_block",
                reason="A possible personal-data pattern was detected. Retrieval was not run.",
            )

    normalized = normalize_text(text)
    for key, reason in (
        ("personal_data_phrases", "Personal financial information is outside this facts-only tool."),
        ("injection_phrases", "Instruction-like requests are not treated as facts questions."),
        ("advice_phrases", "Investment advice and recommendations are outside scope."),
        ("performance_phrases", "Performance, returns and predictions are outside scope."),
    ):
        if first_matching_phrase(normalized, settings[key]):
            return RetrievalPlan("scope_block", reason=reason)

    if first_matching_phrase(normalized, settings["unsupported_scheme_patterns"]):
        return RetrievalPlan(
            "outside_scope",
            reason="That scheme is not one of the five approved sources.",
        )

    matches: Dict[str, str] = {}
    for source_id in SOURCE_IDS:
        for alias in settings["aliases"][source_id]:
            if phrase_present(normalized, alias):
                matches[source_id] = alias
                break

    if len(matches) > 1:
        return RetrievalPlan(
            "clarify",
            reason="More than one approved scheme was named. Specify one scheme so facts are not mixed.",
        )
    if len(matches) == 1:
        source_id = next(iter(matches))
        return RetrievalPlan(
            "ready",
            source_id=source_id,
            reason="A supported scheme was identified.",
            matched_alias=matches[source_id],
        )

    if first_matching_phrase(normalized, settings["amc_general_keywords"]):
        return RetrievalPlan(
            "ready",
            source_id="S1",
            reason="Clear AMC-general wording; S1 is the appropriate source.",
        )
    if first_matching_phrase(normalized, settings["scheme_specific_keywords"]):
        return RetrievalPlan(
            "clarify",
            reason="This looks scheme-specific. Name one approved scheme instead of mixing funds.",
        )
    return RetrievalPlan(
        "clarify",
        reason="Name one approved scheme or ask a clearly AMC-general question.",
    )


def embedding_backend() -> str:
    """Return the opt-in production backend. Local remains the default."""
    load_local_env_file()
    raw = clean_ws(os.environ.get("EMBEDDING_BACKEND")).lower() or "sentence-transformers"
    if raw not in ("sentence-transformers", "onnx"):
        raise RetrievalError("EMBEDDING_BACKEND must be 'sentence-transformers' or 'onnx'.")
    return raw


def load_model(config: Dict[str, Any]) -> Any:
    backend = embedding_backend()
    if backend == "onnx":
        try:
            from onnx_embedder import OnnxMiniLMEmbedder
        except ImportError as exc:
            raise RetrievalError(
                "onnxruntime/tokenizers are missing. Install requirements-render.txt."
            ) from exc
        raw_dir = clean_ws(os.environ.get("ONNX_MODEL_DIR")) or "models/all-minilm-l6-v2-onnx"
        model_dir = resolve_project_path(raw_dir, "ONNX_MODEL_DIR")
        try:
            model = OnnxMiniLMEmbedder(model_dir, config["retrieval"]["model_name"])
        except Exception as exc:
            raise RetrievalError("The ONNX embedding model could not be loaded.") from exc
    else:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RetrievalError(
                "sentence-transformers is not installed. Run: python -m pip install -r requirements.txt"
            ) from exc

        device = config["retrieval"]["device"]
        device_arg = None if device == "auto" else device
        try:
            model = SentenceTransformer(config["retrieval"]["model_name"], device=device_arg)
        except Exception as exc:
            raise RetrievalError("Could not load the approved embedding model: {}".format(type(exc).__name__))

    actual_dimension = model.get_sentence_embedding_dimension()
    if actual_dimension != EXPECTED_DIMENSION:
        raise RetrievalError("Model reports {} dimensions, expected {}.".format(actual_dimension, EXPECTED_DIMENSION))
    return model


def embed_question(model: Any, question: str) -> np.ndarray:
    try:
        encoded = model.encode(
            [clean_ws(question)],
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
    except Exception as exc:
        raise RetrievalError("Could not embed the question: {}".format(type(exc).__name__))
    vector = np.asarray(encoded, dtype=np.float32)
    if vector.shape != (1, EXPECTED_DIMENSION):
        raise RetrievalError("Question vector has shape {}; expected (1, {}).".format(
            vector.shape, EXPECTED_DIMENSION
        ))
    if not np.isfinite(vector).all():
        raise RetrievalError("Question vector contains NaN or infinite values.")
    return vector[0]


def space_from_dict(value: Any) -> Optional[str]:
    if not isinstance(value, dict):
        return None
    if "hnsw:space" in value:
        return clean_ws(value.get("hnsw:space")).lower() or None
    hnsw = value.get("hnsw")
    if isinstance(hnsw, dict) and "space" in hnsw:
        return clean_ws(hnsw.get("space")).lower() or None
    return None


def check_collection(collection: Any, config: Dict[str, Any]) -> None:
    metadata = getattr(collection, "metadata", None)
    if not isinstance(metadata, dict):
        raise RetrievalError("Collection metadata is missing; model identity cannot be confirmed.")
    expected = {
        "embedding_model": config["retrieval"]["model_name"],
        "embedding_dimension": EXPECTED_DIMENSION,
        "embedding_normalized": True,
        "chunk_count": int(config["chroma_manifest"]["expected_count"]),
        "source_checksum": config["embedding_manifest"]["chunks_sha256"],
    }
    problems: List[str] = []
    for key, value in expected.items():
        if key not in metadata:
            problems.append("missing {}".format(key))
        elif metadata.get(key) != value:
            problems.append("{} does not match".format(key))
    distance = space_from_dict(metadata) or space_from_dict(getattr(collection, "configuration", None))
    if distance is not None and distance != config["vector_db"].get("distance_metric", "cosine"):
        problems.append("distance metric")
    if problems:
        raise RetrievalError(
            "Existing collection is incompatible with the saved artifacts: {}.".format(", ".join(problems))
        )


def load_local_env_file() -> None:
    """Load local .env for non-secret settings when one exists.

    On Render the values come from the host's environment variables, so no .env
    file is required. Nothing from this file is printed or returned.
    """
    if not ENV_PATH.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(dotenv_path=ENV_PATH, override=False)


def get_chroma_mode(mode: Optional[str] = None) -> str:
    """Return local (default) or cloud. Cloud must be asked for explicitly."""
    if mode is None:
        load_local_env_file()
        raw = clean_ws(os.environ.get("CHROMA_MODE")).lower() or "local"
    else:
        raw = clean_ws(mode).lower()
    if raw not in CHROMA_MODES:
        raise RetrievalError("CHROMA_MODE must be 'local' or 'cloud'.")
    return raw


def chroma_cloud_settings() -> Dict[str, str]:
    """Read cloud credentials without ever printing or returning their values."""
    load_local_env_file()
    settings = {key: clean_ws(os.environ.get(key)) for key in CHROMA_CREDENTIAL_KEYS}
    missing = [key for key, value in settings.items() if not value]
    if missing:
        raise RetrievalError(
            "Chroma cloud mode requires these environment variables: {}.".format(", ".join(missing))
        )
    if any(value.lower().startswith("replace") for value in settings.values()):
        raise RetrievalError("One or more Chroma cloud credentials are still placeholders.")
    return settings


def chroma_connection_summary(config: Dict[str, Any], mode: Optional[str] = None) -> Dict[str, Any]:
    """Safe, secret-free description of the active Chroma connection."""
    resolved_mode = get_chroma_mode(mode)
    summary: Dict[str, Any] = {
        "mode": resolved_mode,
        "collection": config["retrieval"]["collection_name"],
        "model": config["retrieval"]["model_name"],
    }
    if resolved_mode == "local":
        path = config["paths"]["persist_directory"]
        summary["persist_directory_exists"] = path.exists()
    else:
        settings = chroma_cloud_settings()
        for key in CHROMA_CREDENTIAL_KEYS:
            summary[key.lower() + "_set"] = bool(settings[key])
    return summary


def create_chroma_client(config: Dict[str, Any], mode: Optional[str] = None) -> Any:
    """Create the configured Chroma client. Never creates a collection."""
    resolved_mode = get_chroma_mode(mode)
    try:
        import chromadb
    except ImportError as exc:
        raise RetrievalError(
            "chromadb is not installed. Run: python -m pip install -r requirements.txt"
        ) from exc

    if resolved_mode == "local":
        path = config["paths"]["persist_directory"]
        if not path.exists():
            raise RetrievalError("ChromaDB directory is missing. Run python src/index.py first.")
        try:
            return chromadb.PersistentClient(path=str(path))
        except Exception as exc:
            raise RetrievalError(
                "Local ChromaDB client could not be opened ({}).".format(type(exc).__name__)
            ) from exc

    settings = chroma_cloud_settings()
    cloud_client = getattr(chromadb, "CloudClient", None)
    if cloud_client is None:
        raise RetrievalError(
            "This chromadb version has no CloudClient. Install chromadb>=0.5,<2.0."
        )
    try:
        return cloud_client(
            api_key=settings["CHROMA_API_KEY"],
            tenant=settings["CHROMA_TENANT"],
            database=settings["CHROMA_DATABASE"],
        )
    except TypeError:
        # Some older SDK builds accept only positional arguments.
        try:
            return cloud_client(
                settings["CHROMA_API_KEY"],
                settings["CHROMA_TENANT"],
                settings["CHROMA_DATABASE"],
            )
        except Exception as exc:
            raise RetrievalError(
                "Chroma Cloud client could not be opened ({}).".format(type(exc).__name__)
            ) from exc
    except Exception as exc:
        raise RetrievalError(
            "Chroma Cloud client could not be opened ({}).".format(type(exc).__name__)
        ) from exc


def get_existing_collection(client: Any, name: str) -> Any:
    """Open an existing collection only. Retrieval must never create an empty one."""
    try:
        parameters = inspect_signature_parameters(client.get_collection)
    except Exception:
        parameters = {}
    if "embedding_function" in parameters:
        return client.get_collection(name=name, embedding_function=None)
    return client.get_collection(name=name)


def open_collection(config: Dict[str, Any], mode: Optional[str] = None) -> Any:
    """Open the one approved collection in local or cloud mode."""
    resolved_mode = get_chroma_mode(mode)
    name = config["retrieval"]["collection_name"]
    try:
        client = create_chroma_client(config, mode=resolved_mode)
        collection = get_existing_collection(client, name)
    except RetrievalError:
        raise
    except Exception as exc:
        if resolved_mode == "cloud":
            raise RetrievalError(
                "Collection {!r} could not be opened in Chroma Cloud ({}). "
                "Check the cloud credentials and run the migration before serving traffic.".format(
                    name, type(exc).__name__
                )
            ) from exc
        raise RetrievalError(
            "Collection {!r} could not be opened: {}. Run python src/index.py first.".format(
                name, type(exc).__name__
            )
        ) from exc
    check_collection(collection, config)
    return collection


def inspect_signature_parameters(method: Any) -> Dict[str, Any]:
    """Small wrapper so missing inspect support cannot break retrieval."""
    import inspect

    return dict(inspect.signature(method).parameters)


def require_metadata(metadata: Dict[str, Any], key: str, rank: int) -> str:
    """Read a field that must exist in stored metadata; never invent a value."""
    value = metadata.get(key)
    if value is None or not clean_ws(value):
        raise RetrievalError(
            "Rank {} has no usable stored metadata field '{}'. "
            "The Chroma record is incomplete; no placeholder value was substituted.".format(rank, key)
        )
    return clean_ws(value)


def require_section(metadata: Dict[str, Any], rank: int) -> str:
    """Phase 6 stores both keys; accept either real value, but require one."""
    for key in ("section_heading", "section"):
        value = metadata.get(key)
        if value is not None and clean_ws(value):
            return clean_ws(value)
    raise RetrievalError(
        "Rank {} has neither 'section_heading' nor 'section' in stored metadata.".format(rank)
    )


def extract_query_row(raw: Dict[str, Any], key: str) -> List[Any]:
    """Chroma returns one outer row per query; we always send exactly one query."""
    outer = raw.get(key)
    if not isinstance(outer, list) or len(outer) != 1:
        raise RetrievalError(
            "Unexpected Chroma result shape for '{}': expected one row for one query, "
            "got {} with length {}.".format(key, type(outer).__name__, len(outer) if isinstance(outer, list) else "n/a")
        )
    row = outer[0]
    if not isinstance(row, list):
        raise RetrievalError(
            "Unexpected Chroma result shape for '{}': the query row is {} instead of a list.".format(
                key, type(row).__name__
            )
        )
    return row


def build_evidence(
    ids: Sequence[Any],
    documents: Sequence[Any],
    metadatas: Sequence[Any],
    distances: Sequence[Any],
) -> List[EvidenceItem]:
    """Turn four ALIGNED result rows into one display item per rank."""
    expected = len(ids)
    for key, row in (("documents", documents), ("metadatas", metadatas), ("distances", distances)):
        if len(row) != expected:
            raise RetrievalError(
                "Chroma '{}' has {} entries but 'ids' has {}; result rows are misaligned.".format(
                    key, len(row), expected
                )
            )

    items: List[EvidenceItem] = []
    for index, returned_id in enumerate(ids):
        rank = index + 1
        metadata = metadatas[index]
        if not isinstance(metadata, dict):
            raise RetrievalError(
                "Rank {} metadata is {} instead of a mapping.".format(rank, type(metadata).__name__)
            )

        chunk_id = require_metadata(metadata, "chunk_id", rank)
        if chunk_id != clean_ws(returned_id):
            raise RetrievalError(
                "Rank {} ID mismatch: returned id {} but stored chunk_id is {}.".format(
                    rank, clean_ws(returned_id), chunk_id
                )
            )

        document = documents[index]
        if not isinstance(document, str) or not clean_ws(document):
            raise RetrievalError("Rank {} document is empty or not text.".format(rank))

        raw_distance = distances[index]
        try:
            distance = float(raw_distance)
        except (TypeError, ValueError):
            raise RetrievalError("Rank {} distance is not a number.".format(rank))
        if not math.isfinite(distance):
            raise RetrievalError("Rank {} distance is not finite.".format(rank))

        items.append(
            EvidenceItem(
                rank=rank,
                chunk_id=chunk_id,
                source_id=require_metadata(metadata, "source_id", rank),
                scheme_name=require_metadata(metadata, "scheme_name", rank),
                section=require_section(metadata, rank),
                document=clean_ws(document),
                source_url=require_metadata(metadata, "source_url", rank),
                distance=distance,
            )
        )
    return items


def query_collection(
    plan: RetrievalPlan,
    config: Dict[str, Any],
    model: Any,
    question: str,
    top_k: Optional[int] = None,
) -> RetrievalResult:
    if plan.status != "ready" or not plan.source_id:
        return RetrievalResult(plan.status, plan, message=plan.reason)

    collection = open_collection(config)
    vector = embed_question(model, question)
    effective_top_k = config["retrieval"]["top_k"] if top_k is None else top_k
    if effective_top_k <= 0:
        raise RetrievalError("top_k must be greater than 0.")

    kwargs: Dict[str, Any] = {
        "query_embeddings": [vector.tolist()],
        "n_results": effective_top_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if plan.source_id:
        kwargs["where"] = {"source_id": plan.source_id}
    try:
        raw = collection.query(**kwargs)
    except Exception as exc:
        raise RetrievalError("Chroma query failed: {}".format(type(exc).__name__))

    if not isinstance(raw, dict):
        raise RetrievalError("Chroma query returned {} instead of a mapping.".format(type(raw).__name__))
    ids = extract_query_row(raw, "ids")
    documents = extract_query_row(raw, "documents")
    metadatas = extract_query_row(raw, "metadatas")
    distances = extract_query_row(raw, "distances")
    if not ids:
        return RetrievalResult(
            "no_results",
            plan,
            message="No stored chunks matched this query. Nothing was changed in ChromaDB.",
        )
    items = build_evidence(ids, documents, metadatas, distances)
    return RetrievalResult("results", plan, items=items)


def run_retrieval(
    question: str,
    config: Dict[str, Any],
    top_k: Optional[int] = None,
    model: Any = None,
) -> RetrievalResult:
    """Plan first, then retrieve only if the request is allowed."""
    plan = plan_request(question, config)
    if plan.status != "ready":
        return RetrievalResult(plan.status, plan, message=plan.reason)
    active_model = model if model is not None else load_model(config)
    return query_collection(plan, config, active_model, question, top_k)


def print_result(result: RetrievalResult, config: Dict[str, Any]) -> None:
    if result.status == "empty":
        print("STATUS: EMPTY QUESTION")
        print(result.message)
        return
    if result.status == "scope_block":
        print("STATUS: OUTSIDE FACTS-ONLY SCOPE")
        print(result.message)
        return
    if result.status == "outside_scope":
        print("STATUS: OUTSIDE APPROVED SOURCES")
        print(result.message)
        return
    if result.status == "clarify":
        print("STATUS: NEEDS CLARIFICATION")
        print(result.message)
        return
    if result.status == "no_results":
        print("STATUS: NO RESULTS")
        print(result.message)
        return

    source_id = result.plan.source_id or "unknown"
    source = config["sources"].get(source_id, {})
    print("STATUS: RESULTS")
    print("Search filter: source_id = {}".format(source_id))
    print("Approved source: {}".format(source.get("scheme_name", "unavailable")))
    print("Reason: {}".format(result.plan.reason))
    print("Distance is a ranking measurement, not a confidence percentage. Lower is usually closer.")
    print("-" * 58)
    for item in result.items:
        distance = "unavailable" if item.distance is None else "{:.6f}".format(item.distance)
        print("Rank {}".format(item.rank))
        print("  Chunk ID:      {}".format(item.chunk_id))
        print("  Source ID:     {}".format(item.source_id))
        print("  Scheme:        {}".format(item.scheme_name))
        print("  Section:       {}".format(item.section))
        print("  Distance:      {}".format(distance))
        print("  Source URL:    {}".format(item.source_url))
        print("  Retrieval text:")
        print("    {}".format(item.document))
        print("-" * 58)
    print("Phase 7A generates no natural-language answer and uses no LLM.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieve facts-only evidence from local ChromaDB.")
    parser.add_argument(
        "--question",
        required=True,
        help="Factual question about one of the five approved HDFC sources.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional override of retrieval.top_k from config.yaml.",
    )
    args = parser.parse_args()

    try:
        config = load_config()
        if args.top_k is not None and args.top_k <= 0:
            raise RetrievalError("--top-k must be greater than 0.")
        result = run_retrieval(args.question, config, top_k=args.top_k)
        print_result(result, config)
        return 0
    except RetrievalError as exc:
        print("ERROR: {}".format(exc))
        return 2
    except KeyboardInterrupt:
        print("\nERROR: interrupted by user.")
        return 130
    except Exception as exc:
        print("ERROR: unexpected failure: {}".format(type(exc).__name__))
        return 2


if __name__ == "__main__":
    sys.exit(main())
