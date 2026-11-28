#!/usr/bin/env python3
"""Phase 4 chunker for the HDFC Mutual Fund Facts Assistant.

This script turns the five Phase 3 cleaned JSON documents into small,
traceable chunks. It does NOT scrape, does NOT use an LLM, and does NOT start
embeddings, ChromaDB, retrieval, Groq, or the UI.

WHAT IT DOES
------------
1. Reads config.yaml and requires the five approved sources.
2. Confirms Phase 3 finished cleanly by reading data/cleaned/load_manifest.json.
3. Reads only the cleaned JSON files in data/cleaned/.
4. Splits by section first. Inside a section it keeps label/value pairs and
   financial rules together.
5. Special case: S1's "List of HDFC Mutual Fund in India" section has 15 rows
   about 15 different funds. Each row becomes its own chunk so no chunk ever
   mixes two funds.
6. Uses the REAL all-MiniLM-L6-v2 tokenizer to measure every final
   ``retrieval_text`` (special tokens + scheme/section wrapper included) and
   packs/splits only at logical boundaries so nothing is ever truncated.
7. Writes data/chunks/chunks.jsonl and data/chunks/chunk_manifest.json.

Beginner notes
--------------
* A "chunk" is one small piece of source text with its source labels attached.
* ``text`` is the original source wording. Nothing is rewritten or invented.
* ``retrieval_text`` is only ``scheme | section | text``. It is a wrapper used
  by a later phase; it contains no new facts.
* Chunk IDs are SHA-256 hashes, so rerunning on unchanged files produces the
  same IDs instead of duplicates.

RUN
---
    cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
    source .venv/bin/activate
    python src/chunk.py
"""

import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
SCRAPE_MANIFEST_PATH = PROJECT_ROOT / "data" / "scrape_manifest.json"
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
LOAD_MANIFEST_PATH = CLEANED_DIR / "load_manifest.json"

DEFAULT_CHUNKER_VERSION = "phase4-chunker-v2"
DEFAULT_TOKEN_COUNTER = "regex_words_and_punctuation_v1"

# Phase 4 must measure text with the exact tokenizer Phase 5 will use.
APPROVED_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# This independent allowlist matches config.yaml and Phase 2/3. It is repeated
# here on purpose: a bad config edit must not silently add a sixth source.
APPROVED_SOURCES: Tuple[Dict[str, str], ...] = (
    {
        "id": "S1",
        "scheme_name": "HDFC Mutual Fund AMC Overview",
        "file_id": "s1_hdfc_amc_overview",
        "url": "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
        "page_type": "amc_overview",
    },
    {
        "id": "S2",
        "scheme_name": "HDFC Large Cap Fund Direct Growth",
        "file_id": "s2_hdfc_large_cap_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
        "page_type": "scheme",
    },
    {
        "id": "S3",
        "scheme_name": "HDFC Flexi Cap Direct Plan Growth",
        "file_id": "s3_hdfc_flexi_cap_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
        "page_type": "scheme",
    },
    {
        "id": "S4",
        "scheme_name": "HDFC ELSS Tax Saver Fund Direct Plan Growth",
        "file_id": "s4_hdfc_elss_tax_saver_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
        "page_type": "scheme",
    },
    {
        "id": "S5",
        "scheme_name": "HDFC Mid Cap Fund Direct Growth",
        "file_id": "s5_hdfc_mid_cap_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        "page_type": "scheme",
    },
)

REQUIRED_CHUNK_KEYS = (
    "input_dir",
    "load_manifest_path",
    "output_dir",
    "chunks_path",
    "chunk_manifest_path",
    "chunker_version",
    "token_counter",
    "embedding_tokenizer_model",
    "max_embedding_tokens",
    "target_min_tokens",
    "target_max_tokens",
    "soft_max_tokens",
    "overlap_tokens",
    "id_length",
    "allow_short_atomic_sections",
    "allow_long_atomic_facts",
    "split_structured_tables_by_row",
    "structured_table_sections",
    "excluded_sections",
)

# Labels observed in the actual cleaned documents. Keeping them explicit
# prevents a split such as "Exit load:" being separated from "1%".
KNOWN_LABELS: Tuple[str, ...] = (
    "AMC name",
    "AUM",
    "No of Schemes",
    "AMC Age",
    "Fund Name",
    "Category",
    "Risk",
    "NAV",
    "Expense Ratio",
    "Rating",
    "Fund Size (in Cr)",
    "Exit Load",
    "Mutual fund name",
    "Asset management company name",
    "AMC Incorporation Date",
    "Sponsor name",
    "Trustee organisation",
    "Name of trustees",
    "CIO",
    "MD",
    "CEO",
    "Compliance Officer",
    "Investor Service Officer",
    "Total AUM (as of end of last quarter)",
    "Address",
    "Scheme name",
    "Plan",
    "Option",
    "Sub-category",
    "Riskometer level",
    "Lock-in",
    "NAV as of",
    "Fund size (AUM)",
    "Expense ratio",
    "Minimum for 1st investment",
    "Minimum for 2nd investment",
    "Minimum for SIP",
    "Exit load",
    "Stamp duty on investment",
    "Tax implication",
    "Fund benchmark",
    "Investment Objective",
)

_LABEL_ALTERNATION = "|".join(
    re.escape(label) for label in sorted(set(KNOWN_LABELS), key=lambda value: (-len(value), value))
)
LABEL_BOUNDARY_RE = re.compile(r"(?<!\S)(" + _LABEL_ALTERNATION + r"):\s*")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
TOKEN_RE = re.compile(r"\w+(?:[’'-]\w+)*|[^\w\s]", re.UNICODE)
ABBREVIATIONS = ("Mr.", "Mrs.", "Dr.", "Ltd.", "No.", "e.g.", "i.e.", "vs.")


class ChunkError(Exception):
    """Raised when the chunker must stop before writing output."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clean_ws(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    for bad, good in (
        ("\u00a0", " "),
        ("\u202f", " "),
        ("\u2009", " "),
        ("\u200b", ""),
        ("\ufeff", ""),
        ("\r", " "),
        ("\n", " "),
        ("\t", " "),
    ):
        text = text.replace(bad, good)
    return " ".join(text.split()).strip()


def normalised(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", clean_ws(value).lower()).strip()


def count_tokens(text: Any) -> int:
    """Deterministic local token estimate. It is not the Phase 5 model tokenizer."""
    return len(TOKEN_RE.findall(clean_ws(text)))


def load_embedding_tokenizer(settings: Dict[str, Any]) -> Tuple[Any, int, int]:
    """Load the exact tokenizer used by Phase 5 and return (counter, budget, model_max).

    We load the SentenceTransformer (on CPU, with no encoding) so the tokenizer
    and ``max_seq_length`` are identical to the ones in ``src/embed.py``. This
    is the single source of truth for the token budget; the local regex counter
    stays only for the documented Phase 4 size band.
    """
    model_name = clean_ws(settings["embedding_tokenizer_model"])
    budget = int(settings["max_embedding_tokens"])
    if budget <= 0:
        raise ChunkError("chunking.max_embedding_tokens must be greater than 0.")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ChunkError(
            "Phase 4 tokenizer check needs sentence-transformers. "
            "Run: python -m pip install -r requirements.txt"
        ) from exc

    try:
        model = SentenceTransformer(model_name, device="cpu")
    except Exception as exc:
        raise ChunkError(
            "Could not load the approved embedding tokenizer {!r}: {}".format(model_name, exc)
        ) from exc

    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        raise ChunkError("The approved model has no tokenizer; refusing to guess token lengths.")
    try:
        model_max = int(model.max_seq_length)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ChunkError("Could not read the model's maximum sequence length.") from exc
    if model_max <= 0:
        raise ChunkError("The model reported an invalid maximum sequence length.")
    if budget > model_max:
        raise ChunkError(
            "chunking.max_embedding_tokens ({}) exceeds the model limit ({}). "
            "Choose a safe value below the model maximum.".format(budget, model_max)
        )

    def count_embedding_tokens(text: Any) -> int:
        # add_special_tokens=True counts [CLS]/[SEP]; truncation=False means
        # long text is measured honestly instead of being silently cut.
        encoded = tokenizer(
            clean_ws(text),
            add_special_tokens=True,
            truncation=False,
            padding=False,
        )
        return len(encoded["input_ids"])

    return count_embedding_tokens, budget, model_max


def retrieval_prefix(scheme_name: Any, section_heading: Any) -> str:
    """The exact context wrapper added to every retrieval_text in Phase 4."""
    return "{} | {} | ".format(clean_ws(scheme_name), clean_ws(section_heading))


def sha256_text(text: Any) -> str:
    return hashlib.sha256(clean_ws(text).encode("utf-8")).hexdigest()


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ChunkError("Could not read JSON from {}: {}".format(path.relative_to(PROJECT_ROOT), exc))


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(tmp_name, str(path))
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def load_config() -> Tuple[List[Dict[str, str]], Dict[str, Any], str]:
    if not CONFIG_PATH.exists():
        raise ChunkError("config.yaml was not found.")
    raw_text = CONFIG_PATH.read_text(encoding="utf-8")
    try:
        raw = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ChunkError("config.yaml is not valid YAML: {}".format(exc))
    if not isinstance(raw, dict):
        raise ChunkError("config.yaml must contain a YAML mapping.")

    allowed_top_level = {"sources", "scraping", "chunking", "embedding", "vector_db", "retrieval"}
    unknown = set(raw.keys()) - allowed_top_level
    if unknown:
        raise ChunkError(
            "Unknown top-level config key(s): {}. Allowed: sources, scraping, chunking, embedding, vector_db, retrieval.".format(
                ", ".join(sorted(unknown))
            )
        )

    items = raw.get("sources")
    if not isinstance(items, list) or len(items) != 5:
        raise ChunkError("config.yaml must contain exactly five sources.")

    sources: List[Dict[str, str]] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise ChunkError("Source #{} in config.yaml is not a mapping.".format(index))
        if set(item.keys()) != {"id", "scheme_name", "file_id", "url"}:
            raise ChunkError(
                "Source #{} must contain exactly id, scheme_name, file_id and url.".format(index)
            )
        cleaned = {key: clean_ws(item[key]) for key in ("id", "scheme_name", "file_id", "url")}
        if not all(cleaned.values()):
            raise ChunkError("Source #{} has an empty required field.".format(index))
        sources.append(cleaned)

    approved_by_id = {item["id"]: item for item in APPROVED_SOURCES}
    if [item["id"] for item in sources] != [item["id"] for item in APPROVED_SOURCES]:
        raise ChunkError("config.yaml source IDs/order must be exactly S1, S2, S3, S4, S5.")
    for item in sources:
        approved = approved_by_id[item["id"]]
        for key in ("scheme_name", "file_id", "url"):
            if item[key] != approved[key]:
                raise ChunkError(
                    "config.yaml {} '{}' does not match the approved value.".format(item["id"], key)
                )

    settings = raw.get("chunking")
    if not isinstance(settings, dict):
        raise ChunkError("config.yaml must contain a 'chunking' mapping.")
    missing = [key for key in REQUIRED_CHUNK_KEYS if key not in settings]
    if missing:
        raise ChunkError("chunking config is missing: {}.".format(", ".join(missing)))

    normalised_settings = dict(settings)
    for key in ("target_min_tokens", "target_max_tokens", "soft_max_tokens", "overlap_tokens", "id_length"):
        try:
            normalised_settings[key] = int(settings[key])
        except (TypeError, ValueError):
            raise ChunkError("chunking.{} must be an integer.".format(key))
    try:
        normalised_settings["max_embedding_tokens"] = int(settings["max_embedding_tokens"])
    except (TypeError, ValueError):
        raise ChunkError("chunking.max_embedding_tokens must be an integer.")
    if clean_ws(settings["embedding_tokenizer_model"]) != APPROVED_EMBEDDING_MODEL:
        raise ChunkError(
            "chunking.embedding_tokenizer_model must be {!r}.".format(APPROVED_EMBEDDING_MODEL)
        )
    normalised_settings["embedding_tokenizer_model"] = clean_ws(settings["embedding_tokenizer_model"])
    for key in ("allow_short_atomic_sections", "allow_long_atomic_facts", "split_structured_tables_by_row"):
        if not isinstance(settings[key], bool):
            raise ChunkError("chunking.{} must be true or false.".format(key))
    if not isinstance(settings["structured_table_sections"], list):
        raise ChunkError("chunking.structured_table_sections must be a list.")
    exclusions = settings["excluded_sections"]
    if not isinstance(exclusions, list):
        raise ChunkError("chunking.excluded_sections must be a list.")
    for index, item in enumerate(exclusions, start=1):
        if not isinstance(item, dict):
            raise ChunkError("chunking.excluded_sections #{} is not a mapping.".format(index))
        if not all(clean_ws(item.get(key)) for key in ("source_id", "heading", "reason")):
            raise ChunkError(
                "chunking.excluded_sections #{} needs source_id, heading and reason.".format(index)
            )

    if not (0 < normalised_settings["target_min_tokens"] <= normalised_settings["target_max_tokens"]):
        raise ChunkError("Chunk targets must satisfy 0 < target_min_tokens <= target_max_tokens.")
    if normalised_settings["soft_max_tokens"] < normalised_settings["target_max_tokens"]:
        raise ChunkError("soft_max_tokens must be at least target_max_tokens.")
    if not (0 <= normalised_settings["overlap_tokens"] <= 40):
        raise ChunkError("overlap_tokens must be between 0 and 40.")
    if not (8 <= normalised_settings["id_length"] <= 64):
        raise ChunkError("id_length must be between 8 and 64.")

    return sources, normalised_settings, hashlib.sha256(raw_text.encode("utf-8")).hexdigest()


def make_chunk_id(
    source_id: str,
    file_id: str,
    section_heading: str,
    chunk_index: int,
    text: str,
    id_length: int,
) -> str:
    """Deterministic ID; the verifier repeats this exact function independently."""
    basis = "\x1f".join(
        [source_id, file_id, clean_ws(section_heading), str(chunk_index), normalised(text)]
    )
    return hashlib.sha256(basis.encode("utf-8")).hexdigest()[:id_length]


def split_sentences(text: str) -> List[str]:
    parts = [part.strip() for part in SENTENCE_BOUNDARY_RE.split(text) if part.strip()]
    merged: List[str] = []
    for part in parts:
        if merged and any(merged[-1].endswith(abbr) for abbr in ABBREVIATIONS):
            merged[-1] = merged[-1] + " " + part
        else:
            merged.append(part)
    return merged


def make_unit(text: str, reason: str) -> Dict[str, Any]:
    text = clean_ws(text)
    return {"text": text, "reason": reason, "overlap_text": ""}


def units_from_plain_text(text: str) -> List[Dict[str, Any]]:
    """Split text on known labels first, then sentences only if still huge."""
    text = clean_ws(text)
    if not text:
        return []

    matches = list(LABEL_BOUNDARY_RE.finditer(text))
    raw_units: List[Dict[str, Any]] = []
    if matches:
        if matches[0].start() > 0:
            lead = text[: matches[0].start()].strip()
            if lead:
                raw_units.append(make_unit(lead, "label_boundary"))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            segment = text[match.start() : end].strip()
            if segment:
                raw_units.append(make_unit(segment, "label_boundary"))
    else:
        raw_units = [make_unit(segment, "sentence_boundary") for segment in split_sentences(text)]

    return raw_units


def render_table_row(row: Dict[str, Any], columns: Sequence[str]) -> str:
    """Render one cleaned table row without changing any value."""
    pieces: List[str] = []
    for column in columns:
        value = row.get(column)
        if value is None or clean_ws(value) == "":
            continue
        pieces.append("{}: {}".format(column, clean_ws(value)))
    return "; ".join(pieces)


def render_label_row(row: Dict[str, Any]) -> str:
    values = [clean_ws(value) for value in (row.get("values") or []) if clean_ws(value)]
    return "{}: {}".format(clean_ws(row.get("label")), "; ".join(values))


def config_exclusion_reason(source_id: str, heading: str, settings: Dict[str, Any]) -> Optional[str]:
    """Return the documented reason if config excludes this source section."""
    wanted = normalised(heading)
    for item in settings["excluded_sections"]:
        if clean_ws(item.get("source_id")) != source_id:
            continue
        candidate = clean_ws(item.get("heading"))
        if candidate == heading or normalised(candidate) == wanted:
            return clean_ws(item.get("reason"))
    return None


def units_for_section(section: Dict[str, Any], settings: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return atomic text units for one cleaned section."""
    heading = clean_ws(section.get("heading"))
    text = clean_ws(section.get("text"))
    if not heading:
        raise ChunkError("A cleaned section has no heading.")

    table = section.get("table")
    if (
        settings["split_structured_tables_by_row"]
        and isinstance(table, dict)
        and heading in settings["structured_table_sections"]
    ):
        rows = table.get("rows")
        columns = table.get("columns")
        if not isinstance(rows, list) or not isinstance(columns, list) or not rows:
            raise ChunkError("Section {!r} has a table but no usable rows/columns.".format(heading))
        units: List[Dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                raise ChunkError("Section {!r} has a non-object table row.".format(heading))
            rendered = render_table_row(row, columns)
            if rendered:
                unit = make_unit(rendered, "structured_table_row")
                unit["row_fund_name"] = clean_ws(row.get("Fund Name"))
                units.append(unit)
        return units

    label_rows = section.get("rows")
    if isinstance(label_rows, list) and label_rows:
        return [
            make_unit(render_label_row(row), "structured_label_row")
            for row in label_rows
            if isinstance(row, dict) and clean_ws(render_label_row(row))
        ]

    if not text:
        raise ChunkError("Section {!r} has no text to chunk.".format(heading))

    units = units_from_plain_text(text)
    if not units:
        raise ChunkError("Section {!r} could not be split into any units.".format(heading))
    return units


def pack_units(
    units: Sequence[Dict[str, Any]],
    settings: Dict[str, Any],
    count_embedding_tokens: Any,
    prefix: str,
) -> List[Dict[str, Any]]:
    """Group atomic units in order without crossing either size limit.

    A unit is one label/value pair, one table row, or one sentence. We never cut
    a unit in half: that could separate a rule from its condition. We only
    decide where one unit ends and the next chunk begins. The decision uses the
    REAL embedding tokenizer, including the scheme/section wrapper.
    """
    budget = int(settings["max_embedding_tokens"])

    def validate(text: str, label: str) -> int:
        count = count_embedding_tokens(prefix + text)
        if count > budget:
            raise ChunkError(
                "An atomic source unit ({}) needs {} model tokens with its "
                "scheme/section context, above the safe budget of {}. It cannot "
                "be split without separating a fact from its label or condition, "
                "so no chunks were written.".format(label, count, budget)
            )
        return count

    for unit in units:
        validate(unit["text"], unit["reason"])

    # A structured table row is a complete record about one fund. Never merge
    # two rows into one chunk, even when both would fit under the token target.
    if units and all(unit["reason"] == "structured_table_row" for unit in units):
        return [
            {
                "text": unit["text"],
                "split_reason": "structured_table_row",
                "unit_count": 1,
                "row_fund_name": unit.get("row_fund_name"),
            }
            for unit in units
        ]

    groups: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = []
    current_regex_tokens = 0
    for unit in units:
        candidate = current + [unit]
        candidate_text = " ".join(item["text"] for item in candidate)
        candidate_regex = current_regex_tokens + count_tokens(unit["text"])
        too_many_regex = candidate_regex > settings["target_max_tokens"]
        too_many_model_tokens = count_embedding_tokens(prefix + candidate_text) > budget
        if current and (too_many_regex or too_many_model_tokens):
            groups.append(current)
            current = [unit]
            current_regex_tokens = count_tokens(unit["text"])
        else:
            current = candidate
            current_regex_tokens = candidate_regex
    if current:
        groups.append(current)

    packed: List[Dict[str, Any]] = []
    for group in groups:
        validate(" ".join(unit["text"] for unit in group), "packed chunk")
        reasons = {unit["reason"] for unit in group}
        if len(group) == 1 and reasons == {"structured_table_row"}:
            split_reason = "structured_table_row"
        elif len(group) == 1 and reasons == {"structured_label_row"}:
            split_reason = "structured_label_row"
        elif reasons == {"label_boundary"}:
            split_reason = "label_boundary"
        elif reasons == {"sentence_boundary"}:
            split_reason = "sentence_boundary"
        else:
            split_reason = "packed_units"
        packed.append(
            {
                "text": " ".join(unit["text"] for unit in group),
                "split_reason": split_reason,
                "unit_count": len(group),
                "row_fund_name": group[0].get("row_fund_name") if len(group) == 1 else None,
            }
        )
    return packed


def last_words(text: str, count: int) -> str:
    words = clean_ws(text).split()
    return " ".join(words[-count:]) if count > 0 else ""


def check_stage_gates(sources: Sequence[Dict[str, str]], settings: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    load_manifest = read_json(LOAD_MANIFEST_PATH)
    if not isinstance(load_manifest, dict):
        raise ChunkError("data/cleaned/load_manifest.json is not a JSON object.")
    if load_manifest.get("documents_loaded") != 5 or load_manifest.get("documents_failed") != 0:
        raise ChunkError(
            "Phase 3 did not finish cleanly. documents_loaded={}, documents_failed={}.".format(
                load_manifest.get("documents_loaded"), load_manifest.get("documents_failed")
            )
        )
    load_by_id = {
        item["source_id"]: item
        for item in (load_manifest.get("documents") or [])
        if isinstance(item, dict) and item.get("source_id")
    }
    if sorted(load_by_id.keys()) != [source["id"] for source in APPROVED_SOURCES]:
        raise ChunkError("load_manifest.json document IDs are not S1..S5.")

    scrape_manifest = read_json(SCRAPE_MANIFEST_PATH)
    if not isinstance(scrape_manifest, dict):
        raise ChunkError("data/scrape_manifest.json is not a JSON object.")
    scrape_by_id = {
        item["id"]: item
        for item in (scrape_manifest.get("results") or [])
        if isinstance(item, dict) and item.get("id")
    }

    configured_paths = {
        "input_dir": settings["input_dir"],
        "load_manifest_path": settings["load_manifest_path"],
        "output_dir": settings["output_dir"],
        "chunks_path": settings["chunks_path"],
        "chunk_manifest_path": settings["chunk_manifest_path"],
    }
    for key, value in configured_paths.items():
        path = (PROJECT_ROOT / clean_ws(value)).resolve()
        if PROJECT_ROOT not in path.parents and path != PROJECT_ROOT:
            raise ChunkError("chunking.{} points outside the project.".format(key))
    if (PROJECT_ROOT / clean_ws(settings["input_dir"])).resolve() != CLEANED_DIR:
        raise ChunkError("chunking.input_dir must be data/cleaned.")
    if (PROJECT_ROOT / clean_ws(settings["load_manifest_path"])).resolve() != LOAD_MANIFEST_PATH:
        raise ChunkError("chunking.load_manifest_path must be data/cleaned/load_manifest.json.")

    for source in sources:
        entry = load_by_id.get(source["id"])
        if not entry or entry.get("status") != "PASS":
            raise ChunkError("{} has no PASS result in load_manifest.json.".format(source["id"]))
        scrape_entry = scrape_by_id.get(source["id"])
        if not scrape_entry or scrape_entry.get("status") != "success":
            raise ChunkError("{} has no successful scrape result.".format(source["id"]))
        json_path = CLEANED_DIR / "{}.json".format(source["file_id"])
        if not json_path.exists():
            raise ChunkError("Missing cleaned JSON: data/cleaned/{}.json".format(source["file_id"]))

    return load_manifest, scrape_by_id


def build_chunks(
    sources: Sequence[Dict[str, str]],
    settings: Dict[str, Any],
    scrape_by_id: Dict[str, Dict[str, Any]],
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    int,
    int,
    int,
]:
    count_embedding_tokens, embedding_budget, model_max_tokens = load_embedding_tokenizer(settings)
    chunks: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    skipped_sections: List[Dict[str, Any]] = []
    sections_excluded: List[Dict[str, Any]] = []
    sections_total = 0

    for source in sources:
        source_id = source["id"]
        document = read_json(CLEANED_DIR / "{}.json".format(source["file_id"]))
        if not isinstance(document, dict):
            raise ChunkError("Cleaned JSON for {} is not an object.".format(source_id))
        expected_identity = {
            "source_id": source_id,
            "scheme_name": source["scheme_name"],
            "file_id": source["file_id"],
            "source_url": source["url"],
        }
        for field, expected in expected_identity.items():
            if document.get(field) != expected:
                raise ChunkError(
                    "{} field '{}' is {!r}; expected {!r}.".format(
                        source_id, field, document.get(field), expected
                    )
                )
        scrape_entry = scrape_by_id[source_id]
        scraped_at = clean_ws(document.get("scraped_at_utc"))
        if scraped_at != clean_ws(scrape_entry.get("retrieved_at_utc")):
            raise ChunkError("{} scraped_at_utc does not match the actual retrieval time.".format(source_id))
        if document.get("raw_sha256") != scrape_entry.get("content_sha256"):
            raise ChunkError("{} raw_sha256 no longer matches the scrape manifest.".format(source_id))

        for excluded in document.get("excluded_sections") or []:
            if isinstance(excluded, dict):
                skipped_sections.append(
                    {
                        "source_id": source_id,
                        "heading": clean_ws(excluded.get("heading")),
                        "reason": clean_ws(excluded.get("reason")),
                        "origin": "cleaned_document",
                        "source_section": False,
                    }
                )

        sections = document.get("sections")
        if not isinstance(sections, list) or not sections:
            raise ChunkError("{} has no sections to chunk.".format(source_id))
        sections_total += len(sections)
        source_chunk_index = 0

        for section in sections:
            if not isinstance(section, dict):
                raise ChunkError("{} has a section that is not an object.".format(source_id))
            section_heading = clean_ws(section.get("heading"))
            section_number = section.get("section_number")
            exclusion_reason = config_exclusion_reason(source_id, section_heading, settings)
            if exclusion_reason:
                skipped_sections.append(
                    {
                        "source_id": source_id,
                        "heading": section_heading,
                        "reason": exclusion_reason,
                        "origin": "chunking_config",
                        "source_section": True,
                    }
                )
                sections_excluded.append(
                    {
                        "source_id": source_id,
                        "section_number": section_number,
                        "heading": section_heading,
                        "reason": exclusion_reason,
                    }
                )
                continue
            if section.get("source_id") != source_id or section.get("source_url") != source["url"]:
                raise ChunkError(
                    "{} section {!r} has mismatched source metadata.".format(source_id, section_heading)
                )

            units = units_for_section(section, settings)
            prefix = retrieval_prefix(source["scheme_name"], section_heading)
            packed = pack_units(units, settings, count_embedding_tokens, prefix)
            section_chunks: List[Dict[str, Any]] = []
            # One section can now become several chunks. Number them against
            # the count at the START of the section, not the live list, or two
            # chunks would share a chunk_index and Phase 5 would reject them.
            base_chunk_index = len(chunks)

            for section_chunk_index, group in enumerate(packed, start=1):
                source_chunk_index += 1
                text = clean_ws(group["text"])
                if not text:
                    raise ChunkError(
                        "{} section {!r} produced an empty chunk.".format(source_id, section_heading)
                    )
                token_count = count_tokens(text)
                short_chunk_reason = None
                above_target_reason = None
                long_chunk_reason = None
                if token_count < settings["target_min_tokens"]:
                    if not settings["allow_short_atomic_sections"]:
                        raise ChunkError(
                            "{} chunk in {!r} is under target and short chunks are disabled.".format(
                                source_id, section_heading
                            )
                        )
                    short_chunk_reason = "complete source section or atomic row kept intact"
                    warnings.append(
                        {
                            "source_id": source_id,
                            "section_heading": section_heading,
                            "reason": short_chunk_reason,
                            "token_count": token_count,
                        }
                    )
                elif token_count > settings["soft_max_tokens"]:
                    if not settings["allow_long_atomic_facts"]:
                        raise ChunkError(
                            "{} chunk in {!r} exceeds soft max and long facts are disabled.".format(
                                source_id, section_heading
                            )
                        )
                    long_chunk_reason = "complete condition or financial rule kept intact"
                    warnings.append(
                        {
                            "source_id": source_id,
                            "section_heading": section_heading,
                            "reason": long_chunk_reason,
                            "token_count": token_count,
                        }
                    )
                elif token_count > settings["target_max_tokens"]:
                    above_target_reason = "atomic fact or rule kept intact"

                retrieval_text = "{} | {} | {}".format(source["scheme_name"], section_heading, text)
                chunk: Dict[str, Any] = {
                    "chunk_index": base_chunk_index + section_chunk_index,
                    "source_chunk_index": source_chunk_index,
                    "section_chunk_index": section_chunk_index,
                    "source_id": source_id,
                    "source_url": source["url"],
                    "scheme_name": source["scheme_name"],
                    "section_heading": section_heading,
                    "section": section_heading,
                    "section_number": section_number,
                    "subsection": None,
                    "document_title": clean_ws(document.get("document_title")),
                    "file_id": source["file_id"],
                    "original_document_id": source["file_id"],
                    "raw_file": clean_ws(document.get("raw_file")),
                    "raw_sha256": clean_ws(document.get("raw_sha256")),
                    "loaded_at_utc": clean_ws(document.get("loaded_at_utc")),
                    "scraped_at_utc": scraped_at,
                    "retrieved_at_utc": scraped_at,
                    "text": text,
                    "source_text": text,
                    "source_segment": text,
                    "retrieval_text": retrieval_text,
                    "content_hash": "sha256:" + sha256_text(text),
                    "token_count": token_count,
                    "split_reason": group["split_reason"],
                    "short_chunk_reason": short_chunk_reason,
                    "above_target_reason": above_target_reason,
                    "long_chunk_reason": long_chunk_reason,
                    "overlap_text": "",
                    "overlap_tokens": 0,
                    "overlap_with_chunk_id": None,
                    "row_fund_name": group.get("row_fund_name"),
                    "chunker_version": clean_ws(settings["chunker_version"]),
                    "token_counter": clean_ws(settings["token_counter"]),
                }
                chunk["chunk_id"] = make_chunk_id(
                    chunk["source_id"],
                    chunk["file_id"],
                    chunk["section_heading"],
                    chunk["source_chunk_index"],
                    chunk["text"],
                    settings["id_length"],
                )
                section_chunks.append(chunk)

            # Limited overlap is used only when one long continuous section had
            # to become several chunks. Structured rows and short atomic
            # sections are independent, so they never overlap.
            can_overlap = (
                len(section_chunks) > 1
                and section_chunks[0]["split_reason"] not in ("structured_table_row", "structured_label_row")
                and settings["overlap_tokens"] > 0
            )
            if can_overlap:
                for index in range(1, len(section_chunks)):
                    current = section_chunks[index]
                    overlap = last_words(section_chunks[index - 1]["text"], settings["overlap_tokens"])
                    # Overlap is redundant context, never a new fact. Shrink it
                    # only as far as needed so the real token budget is kept.
                    while (
                        overlap
                        and count_embedding_tokens(prefix + overlap + " " + current["text"])
                        > embedding_budget
                    ):
                        words = overlap.split()
                        overlap = " ".join(words[:-1]) if len(words) > 1 else ""
                    if overlap:
                        current["overlap_text"] = overlap
                        current["overlap_tokens"] = len(overlap.split())
                        current["overlap_with_chunk_id"] = section_chunks[index - 1]["chunk_id"]
                        current["retrieval_text"] = "{} | {} | {} {}".format(
                            source["scheme_name"], section_heading, overlap, current["text"]
                        )
                    # If overlap had to shrink to nothing, retrieval_text stays
                    # the plain "scheme | section | text" value set earlier.

            for chunk in section_chunks:
                chunks.append(chunk)

    # Final whole-output audit. Every chunk, including any overlap, must fit
    # the safe budget. This check is not tied to one known bad chunk: it runs
    # on every future regeneration too.
    over_budget: List[Dict[str, Any]] = []
    for chunk in chunks:
        count = count_embedding_tokens(chunk["retrieval_text"])
        chunk["embedding_token_count"] = count
        if count > embedding_budget:
            over_budget.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "source_id": chunk["source_id"],
                    "section_heading": chunk["section_heading"],
                    "tokenizer_tokens": count,
                    "max_safe_tokens": embedding_budget,
                    "model_max_tokens": model_max_tokens,
                }
            )
    if over_budget:
        raise ChunkError(
            "{} retrieval_text input(s) exceed the safe {} token budget: {}. "
            "No chunks were written.".format(
                len(over_budget), embedding_budget, json.dumps(over_budget, sort_keys=True)
            )
        )

    return (
        chunks,
        warnings,
        skipped_sections,
        sections_excluded,
        sections_total,
        embedding_budget,
        model_max_tokens,
    )


def main() -> int:
    print("Phase 4 — section-aware, fact-preserving chunking")
    print("=" * 58)
    try:
        sources, settings, config_sha256 = load_config()
        load_manifest, scrape_by_id = check_stage_gates(sources, settings)
        (
            chunks,
            warnings,
            skipped_sections,
            sections_excluded,
            sections_total,
            embedding_budget,
            model_max_tokens,
        ) = build_chunks(sources, settings, scrape_by_id)
    except ChunkError as exc:
        print("FAIL: {}".format(exc))
        return 1

    chunks_path = PROJECT_ROOT / clean_ws(settings["chunks_path"])
    manifest_path = PROJECT_ROOT / clean_ws(settings["chunk_manifest_path"])
    output_dir = PROJECT_ROOT / clean_ws(settings["output_dir"])

    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(chunk, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for chunk in chunks
    ]
    chunks_payload = "\n".join(lines) + ("\n" if lines else "")

    chunks_by_source: Dict[str, int] = {}
    chunks_by_reason: Dict[str, int] = {}
    token_counts = [chunk["token_count"] for chunk in chunks]
    embedding_token_counts = [chunk["embedding_token_count"] for chunk in chunks]
    for chunk in chunks:
        chunks_by_source[chunk["source_id"]] = chunks_by_source.get(chunk["source_id"], 0) + 1
        reason = chunk["split_reason"]
        chunks_by_reason[reason] = chunks_by_reason.get(reason, 0) + 1

    manifest: Dict[str, Any] = {
        "chunk_manifest_version": 1,
        "chunker_version": clean_ws(settings["chunker_version"]),
        "generated_at_utc": utc_now(),
        "config_file": "config.yaml",
        "config_sha256": "sha256:" + config_sha256,
        "token_counter": clean_ws(settings["token_counter"]),
        "id_function": "sha256(source_id | file_id | section_heading | source_chunk_index | normalized_text)[:id_length]",
        "load_manifest_file": clean_ws(settings["load_manifest_path"]),
        "load_manifest_generated_at_utc": clean_ws(load_manifest.get("generated_at_utc")),
        "documents_expected": 5,
        "documents_processed": len(sources),
        "documents_failed": 0,
        "chunks_created": len(chunks),
        "chunking_settings": settings,
        "source_ids": [source["id"] for source in sources],
        "chunks_by_source": chunks_by_source,
        "chunks_by_split_reason": chunks_by_reason,
        "sections_total": sections_total,
        "sections_covered": len({(chunk["source_id"], chunk["section_number"]) for chunk in chunks}),
        "sections_excluded": sections_excluded,
        "skipped_sections": skipped_sections,
        "token_summary": {
            "min": min(token_counts) if token_counts else 0,
            "max": max(token_counts) if token_counts else 0,
            "under_target": sum(1 for value in token_counts if value < settings["target_min_tokens"]),
            "above_target": sum(1 for value in token_counts if value > settings["target_max_tokens"]),
            "above_soft_max": sum(1 for value in token_counts if value > settings["soft_max_tokens"]),
        },
        # Separate from token_summary on purpose: the verifier recomputes
        # token_summary from the regex counter and compares it exactly.
        "embedding_token_summary": {
            "model_name": clean_ws(settings["embedding_tokenizer_model"]),
            "counts_special_tokens": True,
            "includes_scheme_and_section_context": True,
            "safe_budget_tokens": embedding_budget,
            "model_max_sequence_length": model_max_tokens,
            "min": min(embedding_token_counts) if embedding_token_counts else 0,
            "max": max(embedding_token_counts) if embedding_token_counts else 0,
            "over_budget": sum(1 for value in embedding_token_counts if value > embedding_budget),
        },
        "warnings": warnings,
    }

    atomic_write_text(chunks_path, chunks_payload)
    atomic_write_text(
        manifest_path,
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )

    print("Documents processed: {}/{}".format(len(sources), 5))
    print("Sections processed: {}".format(sections_total))
    print("Sections intentionally excluded: {}".format(len(sections_excluded)))
    print("Chunks created: {}".format(len(chunks)))
    for source_id in manifest["source_ids"]:
        print("  {}: {} chunks".format(source_id, chunks_by_source.get(source_id, 0)))
    print("Short atomic chunks: {}".format(manifest["token_summary"]["under_target"]))
    print("Chunks above soft max: {}".format(manifest["token_summary"]["above_soft_max"]))
    print(
        "Real tokenizer: {} | budget {} tokens | longest retrieval_text {} tokens".format(
            clean_ws(settings["embedding_tokenizer_model"]),
            embedding_budget,
            manifest["embedding_token_summary"]["max"],
        )
    )
    print("Wrote {}".format(chunks_path.relative_to(PROJECT_ROOT)))
    print("Wrote {}".format(manifest_path.relative_to(PROJECT_ROOT)))
    print("Next: python src/verify_chunks.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
