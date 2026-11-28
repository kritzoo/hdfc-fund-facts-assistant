#!/usr/bin/env python3
"""Phase 4 chunk verifier for the HDFC Mutual Fund Facts Assistant.

This script is read-only and deliberately independent of ``src/chunk.py``.
It does not import the chunker, so a bug in the chunker cannot silently
validate itself. It re-reads config, scrape/load manifests, cleaned JSON,
chunks.jsonl and chunk_manifest.json.

WHAT IT CHECKS
--------------
1. config.yaml still has exactly five approved sources and valid chunk settings.
2. Phase 3 status, source URLs, scheme names, file IDs and real scrape times.
3. chunks.jsonl and chunk_manifest.json exist, parse and have matching counts.
4. Every chunk has unique, deterministic IDs and complete provenance.
5. Every chunk's text comes from an actual cleaned section or structured row.
6. Every cleaned section is covered; only documented exclusions may be skipped.
7. Every present fact value still appears in at least one chunk.
8. No cross-scheme chunks, no duplicate text, no raw HTML/marketing leakage.
9. Token counts match the configured local tokenizer and documented exceptions.
10. Every retrieval_text fits the safe real-tokenizer budget (special tokens
   and scheme/section context included), measured with NO truncation.

RUN
---
    cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
    source .venv/bin/activate
    python src/verify_chunks.py

Exit code 0 means no failures. Warnings are printed for review.
"""

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
SCRAPE_MANIFEST_PATH = PROJECT_ROOT / "data" / "scrape_manifest.json"
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
LOAD_MANIFEST_PATH = CLEANED_DIR / "load_manifest.json"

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

APPROVED_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

REQUIRED_CHUNK_KEYS = (
    "chunk_id",
    "source_id",
    "source_url",
    "scheme_name",
    "section_heading",
    "section",
    "section_number",
    "document_title",
    "file_id",
    "original_document_id",
    "raw_file",
    "raw_sha256",
    "scraped_at_utc",
    "retrieved_at_utc",
    "text",
    "source_text",
    "retrieval_text",
    "content_hash",
    "token_count",
    "chunk_index",
    "source_chunk_index",
    "split_reason",
    "short_chunk_reason",
    "above_target_reason",
    "long_chunk_reason",
    "overlap_text",
    "overlap_tokens",
    "overlap_with_chunk_id",
    "row_fund_name",
    "chunker_version",
    "token_counter",
)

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

BANNED_TEXT_PATTERNS = (
    "<script",
    "</script",
    "<div",
    "__next_data__",
    "application/ld+json",
    "window.__",
    "display:none",
    "access denied",
    "403 forbidden",
    "404 not found",
    "captcha",
    "return calculator",
    "compare similar funds",
    "category average",
    "annualised returns",
    "would've become",
    "holdings (",
)

VALID_SPLIT_REASONS = {
    "structured_table_row",
    "structured_label_row",
    "label_boundary",
    "sentence_boundary",
    "packed_units",
}


class Report:
    def __init__(self) -> None:
        self.entries: List[Dict[str, str]] = []

    def _add(self, level: str, source_id: str, message: str) -> None:
        self.entries.append({"level": level, "source_id": source_id, "message": message})

    def ok(self, source_id: str, message: str) -> None:
        self._add("PASS", source_id, message)

    def fail(self, source_id: str, message: str) -> None:
        self._add("FAIL", source_id, message)

    def warn(self, source_id: str, message: str) -> None:
        self._add("WARNING", source_id, message)

    def info(self, source_id: str, message: str) -> None:
        self._add("INFO", source_id, message)

    def count(self, level: str) -> int:
        return sum(1 for entry in self.entries if entry["level"] == level)

    def failures(self) -> List[Dict[str, str]]:
        return [entry for entry in self.entries if entry["level"] == "FAIL"]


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
    return len(TOKEN_RE.findall(clean_ws(text)))


def sha256_text(text: Any) -> str:
    return hashlib.sha256(clean_ws(text).encode("utf-8")).hexdigest()


def read_json(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def make_chunk_id(
    source_id: str,
    file_id: str,
    section_heading: str,
    chunk_index: int,
    text: str,
    id_length: int,
) -> str:
    """Independent copy of the chunker's deterministic ID function."""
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


def units_from_plain_text(text: str) -> List[str]:
    text = clean_ws(text)
    if not text:
        return []
    matches = list(LABEL_BOUNDARY_RE.finditer(text))
    raw: List[str] = []
    if matches:
        if matches[0].start() > 0:
            lead = text[: matches[0].start()].strip()
            if lead:
                raw.append(lead)
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            segment = text[match.start() : end].strip()
            if segment:
                raw.append(segment)
    else:
        raw = split_sentences(text)
    return [segment for segment in raw if segment]


def render_table_row(row: Dict[str, Any], columns: Sequence[str]) -> str:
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


def derive_units(section: Dict[str, Any], settings: Dict[str, Any]) -> List[str]:
    """Rebuild the exact source units a section should produce."""
    heading = clean_ws(section.get("heading"))
    text = clean_ws(section.get("text"))
    table = section.get("table")
    if (
        settings.get("split_structured_tables_by_row")
        and isinstance(table, dict)
        and heading in settings.get("structured_table_sections", [])
    ):
        rows = table.get("rows") or []
        columns = table.get("columns") or []
        return [render_table_row(row, columns) for row in rows if isinstance(row, dict)]

    label_rows = section.get("rows")
    if isinstance(label_rows, list) and label_rows:
        return [
            render_label_row(row)
            for row in label_rows
            if isinstance(row, dict) and render_label_row(row)
        ]
    return units_from_plain_text(text)


def config_exclusion_reason(source_id: str, heading: str, settings: Dict[str, Any]) -> Optional[str]:
    wanted = normalised(heading)
    for item in settings.get("excluded_sections") or []:
        if not isinstance(item, dict) or clean_ws(item.get("source_id")) != source_id:
            continue
        candidate = clean_ws(item.get("heading"))
        if candidate == heading or normalised(candidate) == wanted:
            return clean_ws(item.get("reason"))
    return None


def consumes_units(text: str, units: Sequence[str], start: int) -> Optional[int]:
    """Return the index after the contiguous units whose join equals text."""
    for end in range(len(units), start, -1):
        if text == " ".join(units[start:end]):
            return end
    return None


def check_config(report: Report) -> Tuple[List[Dict[str, str]], Dict[str, Any], Optional[Tuple[str, ...]]]:
    raw = read_json(CONFIG_PATH)
    if raw is None:
        try:
            raw_text = CONFIG_PATH.read_text(encoding="utf-8")
            raw = yaml.safe_load(raw_text)
        except (OSError, yaml.YAMLError) as exc:
            report.fail("config", "config.yaml could not be read: {}".format(exc))
            return [], {}, None
    else:
        raw_text = CONFIG_PATH.read_text(encoding="utf-8")

    if not isinstance(raw, dict):
        report.fail("config", "config.yaml is not a mapping.")
        return [], {}, None
    unknown = set(raw.keys()) - {"sources", "scraping", "chunking", "embedding", "vector_db", "retrieval"}
    if unknown:
        report.fail("config", "Unknown top-level config keys: {}.".format(", ".join(sorted(unknown))))

    items = raw.get("sources")
    if not isinstance(items, list) or len(items) != 5:
        report.fail("config", "config.yaml must contain exactly five sources.")
        return [], {}, None
    sources: List[Dict[str, str]] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict) or set(item.keys()) != {"id", "scheme_name", "file_id", "url"}:
            report.fail("config", "Source #{} has the wrong fields.".format(index))
            continue
        sources.append({key: clean_ws(item[key]) for key in ("id", "scheme_name", "file_id", "url")})
    approved_by_id = {item["id"]: item for item in APPROVED_SOURCES}
    if [item["id"] for item in sources] != [item["id"] for item in APPROVED_SOURCES]:
        report.fail("config", "Source IDs/order must be S1..S5.")
    for item in sources:
        approved = approved_by_id.get(item["id"])
        if not approved:
            continue
        for key in ("scheme_name", "file_id", "url"):
            if item[key] != approved[key]:
                report.fail("config", "{} '{}' does not match the allowlist.".format(item["id"], key))

    settings = raw.get("chunking")
    if not isinstance(settings, dict):
        report.fail("config", "config.yaml has no 'chunking' mapping.")
        return sources, {}, None
    missing = [
        key
        for key in (
            "target_min_tokens",
            "target_max_tokens",
            "soft_max_tokens",
            "overlap_tokens",
            "id_length",
            "chunker_version",
            "token_counter",
            "embedding_tokenizer_model",
            "max_embedding_tokens",
            "split_structured_tables_by_row",
            "structured_table_sections",
            "excluded_sections",
        )
        if key not in settings
    ]
    if missing:
        report.fail("config", "chunking config is missing: {}.".format(", ".join(missing)))
        return sources, dict(settings), None
    normalised_settings = dict(settings)
    for key in ("target_min_tokens", "target_max_tokens", "soft_max_tokens", "overlap_tokens", "id_length"):
        try:
            normalised_settings[key] = int(settings[key])
        except (TypeError, ValueError):
            report.fail("config", "chunking.{} must be an integer.".format(key))
    try:
        normalised_settings["max_embedding_tokens"] = int(settings.get("max_embedding_tokens"))
    except (TypeError, ValueError):
        report.fail("config", "chunking.max_embedding_tokens must be an integer.")
    if clean_ws(settings.get("embedding_tokenizer_model")) != APPROVED_EMBEDDING_MODEL:
        report.fail(
            "config",
            "chunking.embedding_tokenizer_model must be {!r}.".format(APPROVED_EMBEDDING_MODEL),
        )
    exclusions = settings.get("excluded_sections")
    if not isinstance(exclusions, list):
        report.fail("config", "chunking.excluded_sections must be a list.")
    else:
        for index, item in enumerate(exclusions, start=1):
            if not isinstance(item, dict) or not all(
                clean_ws(item.get(key)) for key in ("source_id", "heading", "reason")
            ):
                report.fail(
                    "config",
                    "chunking.excluded_sections #{} needs source_id, heading and reason.".format(index),
                )
    full_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

    # Phase 5 appends an `embedding:` section to config.yaml after Phase 4 has
    # already written the chunk manifest. Accept the exact earlier bytes too,
    # but still compare every Phase 4 setting field-by-field below. This does
    # not ignore config drift; it only tolerates the added Phase 5 block.
    marker = "\nembedding:\n"
    legacy_text = raw_text.split(marker, 1)[0] if marker in raw_text else raw_text
    legacy_hash = hashlib.sha256(legacy_text.encode("utf-8")).hexdigest()
    return sources, normalised_settings, (full_hash, legacy_hash)


def check_manifests(
    report: Report,
    sources: Sequence[Dict[str, str]],
    settings: Dict[str, Any],
    config_hashes: Optional[Tuple[str, ...]],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    scrape = read_json(SCRAPE_MANIFEST_PATH)
    load = read_json(LOAD_MANIFEST_PATH)
    if not isinstance(scrape, dict):
        report.fail("scrape_manifest", "data/scrape_manifest.json is missing or invalid.")
        scrape = {}
    if not isinstance(load, dict):
        report.fail("load_manifest", "data/cleaned/load_manifest.json is missing or invalid.")
        load = {}

    if load.get("documents_loaded") != 5 or load.get("documents_failed") != 0:
        report.fail("load_manifest", "Phase 3 did not finish cleanly.")

    scrape_by_id: Dict[str, Dict[str, Any]] = {}
    for item in scrape.get("results") or []:
        if isinstance(item, dict) and item.get("id"):
            scrape_by_id[item["id"]] = item
    load_by_id: Dict[str, Dict[str, Any]] = {}
    for item in load.get("documents") or []:
        if isinstance(item, dict) and item.get("source_id"):
            load_by_id[item["source_id"]] = item

    expected_ids = [item["id"] for item in sources]
    if sorted(scrape_by_id.keys()) != sorted(expected_ids):
        report.fail("scrape_manifest", "Scrape result IDs are not S1..S5.")
    if sorted(load_by_id.keys()) != sorted(expected_ids):
        report.fail("load_manifest", "Load result IDs are not S1..S5.")

    for source in sources:
        source_id = source["id"]
        scrape_entry = scrape_by_id.get(source_id, {})
        load_entry = load_by_id.get(source_id, {})
        if scrape_entry.get("url") != source["url"]:
            report.fail(source_id, "Scrape manifest URL does not match config.")
        if scrape_entry.get("scheme_name") != source["scheme_name"]:
            report.fail(source_id, "Scrape manifest scheme_name does not match config.")
        if scrape_entry.get("status") != "success":
            report.fail(source_id, "Scrape status is not 'success'.")
        if load_entry.get("status") != "PASS":
            report.fail(source_id, "Load status is not PASS.")
        if load_entry.get("file_id") != source["file_id"]:
            report.fail(source_id, "Load manifest file_id does not match config.")

    chunks_path = PROJECT_ROOT / clean_ws(settings.get("chunks_path", "data/chunks/chunks.jsonl"))
    manifest_path = PROJECT_ROOT / clean_ws(settings.get("chunk_manifest_path", "data/chunks/chunk_manifest.json"))
    return (
        scrape_by_id,
        load_by_id,
        {"chunks": chunks_path, "manifest": manifest_path},
        {"config_hashes": list(config_hashes or [])},
    )


def load_chunk_manifest(path: Path, report: Report) -> Optional[Dict[str, Any]]:
    if not path.exists():
        report.fail("chunk_manifest", "data/chunks/chunk_manifest.json is missing. Run python src/chunk.py first.")
        return None
    payload = read_json(path)
    if not isinstance(payload, dict):
        report.fail("chunk_manifest", "chunk_manifest.json is not a JSON object.")
        return None
    return payload


def load_chunk_rows(path: Path, report: Report) -> Optional[List[Dict[str, Any]]]:
    if not path.exists():
        report.fail("chunks", "data/chunks/chunks.jsonl is missing. Run python src/chunk.py first.")
        return None
    rows: List[Dict[str, Any]] = []
    try:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                report.fail("chunks", "Line {} of chunks.jsonl is not valid JSON: {}".format(number, exc))
                continue
            if not isinstance(item, dict):
                report.fail("chunks", "Line {} of chunks.jsonl is not an object.".format(number))
                continue
            rows.append(item)
    except OSError as exc:
        report.fail("chunks", "chunks.jsonl could not be read: {}".format(exc))
        return None
    return rows


def check_chunks(
    report: Report,
    chunks: Sequence[Dict[str, Any]],
    manifest: Dict[str, Any],
    settings: Dict[str, Any],
    sources: Sequence[Dict[str, str]],
    scrape_by_id: Dict[str, Dict[str, Any]],
    documents: Dict[str, Dict[str, Any]],
    config_hashes: Optional[Tuple[str, ...]],
) -> None:
    approved_by_id = {item["id"]: item for item in sources}
    approved_names = {item["scheme_name"] for item in APPROVED_SOURCES}
    id_length = int(settings.get("id_length", 16))

    seen_ids: Dict[str, int] = {}
    seen_text: Dict[Tuple[str, Any, str], str] = {}
    chunks_by_id: Dict[str, Dict[str, Any]] = {chunk.get("chunk_id"): chunk for chunk in chunks}
    expected_chunk_index = 1

    for chunk in chunks:
        source_id = clean_ws(chunk.get("source_id"))
        label = source_id or "unknown"
        if chunk.get("chunk_index") != expected_chunk_index:
            report.fail(
                label,
                "chunk_index {} is not the expected sequential {}.".format(
                    chunk.get("chunk_index"), expected_chunk_index
                ),
            )
        expected_chunk_index += 1
        for key in REQUIRED_CHUNK_KEYS:
            if key not in chunk:
                report.fail(label, "Chunk is missing required field '{}'.".format(key))

        chunk_id = clean_ws(chunk.get("chunk_id"))
        if not chunk_id:
            report.fail(label, "A chunk has an empty chunk_id.")
        elif chunk_id in seen_ids:
            report.fail(label, "Duplicate chunk_id {} in lines {} and {}.".format(chunk_id, seen_ids[chunk_id], chunk.get("chunk_index")))
        else:
            seen_ids[chunk_id] = chunk.get("chunk_index")

        approved = approved_by_id.get(source_id)
        if not approved:
            report.fail(label, "Chunk has unapproved source_id {!r}.".format(source_id))
            continue

        for field, expected in (
            ("source_url", approved["url"]),
            ("scheme_name", approved["scheme_name"]),
            ("file_id", approved["file_id"]),
            ("original_document_id", approved["file_id"]),
        ):
            if chunk.get(field) != expected:
                report.fail(source_id, "Chunk field '{}' is {!r}; expected {!r}.".format(field, chunk.get(field), expected))

        scrape_entry = scrape_by_id.get(source_id, {})
        document = documents.get(source_id, {})
        scraped_at = clean_ws(chunk.get("scraped_at_utc"))
        if scraped_at != clean_ws(scrape_entry.get("retrieved_at_utc")):
            report.fail(source_id, "scraped_at_utc does not match the actual retrieval timestamp.")
        if clean_ws(chunk.get("retrieved_at_utc")) != scraped_at:
            report.fail(source_id, "retrieved_at_utc alias does not match scraped_at_utc.")
        if chunk.get("raw_sha256") != scrape_entry.get("content_sha256"):
            report.fail(source_id, "raw_sha256 does not match the scrape manifest.")
        if chunk.get("raw_sha256") != document.get("raw_sha256"):
            report.fail(source_id, "raw_sha256 does not match the cleaned document.")
        if chunk.get("raw_file") != document.get("raw_file"):
            report.fail(source_id, "raw_file does not match the cleaned document.")

        text = clean_ws(chunk.get("text"))
        if not text:
            report.fail(source_id, "A chunk has empty text.")
            continue
        if chunk.get("source_text") != text or chunk.get("source_segment") != text:
            report.fail(source_id, "source_text/source_segment does not exactly match text.")
        if chunk.get("retrieval_text") != "{} | {} | {}".format(
            clean_ws(chunk.get("scheme_name")), clean_ws(chunk.get("section_heading")), text
        ):
            if not clean_ws(chunk.get("overlap_text")):
                report.fail(source_id, "retrieval_text is not scheme | section | text.")

        expected_hash = "sha256:" + sha256_text(text)
        if chunk.get("content_hash") != expected_hash:
            report.fail(source_id, "content_hash does not match the chunk text.")

        expected_id = make_chunk_id(
            source_id,
            clean_ws(chunk.get("file_id")),
            clean_ws(chunk.get("section_heading")),
            int(chunk.get("source_chunk_index", 0)),
            text,
            id_length,
        )
        if chunk_id != expected_id:
            report.fail(source_id, "chunk_id is not deterministic for its contents.")

        token_count = count_tokens(text)
        if chunk.get("token_count") != token_count:
            report.fail(
                source_id,
                "token_count {} does not match recomputed {}.".format(chunk.get("token_count"), token_count),
            )
        target_min = int(settings.get("target_min_tokens", 120))
        target_max = int(settings.get("target_max_tokens", 300))
        soft_max = int(settings.get("soft_max_tokens", 350))
        if token_count < target_min and not clean_ws(chunk.get("short_chunk_reason")):
            report.fail(source_id, "Chunk is under target with no short_chunk_reason.")
        if token_count > soft_max and not clean_ws(chunk.get("long_chunk_reason")):
            report.fail(source_id, "Chunk is above soft max with no long_chunk_reason.")
        if target_max < token_count <= soft_max and not clean_ws(chunk.get("above_target_reason")):
            report.fail(source_id, "Chunk is above target with no above_target_reason.")

        overlap_text = clean_ws(chunk.get("overlap_text"))
        if overlap_text:
            overlap_id = clean_ws(chunk.get("overlap_with_chunk_id"))
            previous = chunks_by_id.get(overlap_id)
            if not previous:
                report.fail(source_id, "overlap_with_chunk_id does not point to a real chunk.")
            elif " ".join(clean_ws(previous.get("text")).split()[-len(overlap_text.split()) :]) != overlap_text:
                report.fail(source_id, "overlap_text is not the end of the referenced chunk.")
            if int(chunk.get("overlap_tokens", 0)) > int(settings.get("overlap_tokens", 0)):
                report.fail(source_id, "overlap_tokens exceeds the configured maximum.")
            expected_retrieval = "{} | {} | {} {}".format(
                clean_ws(chunk.get("scheme_name")),
                clean_ws(chunk.get("section_heading")),
                overlap_text,
                text,
            )
            if chunk.get("retrieval_text") != expected_retrieval:
                report.fail(source_id, "retrieval_text does not include the documented overlap.")
        elif int(chunk.get("overlap_tokens", 0)) != 0:
            report.fail(source_id, "overlap_tokens is non-zero but overlap_text is empty.")

        if clean_ws(chunk.get("split_reason")) not in VALID_SPLIT_REASONS:
            report.fail(source_id, "Unknown split_reason {!r}.".format(chunk.get("split_reason")))
        if chunk.get("chunker_version") != clean_ws(settings.get("chunker_version")):
            report.fail(source_id, "chunker_version does not match config.")
        if chunk.get("token_counter") != clean_ws(settings.get("token_counter")):
            report.fail(source_id, "token_counter does not match config.")

        for pattern in BANNED_TEXT_PATTERNS:
            if pattern in text.lower():
                report.fail(source_id, "Chunk text contains banned content {!r}.".format(pattern))

        # Fund identity: a scheme chunk must not carry another approved scheme's
        # full name. S1 table chunks are checked separately below.
        if source_id != "S1":
            for other_name in approved_names:
                if other_name != approved["scheme_name"] and other_name in text:
                    report.fail(source_id, "Chunk mixes in another scheme: {!r}.".format(other_name))
        if text.count("Fund Name:") > 1:
            report.fail(source_id, "A chunk contains more than one fund row.")

        duplicate_key = (source_id, chunk.get("section_number"), text)
        if duplicate_key in seen_text and not overlap_text:
            report.fail(source_id, "Duplicate chunk text in the same section without overlap.")
        else:
            seen_text[duplicate_key] = chunk_id or "unknown"

    # S1 row names must not be combined inside one chunk.
    s1_document = documents.get("S1", {})
    row_names: List[str] = []
    for section in s1_document.get("sections") or []:
        if isinstance(section, dict) and isinstance(section.get("table"), dict):
            for row in section["table"].get("rows") or []:
                if isinstance(row, dict) and clean_ws(row.get("Fund Name")):
                    row_names.append(clean_ws(row["Fund Name"]))
    for chunk in chunks:
        if clean_ws(chunk.get("source_id")) != "S1":
            continue
        text = clean_ws(chunk.get("text"))
        found = [name for name in row_names if name in text]
        if len(found) > 1:
            report.fail("S1", "A chunk combines fund rows: {}.".format(", ".join(found)))
        if clean_ws(chunk.get("split_reason")) == "structured_table_row":
            row_name = clean_ws(chunk.get("row_fund_name"))
            if not row_name or "Fund Name: {}".format(row_name) not in text:
                report.fail("S1", "structured_table_row chunk lacks its exact Fund Name value.")

    _check_coverage(report, chunks, settings, documents)
    _check_fact_values(report, chunks, documents)
    _check_manifest(report, chunks, manifest, settings, sources, documents, config_hashes)


def _check_coverage(
    report: Report,
    chunks: Sequence[Dict[str, Any]],
    settings: Dict[str, Any],
    documents: Dict[str, Dict[str, Any]],
) -> None:
    by_section: Dict[Tuple[str, Any], List[Dict[str, Any]]] = {}
    covered_headings: Dict[str, set] = {}
    for chunk in chunks:
        key = (clean_ws(chunk.get("source_id")), chunk.get("section_number"))
        by_section.setdefault(key, []).append(chunk)
        covered_headings.setdefault(clean_ws(chunk.get("source_id")), set()).add(
            clean_ws(chunk.get("section_heading"))
        )

    for source_id, document in documents.items():
        excluded = {
            clean_ws(item.get("heading"))
            for item in (document.get("excluded_sections") or [])
            if isinstance(item, dict) and clean_ws(item.get("heading"))
        }
        for item in settings.get("excluded_sections") or []:
            if isinstance(item, dict) and clean_ws(item.get("source_id")) == source_id:
                excluded.add(clean_ws(item.get("heading")))
        for heading in covered_headings.get(source_id, set()):
            if heading in excluded:
                report.fail(source_id, "A chunk uses an explicitly excluded section: {!r}.".format(heading))
        sections = document.get("sections") or []
        for section in sections:
            if not isinstance(section, dict):
                report.fail(source_id, "A cleaned section is not an object.")
                continue
            number = section.get("section_number")
            heading = clean_ws(section.get("heading"))
            key = (source_id, number)
            section_chunks = by_section.get(key, [])
            if config_exclusion_reason(source_id, heading, settings):
                if section_chunks:
                    report.fail(
                        source_id,
                        "Explicitly excluded section {!r} (#{}) was chunked.".format(heading, number),
                    )
                continue
            if not section_chunks:
                report.fail(source_id, "Section {!r} (#{}) was not chunked.".format(heading, number))
                continue
            for chunk in section_chunks:
                if clean_ws(chunk.get("section_heading")) != heading:
                    report.fail(
                        source_id,
                        "Chunk section_heading {!r} does not match cleaned heading {!r}.".format(
                            clean_ws(chunk.get("section_heading")), heading
                        ),
                    )
            units = derive_units(section, settings)
            if not units:
                report.fail(source_id, "Section {!r} has no source units to verify.".format(heading))
                continue
            cursor = 0
            ordered = sorted(section_chunks, key=lambda item: int(item.get("section_chunk_index", 0)))
            for chunk in ordered:
                end = consumes_units(clean_ws(chunk.get("text")), units, cursor)
                if end is None:
                    report.fail(
                        source_id,
                        "Chunk text for section {!r} is not an exact join of source units.".format(heading),
                    )
                    break
                cursor = end
            else:
                if cursor != len(units):
                    report.fail(
                        source_id,
                        "Section {!r} is only partly covered ({} of {} units).".format(
                            heading, cursor, len(units)
                        ),
                    )


def _check_fact_values(
    report: Report,
    chunks: Sequence[Dict[str, Any]],
    documents: Dict[str, Dict[str, Any]],
) -> None:
    corpus: Dict[str, str] = {}
    for chunk in chunks:
        source_id = clean_ws(chunk.get("source_id"))
        corpus[source_id] = (corpus.get(source_id, "") + "\n" + clean_ws(chunk.get("text"))).strip()

    for source_id, document in documents.items():
        facts = document.get("facts") or {}
        for name, record in facts.items():
            if not isinstance(record, dict) or record.get("status") != "present":
                continue
            value = clean_ws(record.get("value"))
            if not value:
                report.fail(source_id, "Fact '{}' is present but empty in cleaned JSON.".format(name))
                continue
            components = value.split("; ") if "; " in value else [value]
            for component in components:
                component = clean_ws(component)
                if component and component not in corpus.get(source_id, ""):
                    report.fail(
                        source_id,
                        "Present fact '{}' value is missing from all chunks: {!r}.".format(name, component),
                    )


def _check_manifest(
    report: Report,
    chunks: Sequence[Dict[str, Any]],
    manifest: Dict[str, Any],
    settings: Dict[str, Any],
    sources: Sequence[Dict[str, str]],
    documents: Dict[str, Dict[str, Any]],
    config_hashes: Optional[Tuple[str, ...]],
) -> None:
    if manifest.get("documents_expected") != 5:
        report.fail("chunk_manifest", "documents_expected must be 5.")
    if manifest.get("documents_processed") != len(sources):
        report.fail("chunk_manifest", "documents_processed does not match config.")
    if manifest.get("documents_failed") != 0:
        report.fail("chunk_manifest", "documents_failed must be 0.")
    if manifest.get("chunks_created") != len(chunks):
        report.fail(
            "chunk_manifest",
            "chunks_created {} does not match {} JSONL rows.".format(
                manifest.get("chunks_created"), len(chunks)
            ),
        )
    if manifest.get("source_ids") != [item["id"] for item in sources]:
        report.fail("chunk_manifest", "source_ids do not match config order.")

    manifest_settings = manifest.get("chunking_settings")
    if not isinstance(manifest_settings, dict):
        report.fail("chunk_manifest", "chunking_settings is missing.")
    else:
        for key, expected in settings.items():
            if manifest_settings.get(key) != expected:
                report.fail("chunk_manifest", "chunking_settings.{} does not match config.".format(key))

    if config_hashes:
        accepted = {"sha256:" + value for value in config_hashes}
        if manifest.get("config_sha256") not in accepted:
            report.fail("chunk_manifest", "config_sha256 does not match config.yaml.")
    if manifest.get("chunker_version") != clean_ws(settings.get("chunker_version")):
        report.fail("chunk_manifest", "chunker_version does not match config.")
    if manifest.get("token_counter") != clean_ws(settings.get("token_counter")):
        report.fail("chunk_manifest", "token_counter does not match config.")

    actual_by_source: Dict[str, int] = {}
    actual_by_reason: Dict[str, int] = {}
    token_counts: List[int] = []
    for chunk in chunks:
        source_id = clean_ws(chunk.get("source_id"))
        actual_by_source[source_id] = actual_by_source.get(source_id, 0) + 1
        reason = clean_ws(chunk.get("split_reason"))
        actual_by_reason[reason] = actual_by_reason.get(reason, 0) + 1
        token_counts.append(int(chunk.get("token_count", 0)))
    if manifest.get("chunks_by_source") != actual_by_source:
        report.fail("chunk_manifest", "chunks_by_source does not match JSONL.")
    if manifest.get("chunks_by_split_reason") != actual_by_reason:
        report.fail("chunk_manifest", "chunks_by_split_reason does not match JSONL.")

    sections_total = sum(len(doc.get("sections") or []) for doc in documents.values())
    if manifest.get("sections_total") != sections_total:
        report.fail("chunk_manifest", "sections_total does not match cleaned documents.")

    expected_excluded_sections = set()
    for source_id, document in documents.items():
        for section in document.get("sections") or []:
            if not isinstance(section, dict):
                continue
            heading = clean_ws(section.get("heading"))
            reason = config_exclusion_reason(source_id, heading, settings)
            if reason:
                expected_excluded_sections.add(
                    (source_id, section.get("section_number"), heading, reason)
                )
    expected_covered = sections_total - len(expected_excluded_sections)
    covered_sections = len({(clean_ws(c.get("source_id")), c.get("section_number")) for c in chunks})
    if manifest.get("sections_covered") != expected_covered:
        report.fail(
            "chunk_manifest",
            "sections_covered should be {} after documented exclusions; manifest says {}.".format(
                expected_covered, manifest.get("sections_covered")
            ),
        )
    actual_excluded_sections = set()
    for item in manifest.get("sections_excluded") or []:
        if isinstance(item, dict):
            actual_excluded_sections.add(
                (
                    clean_ws(item.get("source_id")),
                    item.get("section_number"),
                    clean_ws(item.get("heading")),
                    clean_ws(item.get("reason")),
                )
            )
    if actual_excluded_sections != expected_excluded_sections:
        report.fail(
            "chunk_manifest",
            "sections_excluded must list exactly the config-excluded source sections.",
        )

    expected_summary = {
        "min": min(token_counts) if token_counts else 0,
        "max": max(token_counts) if token_counts else 0,
        "under_target": sum(1 for value in token_counts if value < int(settings.get("target_min_tokens", 120))),
        "above_target": sum(1 for value in token_counts if value > int(settings.get("target_max_tokens", 300))),
        "above_soft_max": sum(1 for value in token_counts if value > int(settings.get("soft_max_tokens", 350))),
    }
    if manifest.get("token_summary") != expected_summary:
        report.fail("chunk_manifest", "token_summary does not match JSONL.")

    embed_summary = manifest.get("embedding_token_summary")
    if not isinstance(embed_summary, dict):
        report.fail("chunk_manifest", "embedding_token_summary is missing.")
    else:
        if embed_summary.get("model_name") != settings.get("embedding_tokenizer_model"):
            report.fail("chunk_manifest", "embedding_token_summary.model_name does not match config.")
        if embed_summary.get("safe_budget_tokens") != settings.get("max_embedding_tokens"):
            report.fail("chunk_manifest", "embedding_token_summary.safe_budget_tokens does not match config.")
        if embed_summary.get("counts_special_tokens") is not True:
            report.fail("chunk_manifest", "embedding_token_summary must count special tokens.")
        if embed_summary.get("includes_scheme_and_section_context") is not True:
            report.fail("chunk_manifest", "embedding_token_summary must include scheme/section context.")
        if embed_summary.get("over_budget") != 0:
            report.fail("chunk_manifest", "embedding_token_summary records over-budget chunks.")
        recorded_counts = [int(chunk.get("embedding_token_count", 0)) for chunk in chunks]
        if recorded_counts and embed_summary.get("max") != max(recorded_counts):
            report.fail("chunk_manifest", "embedding_token_summary.max does not match JSONL.")

    expected_skipped = set()
    for source_id, document in documents.items():
        for item in document.get("excluded_sections") or []:
            if isinstance(item, dict):
                expected_skipped.add(
                    (
                        source_id,
                        clean_ws(item.get("heading")),
                        clean_ws(item.get("reason")),
                        "cleaned_document",
                        False,
                    )
                )
    for item in settings.get("excluded_sections") or []:
        if isinstance(item, dict):
            expected_skipped.add(
                (
                    clean_ws(item.get("source_id")),
                    clean_ws(item.get("heading")),
                    clean_ws(item.get("reason")),
                    "chunking_config",
                    True,
                )
            )
    actual_skipped = set()
    for item in manifest.get("skipped_sections") or []:
        if isinstance(item, dict):
            actual_skipped.add(
                (
                    clean_ws(item.get("source_id")),
                    clean_ws(item.get("heading")),
                    clean_ws(item.get("reason")),
                    clean_ws(item.get("origin")),
                    bool(item.get("source_section")),
                )
            )
    if actual_skipped != expected_skipped:
        report.fail(
            "chunk_manifest",
            "skipped_sections must list exactly the documented exclusions from cleaned JSON and chunking config.",
        )


def check_embedding_token_budget(
    report: Report, chunks: Sequence[Dict[str, Any]], settings: Dict[str, Any]
) -> None:
    """Independently measure every retrieval_text with the Phase 5 tokenizer.

    This is deliberately a separate check: a chunker bug must not be able to
    validate itself. It loads the same approved model tokenizer, counts with
    special tokens and NO truncation, and compares against the configured
    safe budget. It never edits any artifact.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        report.fail("tokenizer", "sentence-transformers is not installed; cannot verify token budget.")
        return

    model_name = clean_ws(settings.get("embedding_tokenizer_model"))
    budget = int(settings.get("max_embedding_tokens", 0))
    if budget <= 0:
        report.fail("tokenizer", "chunking.max_embedding_tokens must be greater than 0.")
        return

    try:
        model = SentenceTransformer(model_name, device="cpu")
    except Exception as exc:
        report.fail("tokenizer", "Could not load the approved tokenizer: {}".format(exc))
        return
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        report.fail("tokenizer", "The approved model has no tokenizer.")
        return
    try:
        model_max = int(model.max_seq_length)
    except (AttributeError, TypeError, ValueError):
        report.fail("tokenizer", "Could not read the model maximum sequence length.")
        return
    if budget > model_max:
        report.fail(
            "tokenizer",
            "Safe budget {} exceeds the model maximum {}.".format(budget, model_max),
        )

    counts: List[int] = []
    oversized: List[str] = []
    for chunk in chunks:
        chunk_id = clean_ws(chunk.get("chunk_id")) or "unknown"
        try:
            encoded = tokenizer(
                clean_ws(chunk.get("retrieval_text")),
                add_special_tokens=True,
                truncation=False,
                padding=False,
            )
            count = len(encoded["input_ids"])
        except Exception as exc:
            report.fail("tokenizer", "Could not tokenize chunk {}: {}".format(chunk_id, exc))
            return
        counts.append(count)

        recorded = chunk.get("embedding_token_count")
        if isinstance(recorded, int) and recorded != count:
            report.fail(
                "tokenizer",
                "Chunk {} records embedding_token_count {}, recomputed {}.".format(
                    chunk_id, recorded, count
                ),
            )
        if count > budget:
            oversized.append("{} ({})".format(chunk_id, count))

    if oversized:
        report.fail(
            "tokenizer",
            "{} retrieval_text input(s) exceed the safe {} token budget: {}.".format(
                len(oversized), budget, ", ".join(oversized)
            ),
        )
        return
    report.ok(
        "tokenizer",
        "All {} retrieval_text inputs fit the safe {} token budget "
        "(shortest {}, longest {}, model maximum {}).".format(
            len(counts),
            budget,
            min(counts) if counts else 0,
            max(counts) if counts else 0,
            model_max,
        ),
    )


def main() -> int:
    print("Phase 4 — chunk verification")
    print("=" * 58)
    report = Report()
    sources, settings, config_hashes = check_config(report)
    scrape_by_id, load_by_id, paths, _ = check_manifests(report, sources, settings, config_hashes)
    chunk_manifest = load_chunk_manifest(paths["manifest"], report)
    chunks = load_chunk_rows(paths["chunks"], report)

    documents: Dict[str, Dict[str, Any]] = {}
    if sources:
        for source in sources:
            path = CLEANED_DIR / "{}.json".format(source["file_id"])
            document = read_json(path)
            if not isinstance(document, dict):
                report.fail(source["id"], "Cleaned JSON is missing or invalid: {}".format(path.name))
                continue
            documents[source["id"]] = document

    if chunks is not None and chunk_manifest is not None and settings:
        check_chunks(
            report,
            chunks,
            chunk_manifest,
            settings,
            sources,
            scrape_by_id,
            documents,
            config_hashes,
        )
    elif chunks is not None:
        report.fail("chunks", "Verification cannot continue without valid config and manifest.")

    if chunks and settings:
        check_embedding_token_budget(report, chunks, settings)

    print("Chunks checked: {}".format(len(chunks) if chunks is not None else 0))
    print("Documents checked: {}".format(len(documents)))
    print("PASS:       {}".format(report.count("PASS")))
    print("FAIL:       {}".format(report.count("FAIL")))
    print("WARNINGS:   {}".format(report.count("WARNING")))
    print("INFO:       {}".format(report.count("INFO")))
    for entry in report.entries:
        if entry["level"] != "INFO":
            print(entry)
    if report.failures():
        print("RESULT: FAIL — fix the issues above before Phase 5.")
        return 1
    print("RESULT: PASS — chunks are traceable to the cleaned sources.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
