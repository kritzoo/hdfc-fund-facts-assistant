#!/usr/bin/env python3
"""Phase 3 load verifier for the HDFC Mutual Fund Facts Assistant.

This script is deliberately read-only and independent of ``src/load.py``.
It re-reads config.yaml, the scrape manifest, the cleaned JSON/TXT files, and
the raw HTML. It does not import the loader, so a bug or a bad edit in the
loader cannot silently validate itself.

WHAT IT CHECKS
--------------
1. config.yaml still lists exactly the five approved URLs and file IDs.
2. The scrape manifest is intact and each raw HTML file still matches its
   recorded SHA-256 and byte size (nothing was edited after scraping).
3. Five cleaned JSON documents and five cleaned TXT documents exist.
4. Every document is traceable to its source URL, source ID, raw file, and
   actual scrape timestamp.
5. Sections are non-empty, numbered, uniquely headed, and carry provenance.
6. Required facts are present, missing fields are honestly recorded, and every
   present fact value can be found in the visible raw HTML. This last check is
   what proves a value was not filled in from memory or from unrelated data.
7. Scheme documents are not mixed: titles and scheme-specific fact triples are
   unique, and the ELSS lock-in appears only on S4.
8. Performance/return-comparison leakage and access-error text are absent.
9. Duplicate content is reported (within a document and across documents).

RUN
---
    cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
    source .venv/bin/activate
    python src/verify_load.py

Exit code 0 means no failures. Warnings and informational notes do not change
the exit code; they are printed for review.
"""

import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml
from bs4 import BeautifulSoup, Tag

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
SCRAPE_MANIFEST_PATH = PROJECT_ROOT / "data" / "scrape_manifest.json"
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
LOAD_MANIFEST_PATH = CLEANED_DIR / "load_manifest.json"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Independent hard-coded allowlist. This must be checked again here so that a
# changed config.yaml cannot quietly add a sixth source or swap a URL.
APPROVED_SOURCES: Tuple[Dict[str, str], ...] = (
    {
        "id": "S1",
        "scheme_name": "HDFC Mutual Fund AMC Overview",
        "file_id": "s1_hdfc_amc_overview",
        "url": "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
        "page_type": "amc_overview",
        "title_marker": "HDFC Mutual Fund",
    },
    {
        "id": "S2",
        "scheme_name": "HDFC Large Cap Fund Direct Growth",
        "file_id": "s2_hdfc_large_cap_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
        "page_type": "scheme",
        "title_marker": "Large Cap",
    },
    {
        "id": "S3",
        "scheme_name": "HDFC Flexi Cap Direct Plan Growth",
        "file_id": "s3_hdfc_flexi_cap_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
        "page_type": "scheme",
        "title_marker": "Flexi Cap",
    },
    {
        "id": "S4",
        "scheme_name": "HDFC ELSS Tax Saver Fund Direct Plan Growth",
        "file_id": "s4_hdfc_elss_tax_saver_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
        "page_type": "scheme",
        "title_marker": "ELSS",
    },
    {
        "id": "S5",
        "scheme_name": "HDFC Mid Cap Fund Direct Growth",
        "file_id": "s5_hdfc_mid_cap_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        "page_type": "scheme",
        "title_marker": "Mid Cap",
    },
)

SOURCE_KEYS = {"id", "scheme_name", "file_id", "url"}

REQUIRED_SCHEME_FACTS = (
    "scheme_name",
    "category",
    "sub_category",
    "riskometer_level",
    "expense_ratio",
    "min_sip",
    "exit_load",
    "aum",
    "nav_value",
    "benchmark",
)

REQUIRED_AMC_FACTS = (
    "amc_name",
    "aum",
    "number_of_schemes",
    "amc_incorporation_date",
    "total_aum",
)

EXPECTED_SCHEME_SECTIONS = (
    "Scheme identity and classification",
    "Key fund facts",
    "Minimum investment amounts",
    "Exit load, stamp duty and tax",
    "Benchmark",
    "About the scheme and investment objective",
)

EXPECTED_AMC_SECTIONS = (
    "AMC overview",
    "List of HDFC Mutual Fund in India",
    "Key information about HDFC Mutual Fund",
)

SCHEME_TRACE_FIELDS = (
    "scheme_name",
    "riskometer_level",
    "lock_in",
    "nav_as_of",
    "nav_value",
    "aum",
    "expense_ratio",
    "min_sip",
    "min_first_investment",
    "min_second_investment",
    "exit_load",
    "stamp_duty",
    "tax_implication",
    "benchmark",
)

AMC_TRACE_FIELDS = (
    "amc_name",
    "aum",
    "number_of_schemes",
    "amc_age",
    "asset_management_company",
    "amc_incorporation_date",
    "sponsor_name",
    "trustee_organisation",
    "trustees",
    "cio",
    "md",
    "ceo",
    "compliance_officer",
    "investor_service_officer",
    "total_aum",
    "address",
)

BANNED_TEXT_PATTERNS = (
    "access denied",
    "403 forbidden",
    "404 not found",
    "request blocked",
    "unusual traffic",
    "enable javascript",
    "captcha",
    "__next_data__",
    "application/ld+json",
    "window.__",
    "display:none",
    "rodal",
)

PERFORMANCE_LEAK_PATTERNS = (
    "1y returns",
    "3y returns",
    "5y returns",
    "7y returns",
    "10y returns",
    "annualised returns",
    "category average",
    "return calculator",
    "would've become",
    "compare similar funds",
    "holdings (",
)


class Report:
    """Collects FAIL / WARNING / INFO entries with an optional source id."""

    def __init__(self) -> None:
        self.entries: List[Dict[str, Any]] = []

    def _add(self, level: str, source_id: Optional[str], message: str) -> None:
        self.entries.append({"level": level, "source_id": source_id, "message": message})

    def fail(self, source_id: Optional[str], message: str) -> None:
        self._add("FAIL", source_id, message)

    def warn(self, source_id: Optional[str], message: str) -> None:
        self._add("WARNING", source_id, message)

    def info(self, source_id: Optional[str], message: str) -> None:
        self._add("INFO", source_id, message)

    def level_count(self, level: str, source_id: Any = "any") -> int:
        if source_id == "any":
            return sum(1 for entry in self.entries if entry["level"] == level)
        return sum(
            1
            for entry in self.entries
            if entry["level"] == level and entry["source_id"] == source_id
        )

    def failures(self) -> List[Dict[str, Any]]:
        return [entry for entry in self.entries if entry["level"] == "FAIL"]

    def warnings(self) -> List[Dict[str, Any]]:
        return [entry for entry in self.entries if entry["level"] == "WARNING"]

    def infos(self) -> List[Dict[str, Any]]:
        return [entry for entry in self.entries if entry["level"] == "INFO"]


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


def text_of(node: Optional[Tag]) -> str:
    if node is None:
        return ""
    return clean_ws(node.get_text(" ", strip=True))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parsed_amount(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = clean_ws(value).replace("₹", "").replace(",", "")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def normalised(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", clean_ws(value).lower()).strip()


def read_json(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def remove_non_content(scope: Tag) -> None:
    for node in list(scope.find_all(["script", "style", "noscript", "template", "svg", "iframe"])):
        node.decompose()
    for node in list(scope.find_all(attrs={"style": True})):
        # A hidden parent may already have been removed in this same loop.
        # BeautifulSoup clears the attributes of decomposed descendants, so
        # skip them instead of calling get() on a dead node.
        if node.attrs is None:
            continue
        style = clean_ws(node.get("style", "")).replace(" ", "").lower()
        if "display:none" in style or "visibility:hidden" in style:
            node.decompose()
    for node in list(scope.select('[class*="rodal"]')):
        node.decompose()


def visible_corpus(source: Dict[str, str], html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    if source["page_type"] == "amc_overview":
        title_tag = None
        for candidate in soup.find_all("h1"):
            classes = " ".join(candidate.get("class", []))
            if "amcMainPage_heading" in classes:
                title_tag = candidate
                break
        if title_tag is None:
            title_tag = soup.find("h1")
        if title_tag is None:
            return ""
        root = title_tag
        while root.parent is not None:
            classes = root.get("class", [])
            if "layout-main" in classes and "width100" in classes:
                break
            root = root.parent
    else:
        root = soup.select_one("div.pw14ContentWrapper")
        if root is None:
            root = soup.find("h1")
        if root is None:
            return ""
    remove_non_content(root)
    return text_of(root)


def check_config(report: Report) -> List[Dict[str, str]]:
    if not CONFIG_PATH.exists():
        report.fail("config", "config.yaml is missing.")
        return [dict(item) for item in APPROVED_SOURCES]

    try:
        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        report.fail("config", "config.yaml could not be read as YAML: {}".format(exc))
        return [dict(item) for item in APPROVED_SOURCES]

    if not isinstance(raw, dict):
        report.fail("config", "config.yaml is not a mapping.")
        return [dict(item) for item in APPROVED_SOURCES]

    unknown = set(raw.keys()) - {"sources", "scraping", "chunking", "embedding", "vector_db", "retrieval"}
    if unknown:
        report.fail("config", "Unknown top-level config keys: {}.".format(", ".join(sorted(unknown))))
    if not isinstance(raw.get("scraping"), dict):
        report.fail("config", "config.yaml has no 'scraping' mapping.")

    items = raw.get("sources")
    if not isinstance(items, list) or len(items) != 5:
        report.fail("config", "config.yaml must contain exactly five sources.")
        return [dict(item) for item in APPROVED_SOURCES]

    config_sources: List[Dict[str, str]] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            report.fail("config", "Source #{} is not a mapping.".format(index))
            continue
        if set(item.keys()) != SOURCE_KEYS:
            report.fail(
                "config",
                "Source #{} must contain exactly id, scheme_name, file_id and url.".format(index),
            )
            continue
        cleaned = {key: clean_ws(item[key]) for key in SOURCE_KEYS}
        if not all(cleaned.values()):
            report.fail("config", "Source #{} has an empty required field.".format(index))
            continue
        config_sources.append(cleaned)

    if len(config_sources) != 5:
        return [dict(item) for item in APPROVED_SOURCES]

    if [item["id"] for item in config_sources] != [item["id"] for item in APPROVED_SOURCES]:
        report.fail("config", "Source IDs/order must be exactly S1, S2, S3, S4, S5.")
        return [dict(item) for item in APPROVED_SOURCES]

    approved_by_id = {item["id"]: item for item in APPROVED_SOURCES}
    for item in config_sources:
        approved = approved_by_id[item["id"]]
        for key in ("scheme_name", "file_id", "url"):
            if item[key] != approved[key]:
                report.fail(
                    "config",
                    "config.yaml {} '{}' does not match the approved value.".format(item["id"], key),
                )
    return [{**approved_by_id[item["id"]], **item} for item in config_sources]


def check_scrape_manifest(
    report: Report, sources: List[Dict[str, str]]
) -> Dict[str, Dict[str, Any]]:
    payload = read_json(SCRAPE_MANIFEST_PATH)
    if payload is None:
        report.fail("scrape_manifest", "data/scrape_manifest.json is missing or invalid JSON.")
        return {}
    if not isinstance(payload, dict):
        report.fail("scrape_manifest", "data/scrape_manifest.json is not a JSON object.")
        return {}
    if payload.get("approved_source_count") != 5:
        report.fail("scrape_manifest", "approved_source_count must be 5.")
    if not payload.get("generated_at_utc"):
        report.fail("scrape_manifest", "generated_at_utc is missing.")

    summary = payload.get("summary")
    if not isinstance(summary, dict) or summary.get("succeeded") != 5:
        report.fail("scrape_manifest", "summary.succeeded must be 5.")

    results = payload.get("results")
    if not isinstance(results, list) or len(results) != 5:
        report.fail("scrape_manifest", "results must contain exactly five entries.")
        return {}

    by_id: Dict[str, Dict[str, Any]] = {}
    for result in results:
        if not isinstance(result, dict) or not result.get("id"):
            report.fail("scrape_manifest", "A result entry is missing its id.")
            continue
        if result["id"] in by_id:
            report.fail("scrape_manifest", "Duplicate result id {}.".format(result["id"]))
        by_id[result["id"]] = result

    expected_ids = [source["id"] for source in sources]
    if sorted(by_id.keys()) != sorted(expected_ids):
        report.fail(
            "scrape_manifest",
            "Result IDs do not match the approved IDs (got {}).".format(sorted(by_id.keys())),
        )
        return {}

    for source in sources:
        result = by_id[source["id"]]
        if result.get("url") != source["url"]:
            report.fail(
                source["id"],
                "Scrape manifest URL does not match config.yaml.",
            )
        if result.get("scheme_name") != source["scheme_name"]:
            report.fail(
                source["id"],
                "Scrape manifest scheme_name does not match config.yaml.",
            )
        if result.get("status") != "success":
            report.fail(source["id"], "Scrape status is not 'success'.")
            continue

        retrieved = result.get("retrieved_at_utc")
        if not isinstance(retrieved, str):
            report.fail(source["id"], "retrieved_at_utc is missing.")
        else:
            try:
                datetime.strptime(retrieved, "%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                report.fail(source["id"], "retrieved_at_utc is not a valid UTC timestamp.")

        saved = result.get("saved_filename")
        if not isinstance(saved, str) or not saved:
            report.fail(source["id"], "saved_filename is missing.")
            continue
        raw_path = (PROJECT_ROOT / saved).resolve()
        if raw_path.parent != RAW_DIR.resolve():
            report.fail(source["id"], "saved_filename is outside data/raw/.")
            continue
        if not raw_path.exists():
            report.fail(source["id"], "Raw HTML file is missing: {}.".format(saved))
            continue

        try:
            raw_bytes = raw_path.read_bytes()
        except OSError as exc:
            report.fail(source["id"], "Raw HTML could not be read: {}.".format(exc))
            continue
        digest = sha256_bytes(raw_bytes)
        if digest != result.get("content_sha256"):
            report.fail(
                source["id"],
                "Raw HTML SHA-256 no longer matches the scrape manifest; the file was modified.",
            )
        if len(raw_bytes) != result.get("file_size_bytes"):
            report.fail(
                source["id"],
                "Raw HTML size no longer matches the scrape manifest ({} bytes vs {}).".format(
                    len(raw_bytes), result.get("file_size_bytes")
                ),
            )

    return by_id


def check_load_manifest(report: Report) -> Dict[str, Any]:
    payload = read_json(LOAD_MANIFEST_PATH)
    if payload is None:
        report.fail(
            "load_manifest",
            "data/cleaned/load_manifest.json is missing or invalid. Run python src/load.py first.",
        )
        return {}
    if not isinstance(payload, dict):
        report.fail("load_manifest", "load_manifest.json is not a JSON object.")
        return {}
    if payload.get("documents_expected") != 5:
        report.fail("load_manifest", "documents_expected must be 5.")
    if payload.get("documents_loaded") != 5:
        report.fail("load_manifest", "documents_loaded must be 5.")
    if payload.get("documents_failed") != 0:
        report.fail("load_manifest", "documents_failed must be 0.")
    documents = payload.get("documents")
    if not isinstance(documents, list) or len(documents) != 5:
        report.fail("load_manifest", "documents must contain exactly five entries.")
        return {}
    by_id: Dict[str, Dict[str, Any]] = {}
    for item in documents:
        if not isinstance(item, dict) or not item.get("source_id"):
            report.fail("load_manifest", "A document summary is missing its source_id.")
            continue
        by_id[item["source_id"]] = item
    if sorted(by_id.keys()) != [source["id"] for source in APPROVED_SOURCES]:
        report.fail("load_manifest", "Document summary IDs are not S1..S5.")
    return by_id

def check_document(
    source: Dict[str, str],
    manifest_entry: Optional[Dict[str, Any]],
    load_entry: Optional[Dict[str, Any]],
    report: Report,
) -> Optional[Dict[str, Any]]:
    source_id = source["id"]
    json_path = CLEANED_DIR / "{}.json".format(source["file_id"])
    txt_path = CLEANED_DIR / "{}.txt".format(source["file_id"])

    if not json_path.exists():
        report.fail(source_id, "Cleaned JSON is missing: data/cleaned/{}.json".format(source["file_id"]))
        return None
    if not txt_path.exists():
        report.fail(source_id, "Cleaned TXT is missing: data/cleaned/{}.txt".format(source["file_id"]))
        return None

    document = read_json(json_path)
    if not isinstance(document, dict):
        report.fail(source_id, "Cleaned JSON is not a JSON object.")
        return None

    # --- identity and traceability -----------------------------------------
    expected_fields = {
        "source_id": source["id"],
        "scheme_name": source["scheme_name"],
        "file_id": source["file_id"],
        "source_url": source["url"],
        "page_type": source["page_type"],
        "config_file": "config.yaml",
        "scrape_manifest_file": "data/scrape_manifest.json",
    }
    for field, expected in expected_fields.items():
        if document.get(field) != expected:
            report.fail(
                source_id,
                "Field '{}' is {!r}, expected {!r}.".format(field, document.get(field), expected),
            )

    title = clean_ws(document.get("document_title"))
    if not title:
        report.fail(source_id, "document_title is empty.")
    elif source["title_marker"].lower() not in title.lower():
        report.fail(
            source_id,
            "document_title {!r} does not identify this scheme (expected marker {!r}).".format(
                title, source["title_marker"]
            ),
        )

    scraped_at = document.get("scraped_at_utc")
    if not scraped_at:
        report.fail(source_id, "scraped_at_utc is missing.")
    else:
        try:
            datetime.strptime(str(scraped_at), "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            report.fail(source_id, "scraped_at_utc is not a valid UTC timestamp.")
    if manifest_entry is not None:
        if scraped_at != manifest_entry.get("retrieved_at_utc"):
            report.fail(
                source_id,
                "scraped_at_utc does not match the scrape manifest retrieval time.",
            )
        if document.get("raw_file") != manifest_entry.get("saved_filename"):
            report.fail(source_id, "raw_file does not match the scrape manifest saved_filename.")
        if document.get("raw_sha256") != manifest_entry.get("content_sha256"):
            report.fail(source_id, "raw_sha256 does not match the scrape manifest hash.")
        if document.get("raw_bytes") != manifest_entry.get("file_size_bytes"):
            report.fail(source_id, "raw_bytes does not match the scrape manifest file size.")

    if document.get("sha256_matches_manifest") is not True:
        report.fail(source_id, "sha256_matches_manifest is not true.")

    raw_file = document.get("raw_file")
    raw_path: Optional[Path] = None
    raw_html: Optional[str] = None
    if not isinstance(raw_file, str) or not raw_file:
        report.fail(source_id, "raw_file is missing.")
    else:
        candidate = (PROJECT_ROOT / raw_file).resolve()
        if candidate.parent != RAW_DIR.resolve():
            report.fail(source_id, "raw_file points outside data/raw/.")
        elif not candidate.exists():
            report.fail(source_id, "raw_file does not exist: {}.".format(raw_file))
        else:
            raw_path = candidate
            try:
                raw_bytes = raw_path.read_bytes()
                raw_html = raw_bytes.decode("utf-8", errors="replace")
            except OSError as exc:
                report.fail(source_id, "raw_file could not be read: {}.".format(exc))
            else:
                digest = sha256_bytes(raw_bytes)
                if digest != document.get("raw_sha256"):
                    report.fail(source_id, "Raw HTML no longer matches the hash in the cleaned JSON.")
                if len(raw_bytes) != document.get("raw_bytes"):
                    report.fail(source_id, "Raw HTML no longer matches the byte size in the cleaned JSON.")

    # --- facts --------------------------------------------------------------
    facts = document.get("facts")
    if not isinstance(facts, dict) or not facts:
        report.fail(source_id, "facts is missing or empty.")
        facts = {}

    missing_actual = set()
    for field, record in facts.items():
        if not isinstance(record, dict):
            report.fail(source_id, "Fact '{}' is not an object.".format(field))
            continue
        status = record.get("status")
        if status == "present":
            if not clean_ws(record.get("value")):
                report.fail(source_id, "Fact '{}' is marked present but has no value.".format(field))
            if not clean_ws(record.get("extraction_method")):
                report.fail(source_id, "Fact '{}' has no extraction_method.".format(field))
            if not clean_ws(record.get("section")):
                report.fail(source_id, "Fact '{}' has no section reference.".format(field))
        elif status == "missing":
            missing_actual.add(field)
            if record.get("value") is not None:
                report.fail(source_id, "Fact '{}' is marked missing but carries a value.".format(field))
            if not clean_ws(record.get("reason")):
                report.fail(source_id, "Fact '{}' is missing but has no reason.".format(field))
        else:
            report.fail(source_id, "Fact '{}' has an unknown status {!r}.".format(field, status))

    declared_missing = set(document.get("missing_fields") or [])
    if declared_missing != missing_actual:
        report.fail(
            source_id,
            "missing_fields {} does not match facts marked missing {}.".format(
                sorted(declared_missing), sorted(missing_actual)
            ),
        )

    required = REQUIRED_AMC_FACTS if source["page_type"] == "amc_overview" else REQUIRED_SCHEME_FACTS
    for field in required:
        record = facts.get(field) or {}
        if record.get("status") != "present" or not clean_ws(record.get("value")):
            report.fail(source_id, "Required fact '{}' is not present.".format(field))

    # --- lock-in rule -------------------------------------------------------
    lock_fact = facts.get("lock_in") or {}
    if source["id"] == "S4":
        if lock_fact.get("status") != "present":
            report.fail(source_id, "The ELSS page must carry a present lock_in fact.")
        else:
            lock_value = clean_ws(lock_fact.get("value"))
            if "3Y" not in lock_value:
                report.fail(source_id, "ELSS lock_in value does not contain '3Y': {!r}.".format(lock_value))
            if lock_fact.get("years") != 3:
                report.fail(source_id, "ELSS lock_in years must be 3.")
    elif source["page_type"] == "scheme":
        if lock_fact.get("status") != "missing" or lock_fact.get("value") is not None:
            report.fail(source_id, "Non-ELSS scheme must record lock_in as missing, not with a value.")
        if "lock_in" not in declared_missing:
            report.fail(source_id, "Non-ELSS scheme must list lock_in in missing_fields.")

    # --- sections -----------------------------------------------------------
    sections = document.get("sections")
    if not isinstance(sections, list) or not sections:
        report.fail(source_id, "sections is missing or empty.")
        sections = []

    seen_numbers = set()
    seen_headings: Dict[str, int] = {}
    seen_section_text: Dict[str, str] = {}
    for index, section in enumerate(sections, start=1):
        if not isinstance(section, dict):
            report.fail(source_id, "Section #{} is not an object.".format(index))
            continue
        number = section.get("section_number")
        if number != index:
            report.fail(source_id, "Section numbering is not sequential at position {}.".format(index))
        if number in seen_numbers:
            report.fail(source_id, "Duplicate section_number {}.".format(number))
        seen_numbers.add(number)

        heading = clean_ws(section.get("heading"))
        if not heading:
            report.fail(source_id, "Section #{} has an empty heading.".format(index))
        elif heading.lower() in seen_headings:
            report.fail(source_id, "Duplicate section heading: {!r}.".format(heading))
        else:
            seen_headings[heading.lower()] = index

        text = clean_ws(section.get("text"))
        if not text:
            report.fail(source_id, "Section '{}' has empty text.".format(heading or index))
        elif len(text) < 20:
            report.fail(source_id, "Section '{}' is too short to be meaningful.".format(heading))

        for field in ("extraction_method", "source_id", "source_url", "document_title", "scraped_at_utc"):
            if not clean_ws(section.get(field)):
                report.fail(source_id, "Section '{}' is missing '{}'.".format(heading, field))
        if section.get("source_id") != source["id"]:
            report.fail(source_id, "Section '{}' has the wrong source_id.".format(heading))
        if section.get("source_url") != source["url"]:
            report.fail(source_id, "Section '{}' has the wrong source_url.".format(heading))
        if section.get("document_title") != document.get("document_title"):
            report.fail(source_id, "Section '{}' has the wrong document_title.".format(heading))
        if section.get("scraped_at_utc") != document.get("scraped_at_utc"):
            report.fail(source_id, "Section '{}' has the wrong scraped_at_utc.".format(heading))

        normalised_text = normalised(text)
        if len(normalised_text) >= 80:
            if normalised_text in seen_section_text:
                report.fail(
                    source_id,
                    "Section '{}' duplicates the text of '{}'.".format(
                        heading, seen_section_text[normalised_text]
                    ),
                )
            else:
                seen_section_text[normalised_text] = heading

        line_seen: Dict[str, str] = {}
        for line in str(section.get("text", "")).split("\n"):
            normalised_line = normalised(line)
            if len(normalised_line) < 80:
                continue
            if normalised_line in line_seen and line_seen[normalised_line] != heading:
                report.warn(
                    source_id,
                    "A long line is repeated in sections '{}' and '{}'.".format(
                        line_seen[normalised_line], heading
                    ),
                )
            else:
                line_seen[normalised_line] = heading

    headings_normalised = [normalised(clean_ws(s.get("heading"))) for s in sections if isinstance(s, dict)]
    expected_sections = (
        EXPECTED_AMC_SECTIONS if source["page_type"] == "amc_overview" else EXPECTED_SCHEME_SECTIONS
    )
    for expected in expected_sections:
        if not any(normalised(expected) in heading for heading in headings_normalised):
            report.fail(source_id, "Expected section is missing: {!r}.".format(expected))

    # --- raw-text traceability ---------------------------------------------
    if raw_html is not None:
        corpus = visible_corpus(source, raw_html)
        if not corpus:
            report.fail(source_id, "Could not read visible text from the raw HTML.")
        else:
            trace_fields = AMC_TRACE_FIELDS if source["page_type"] == "amc_overview" else SCHEME_TRACE_FIELDS
            for field in trace_fields:
                record = facts.get(field) or {}
                if record.get("status") != "present":
                    continue
                value = clean_ws(record.get("value"))
                components = value.split("; ") if "; " in value else [value]
                for component in components:
                    component = clean_ws(component)
                    if component and component not in corpus:
                        report.fail(
                            source_id,
                            "Fact '{}' value is not in the visible raw HTML: {!r}.".format(
                                field, component
                            ),
                        )

            if source["page_type"] == "amc_overview":
                for section in sections:
                    table = section.get("table") if isinstance(section, dict) else None
                    if not isinstance(table, dict):
                        continue
                    for index, row in enumerate(table.get("rows") or [], start=1):
                        fund_name = clean_ws(row.get("Fund Name")) if isinstance(row, dict) else ""
                        if fund_name and fund_name not in corpus:
                            report.fail(
                                source_id,
                                "Scheme directory row {} is not traceable to the raw HTML: {!r}.".format(
                                    index, fund_name
                                ),
                            )

    # --- leakage checks -----------------------------------------------------
    for section in sections:
        if not isinstance(section, dict):
            continue
        lower_text = clean_ws(section.get("text")).lower()
        heading = clean_ws(section.get("heading"))
        for pattern in BANNED_TEXT_PATTERNS:
            if pattern in lower_text:
                report.fail(source_id, "Section '{}' contains forbidden raw/error text {!r}.".format(heading, pattern))
        for pattern in PERFORMANCE_LEAK_PATTERNS:
            if pattern in lower_text:
                report.fail(source_id, "Section '{}' leaks performance/return content {!r}.".format(heading, pattern))

    # --- TXT companion ------------------------------------------------------
    try:
        txt_text = txt_path.read_text(encoding="utf-8")
    except OSError as exc:
        report.fail(source_id, "Cleaned TXT could not be read: {}.".format(exc))
    else:
        if len(txt_text) < 200:
            report.fail(source_id, "Cleaned TXT is suspiciously short.")
        if document.get("document_title") and document["document_title"] not in txt_text:
            report.fail(source_id, "Cleaned TXT does not contain the document title.")
        if "KEY FACTS" not in txt_text:
            report.fail(source_id, "Cleaned TXT has no KEY FACTS block.")
        for section in sections:
            if isinstance(section, dict) and clean_ws(section.get("heading")):
                if section["heading"] not in txt_text:
                    report.fail(source_id, "Cleaned TXT is missing section {!r}.".format(section["heading"]))

    # --- JSON cross-check ---------------------------------------------------
    cross = document.get("json_cross_check") or {}
    if not isinstance(cross, dict) or not cross.get("available"):
        report.warn(source_id, "Embedded JSON cross-check was unavailable.")
    else:
        comparisons = cross.get("comparisons") or {}
        if not comparisons:
            report.warn(source_id, "Embedded JSON cross-check contains no comparisons.")
        mismatches = cross.get("mismatches") or []
        if mismatches:
            report.warn(
                source_id,
                "Embedded JSON disagrees with visible text for: {}.".format(", ".join(mismatches)),
            )

    for warning in document.get("warnings") or []:
        report.warn(source_id, "Loader reported: {}".format(warning))

    # --- load-manifest consistency -----------------------------------------
    if load_entry is not None:
        if load_entry.get("status") == "FAIL":
            report.fail(source_id, "Load manifest marks this document as FAIL.")
        elif load_entry.get("status") == "WARNING":
            report.warn(source_id, "Load manifest marks this document as WARNING.")
        if load_entry.get("sections") != len(sections):
            report.fail(source_id, "Load manifest section count does not match the cleaned JSON.")
        if load_entry.get("missing_fields") != document.get("missing_fields"):
            report.fail(source_id, "Load manifest missing_fields do not match the cleaned JSON.")
        if load_entry.get("warnings") != document.get("warnings"):
            report.fail(source_id, "Load manifest warnings do not match the cleaned JSON.")
        if load_entry.get("raw_sha256") != document.get("raw_sha256"):
            report.fail(source_id, "Load manifest raw_sha256 does not match the cleaned JSON.")
        if load_entry.get("scraped_at_utc") != document.get("scraped_at_utc"):
            report.fail(source_id, "Load manifest scraped_at_utc does not match the cleaned JSON.")
        if load_entry.get("json_file") != "data/cleaned/{}.json".format(source["file_id"]):
            report.fail(source_id, "Load manifest json_file path is wrong.")
        if load_entry.get("txt_file") != "data/cleaned/{}.txt".format(source["file_id"]):
            report.fail(source_id, "Load manifest txt_file path is wrong.")

    return document

def check_global(documents: Dict[str, Dict[str, Any]], report: Report) -> None:
    ordered = [documents[source["id"]] for source in APPROVED_SOURCES if source["id"] in documents]

    # Unique identity across all documents.
    for field in ("source_id", "source_url", "file_id", "document_title"):
        values = [clean_ws(document.get(field)) for document in ordered if clean_ws(document.get(field))]
        duplicates = sorted({value for value in values if values.count(value) > 1})
        if duplicates:
            report.fail(None, "Duplicate {} across documents: {}.".format(field, duplicates))

    # Scheme-specific facts must not be identical across different scheme pages.
    triples: Dict[Tuple[Optional[float], Optional[float], Optional[float]], List[str]] = {}
    for document in ordered:
        if document.get("page_type") != "scheme":
            continue
        facts = document.get("facts") or {}
        triple = (
            parsed_amount((facts.get("expense_ratio") or {}).get("value")),
            parsed_amount((facts.get("aum") or {}).get("value")),
            parsed_amount((facts.get("nav_value") or {}).get("value")),
        )
        triples.setdefault(triple, []).append(document.get("source_id", "?"))
    for triple, ids in triples.items():
        if len(ids) > 1:
            report.fail(
                None,
                "Scheme documents {} share the same expense-ratio/AUM/NAV triple {}. "
                "This suggests data was copied between schemes.".format(ids, triple),
            )

    # The AMC-level AUM must never be used as a scheme AUM.
    amc_document = documents.get("S1")
    if amc_document:
        amc_facts = amc_document.get("facts") or {}
        amc_aum = parsed_amount((amc_facts.get("total_aum") or {}).get("value"))
        for document in ordered:
            if document.get("page_type") != "scheme":
                continue
            scheme_aum = parsed_amount(((document.get("facts") or {}).get("aum") or {}).get("value"))
            if amc_aum is not None and scheme_aum is not None and abs(amc_aum - scheme_aum) < 0.01:
                report.fail(
                    document.get("source_id"),
                    "Scheme AUM equals the AMC-level total AUM; scheme data may be mixed.",
                )

    # Expected identity marker on every scheme title.
    for source in APPROVED_SOURCES:
        document = documents.get(source["id"])
        if not document:
            continue
        title = clean_ws(document.get("document_title"))
        if source["title_marker"].lower() not in title.lower():
            report.fail(source["id"], "Title does not contain {!r}.".format(source["title_marker"]))

    # S1 directory: return columns must be absent and every kept fund name must
    # be traceable to the saved HTML.
    if amc_document:
        for section in amc_document.get("sections") or []:
            table = section.get("table") if isinstance(section, dict) else None
            if not isinstance(table, dict):
                continue
            kept = [clean_ws(column) for column in table.get("columns") or []]
            for column in kept:
                if "return" in column.lower():
                    report.fail("S1", "Scheme directory kept a return column: {!r}.".format(column))
            excluded = [clean_ws(column) for column in table.get("excluded_columns") or []]
            for expected in ("1Y Returns", "3Y Returns", "5Y Returns", "7Y Returns", "10Y Returns"):
                if expected not in excluded:
                    report.fail("S1", "Scheme directory did not explicitly exclude {!r}.".format(expected))
            raw_file = amc_document.get("raw_file")
            if isinstance(raw_file, str):
                raw_path = (PROJECT_ROOT / raw_file).resolve()
                if raw_path.exists():
                    for index, row in enumerate(table.get("rows") or [], start=1):
                        fund_name = clean_ws(row.get("Fund Name")) if isinstance(row, dict) else ""
                        if not fund_name:
                            report.fail("S1", "Scheme directory row {} has no fund name.".format(index))

    # Shared complete sections across scheme pages are expected only for the
    # standard minimum-investment and exit-load/tax blocks. Anything else is a
    # warning because it could mean content was copied between schemes.
    section_index: Dict[str, List[Tuple[str, str]]] = {}
    for document in ordered:
        source_id = document.get("source_id", "?")
        for section in document.get("sections") or []:
            if not isinstance(section, dict):
                continue
            text = normalised(section.get("text"))
            if len(text) < 80:
                continue
            section_index.setdefault(text, []).append((source_id, clean_ws(section.get("heading"))))

    allowed_shared = {
        "minimum investment amounts",
        "exit load, stamp duty and tax",
        # Two schemes may legitimately track the same index. Each benchmark
        # value still has to pass the per-document raw-text traceability check.
        "benchmark",
    }
    shared_expected: List[str] = []
    for text, occurrences in section_index.items():
        ids = sorted({source_id for source_id, _heading in occurrences})
        if len(ids) < 2:
            continue
        headings = {heading.lower() for _source_id, heading in occurrences}
        if len(headings) == 1 and next(iter(headings)) in allowed_shared:
            shared_expected.append("{} ({})".format(next(iter(headings)), ", ".join(ids)))
        else:
            report.warn(
                None,
                "Identical section text appears in {} under headings {}.".format(
                    ids, sorted(set(headings))
                ),
            )
    if shared_expected:
        report.info(
            None,
            "Shared standard sections (expected, not a data-mixing error): {}.".format(
                "; ".join(shared_expected)
            ),
        )

    # Unexpected extra cleaned files (stale output from an older run).
    expected_json = {"{}.json".format(source["file_id"]) for source in APPROVED_SOURCES}
    expected_json.add("load_manifest.json")
    expected_txt = {"{}.txt".format(source["file_id"]) for source in APPROVED_SOURCES}
    if CLEANED_DIR.exists():
        actual_json = {path.name for path in CLEANED_DIR.glob("*.json")}
        actual_txt = {path.name for path in CLEANED_DIR.glob("*.txt")}
        extra_json = sorted(actual_json - expected_json)
        extra_txt = sorted(actual_txt - expected_txt)
        if extra_json or extra_txt:
            report.warn(
                None,
                "Unexpected extra files in data/cleaned/: {}.".format(extra_json + extra_txt),
            )

    load_manifest = read_json(LOAD_MANIFEST_PATH)
    if isinstance(load_manifest, dict):
        if not load_manifest.get("loader_version"):
            report.fail(None, "load_manifest.json has no loader_version.")
        if not load_manifest.get("generated_at_utc"):
            report.fail(None, "load_manifest.json has no generated_at_utc.")


def status_for(report: Report, source_id: str) -> str:
    if report.level_count("FAIL", source_id):
        return "FAIL"
    if report.level_count("WARNING", source_id):
        return "WARNING"
    return "PASS"


def main() -> int:
    print("Phase 3 load verification - read-only, local files only")
    print("Project: {}".format(PROJECT_ROOT))
    print()

    report = Report()
    sources = check_config(report)
    manifest_by_id = check_scrape_manifest(report, sources)
    load_manifest_by_id = check_load_manifest(report)

    documents: Dict[str, Dict[str, Any]] = {}
    for source in sources:
        document = check_document(
            source,
            manifest_by_id.get(source["id"]),
            load_manifest_by_id.get(source["id"]),
            report,
        )
        if document is not None:
            documents[source["id"]] = document

    check_global(documents, report)

    pass_count = 0
    warning_count = 0
    fail_count = 0
    for source in sources:
        document = documents.get(source["id"])
        status = status_for(report, source["id"])
        if status == "PASS":
            pass_count += 1
        elif status == "WARNING":
            warning_count += 1
        else:
            fail_count += 1

        if document is None:
            print("{} {:7} (document unavailable)".format(source["id"], status))
            continue
        sections = document.get("sections") or []
        chars = sum(len(clean_ws(section.get("text"))) for section in sections if isinstance(section, dict))
        facts = document.get("facts") or {}
        print(
            "{} {:7} sections={:<2} chars={:>7,} facts={:<2} missing={:<2} warnings={} | {}".format(
                source["id"],
                status,
                len(sections),
                chars,
                len(facts),
                len(document.get("missing_fields") or []),
                report.level_count("WARNING", source["id"]),
                clean_ws(document.get("document_title")),
            )
        )

    approved_ids = {source["id"] for source in APPROVED_SOURCES}
    global_fails = sum(
        1 for entry in report.failures() if entry["source_id"] not in approved_ids
    )
    global_warnings = sum(
        1 for entry in report.warnings() if entry["source_id"] not in approved_ids
    )
    global_infos = sum(
        1 for entry in report.infos() if entry["source_id"] not in approved_ids
    )

    print()
    print(
        "Pages: PASS={}, WARNING={}, FAIL={}".format(pass_count, warning_count, fail_count)
    )
    print(
        "Global checks: FAIL={}, WARNING={}, INFO={}".format(
            global_fails, global_warnings, global_infos
        )
    )

    if report.failures():
        print()
        print("FAILURES")
        for entry in report.failures():
            prefix = "[{}] ".format(entry["source_id"]) if entry["source_id"] else ""
            print("- {}{}".format(prefix, entry["message"]))

    if report.warnings():
        print()
        print("WARNINGS")
        for entry in report.warnings():
            prefix = "[{}] ".format(entry["source_id"]) if entry["source_id"] else ""
            print("- {}{}".format(prefix, entry["message"]))

    if report.infos():
        print()
        print("INFO")
        for entry in report.infos():
            prefix = "[{}] ".format(entry["source_id"]) if entry["source_id"] else ""
            print("- {}{}".format(prefix, entry["message"]))

    print()
    if report.failures():
        print("Overall: FAIL - fix the failures above before Phase 4.")
        return 1
    if report.warnings():
        print("Overall: PASS with warnings - review the warnings above before Phase 4.")
        return 0
    print("Overall: PASS - Phase 3 cleaned documents are complete and traceable.")
    print("Phase 4 has not been started.")
    return 0


if __name__ == "__main__":
    sys.exit(main())


