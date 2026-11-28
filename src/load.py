#!/usr/bin/env python3
"""Phase 3 document loader and cleaner for the HDFC Mutual Fund Facts Assistant.

WHAT THIS SCRIPT DOES
---------------------
Reads the five raw HTML files that Phase 2 saved under ``data/raw/`` and turns
each one into two files under ``data/cleaned/``:

    data/cleaned/<file_id>.json   structured, sectioned, traceable document
    data/cleaned/<file_id>.txt    the same document in a human-readable form

It also writes ``data/cleaned/load_manifest.json`` describing the run.

WHAT THIS SCRIPT NEVER DOES
---------------------------
* No HTTP requests, no downloads, no link following, no LLM calls.
* No writes to ``data/raw/``; the raw HTML is read-only.
* No fact is generated, inferred, corrected, or filled from another page.
  A fact that is absent is recorded as absent.

WHY THE EMBEDDED JSON IS ONLY A CROSS-CHECK
-------------------------------------------
The saved Groww pages include a ``__NEXT_DATA__`` script with structured fund
data. It is read locally and compared with the visible page text, but it is
never used to fill a missing fact and never overrides visible text. One
concrete reason: on S2 the visible pill says "Very High Risk" while the
embedded ``nfo_risk`` field says "Moderately High Riskometer". A reader sees
the pill, so the visible label is authoritative; the JSON value is recorded as
a note, not as the fact.

PARSER CHOICE
-------------
BeautifulSoup with Python's built-in ``html.parser``. ``lxml`` is deliberately
not required: it is a native dependency and unnecessary for five static pages.
Extraction uses visible text, heading labels, and structural landmarks rather
than one fixed hashed CSS class per fact, because Groww's class names change.

CLEANING RULE
-------------
Only curated sections and facts are written to data/cleaned/. The full visible
page text is used in memory for a wording note and a length metric, then
discarded: it still contains menus, recommendation widgets and return tables
that must not enter the knowledge documents. ``verify_load.py`` re-reads the
raw HTML itself when it needs to prove that a fact came from the page.

RUN
---
    cd /Users/lakshyanidhi/hdfc-fund-facts-assistant
    source .venv/bin/activate
    python src/load.py
"""

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml
from bs4 import BeautifulSoup, Tag

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
MANIFEST_PATH = PROJECT_ROOT / "data" / "scrape_manifest.json"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
LOAD_MANIFEST_PATH = CLEANED_DIR / "load_manifest.json"

LOADER_VERSION = "phase3-loader-v1"
DOCUMENT_VERSION = "phase3-document-v1"

# This allowlist is intentionally hard-coded a second time, independently of
# config.yaml and of src/scrape.py. The loader fails closed if config.yaml no
# longer describes exactly these five approved pages. It is a safety check,
# not a sixth content source.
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

SOURCE_KEYS = {"id", "scheme_name", "file_id", "url"}
CATEGORY_VALUES = {"Equity", "Hybrid", "Debt", "Commodities", "Others"}

# Headings for blocks that are deliberately not part of the curated knowledge
# documents. They are recorded in each document's ``excluded_sections`` so the
# removal is explicit and reviewable.
EXCLUDED_SCHEME_BLOCKS = (
    ("Return statistics strip", "Performance/return figure; excluded from facts-only documents."),
    ("NAV return graph", "Performance chart controls; no factual fund terms."),
    ("Return calculator", "Hypothetical performance calculator; excluded by requirement 11."),
    ("Holdings", "Portfolio holdings table; not part of the required fund-facts fields and too large to curate safely."),
    ("Returns and rankings", "Return comparison and ranking content; excluded by requirement 11."),
    ("Compare similar funds", "Cross-fund recommendations/comparison; excluded."),
    ("Fund management", "Manager biographies and 'also manages' scheme lists; not part of the approved fact set."),
    ("Fund house", "AMC-level contact block duplicated on S1; kept only on the AMC overview to avoid duplication."),
)

EXCLUDED_AMC_BLOCKS = (
    ("Navigation and footer links", "Site chrome; not page content."),
    ("Returns calculator", "Hypothetical performance tool; excluded by requirement 11."),
    ("Why invest with Groww ?", "Promotional call-to-action; not a fund fact."),
    ("How to invest in HDFC Mutual Funds?", "Generic how-to marketing content; not a fund fact."),
    ("Let's have a closer look", "Promotional scheme blurbs built around returns; excluded by requirement 11."),
)


class LoadError(RuntimeError):
    """Raised when loading cannot continue safely."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clean_ws(value: Any) -> str:
    """Collapse all whitespace and remove invisible formatting characters."""
    if value is None:
        return ""
    text = str(value)
    for bad, good in (
        ("\u00a0", " "),  # non-breaking space
        ("\u202f", " "),  # narrow no-break space
        ("\u2009", " "),  # thin space
        ("\u200b", ""),   # zero-width space
        ("\ufeff", ""),   # byte-order mark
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
    """Turn '₹37,466.30 Cr', '1.00%' or '₹100' into a number, for comparisons only."""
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


def comparable_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", clean_ws(value).lower()).strip()


def find_heading(scope: Tag, wanted: str, tags: Iterable[str] = ("h2", "h3", "h4")) -> Optional[Tag]:
    wanted_norm = comparable_text(wanted)
    for tag in scope.find_all(list(tags)):
        if comparable_text(text_of(tag)) == wanted_norm:
            return tag
    return None


def remove_non_content(scope: Tag) -> None:
    """Remove scripts, styles, hidden nodes and modal overlays before reading text."""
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


def load_config() -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Read config.yaml and require exactly the five approved sources."""
    if not CONFIG_PATH.exists():
        raise LoadError("config.yaml was not found at {}".format(CONFIG_PATH))
    try:
        raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise LoadError("config.yaml is not valid YAML: {}".format(exc))

    if not isinstance(raw, dict):
        raise LoadError("config.yaml must contain a mapping with 'sources' and 'scraping'.")

    unknown = set(raw.keys()) - {"sources", "scraping", "chunking", "embedding", "vector_db", "retrieval"}
    if unknown:
        raise LoadError(
            "Unknown top-level config key(s): {}. Only 'sources', 'scraping', 'chunking', 'embedding', 'vector_db' and 'retrieval' are allowed.".format(
                ", ".join(sorted(unknown))
            )
        )
    if not isinstance(raw.get("scraping"), dict):
        raise LoadError("config.yaml must contain a 'scraping' mapping.")

    items = raw.get("sources")
    if not isinstance(items, list) or len(items) != 5:
        raise LoadError("config.yaml must list exactly five sources.")

    cleaned: List[Dict[str, str]] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise LoadError("Source #{} in config.yaml must be a mapping.".format(index))
        keys = set(item.keys())
        if keys != SOURCE_KEYS:
            raise LoadError(
                "Source #{} must contain exactly id, scheme_name, file_id and url (found: {}).".format(
                    index, ", ".join(sorted(keys))
                )
            )
        for key in SOURCE_KEYS:
            if not isinstance(item[key], str) or not item[key].strip():
                raise LoadError("Source #{} field '{}' must be a non-empty string.".format(index, key))
        cleaned.append({key: item[key].strip() for key in SOURCE_KEYS})

    if [item["id"] for item in cleaned] != [item["id"] for item in APPROVED_SOURCES]:
        raise LoadError("config.yaml source IDs/order must be exactly S1, S2, S3, S4, S5.")

    approved_by_id = {item["id"]: item for item in APPROVED_SOURCES}
    for item in cleaned:
        approved = approved_by_id[item["id"]]
        for key in ("scheme_name", "file_id", "url"):
            if item[key] != approved[key]:
                raise LoadError(
                    "config.yaml {} '{}' does not match the approved value.\n"
                    "  config:   {}\n  approved: {}".format(
                        item["id"], key, item[key], approved[key]
                    )
                )

    # page_type is not stored in config.yaml; it comes from the independent
    # canonical allowlist above. Merge it in for the rest of the run.
    enriched = [{**approved_by_id[item["id"]], **item} for item in cleaned]
    return enriched, raw["scraping"]


def load_manifest() -> Dict[str, Any]:
    if not MANIFEST_PATH.exists():
        raise LoadError("Scrape manifest not found at {}. Run Phase 2 first.".format(MANIFEST_PATH))
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LoadError("data/scrape_manifest.json is not valid JSON: {}".format(exc))
    if not isinstance(manifest, dict):
        raise LoadError("data/scrape_manifest.json must contain a JSON object.")

    if manifest.get("approved_source_count") != 5:
        raise LoadError("Scrape manifest must record approved_source_count = 5.")
    results = manifest.get("results")
    if not isinstance(results, list) or len(results) != 5:
        raise LoadError("Scrape manifest must contain exactly five results.")
    summary = manifest.get("summary")
    if not isinstance(summary, dict) or summary.get("succeeded") != 5:
        raise LoadError("Scrape manifest must record five succeeded pages.")
    if not manifest.get("generated_at_utc"):
        raise LoadError("Scrape manifest is missing generated_at_utc.")
    return manifest


def validate_manifest_against_config(
    manifest: Dict[str, Any], sources: List[Dict[str, str]]
) -> Dict[str, Dict[str, Any]]:
    """Match every config source to a successful, saved manifest entry."""
    results = manifest["results"]
    by_id: Dict[str, Dict[str, Any]] = {}
    raw_dir_resolved = RAW_DIR.resolve()

    for result in results:
        if not isinstance(result, dict):
            raise LoadError("Every manifest result must be an object.")
        source_id = result.get("id")
        if source_id in by_id:
            raise LoadError("Duplicate source id in scrape manifest: {}".format(source_id))
        by_id[source_id] = result

    expected_ids = [source["id"] for source in sources]
    if sorted(by_id.keys()) != sorted(expected_ids):
        raise LoadError(
            "Scrape manifest IDs {} do not match config IDs {}.".format(
                sorted(by_id.keys()), sorted(expected_ids)
            )
        )

    for source in sources:
        result = by_id[source["id"]]
        for key in ("scheme_name", "url"):
            if result.get(key) != source[key]:
                raise LoadError(
                    "Scrape manifest {} '{}' does not match config.yaml:\n"
                    "  manifest: {}\n  config:   {}".format(
                        source["id"], key, result.get(key), source[key]
                    )
                )
        if result.get("status") != "success":
            raise LoadError("{} was not scraped successfully (status={}).".format(
                source["id"], result.get("status")))
        if not result.get("retrieved_at_utc"):
            raise LoadError("{} has no retrieved_at_utc in the scrape manifest.".format(source["id"]))

        digest = result.get("content_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise LoadError("{} has an invalid content_sha256 in the scrape manifest.".format(source["id"]))
        size = result.get("file_size_bytes")
        if not isinstance(size, int) or size <= 0:
            raise LoadError("{} has an invalid file_size_bytes in the scrape manifest.".format(source["id"]))

        saved = result.get("saved_filename")
        if not isinstance(saved, str) or not saved:
            raise LoadError("{} has no saved_filename in the scrape manifest.".format(source["id"]))
        raw_path = (PROJECT_ROOT / saved).resolve()
        if raw_path.parent != raw_dir_resolved:
            raise LoadError("{} saved_filename escapes data/raw/: {}".format(source["id"], saved))
        if not raw_path.exists():
            raise LoadError("{} raw file is missing: {}".format(source["id"], raw_path))

    return by_id

def make_fact(
    value: Any,
    method: str,
    section: str,
    extra: Optional[Dict[str, Any]] = None,
    missing_reason: Optional[str] = None,
    status: Optional[str] = None,
) -> Dict[str, Any]:
    cleaned = clean_ws(value)
    if not cleaned:
        return {
            "value": None,
            "status": status or "missing",
            "extraction_method": method,
            "section": section,
            "reason": missing_reason or "Not present in the visible page content.",
        }
    record: Dict[str, Any] = {
        "value": cleaned,
        "status": status or "present",
        "extraction_method": method,
        "section": section,
    }
    if extra:
        record.update(extra)
    return record


def make_section(
    source: Dict[str, str],
    document_title: str,
    scraped_at_utc: str,
    number: int,
    heading: str,
    text: str,
    method: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    section: Dict[str, Any] = {
        "section_number": number,
        "heading": heading,
        "text": clean_ws(text),
        "extraction_method": method,
        "source_id": source["id"],
        "source_url": source["url"],
        "document_title": document_title,
        "scraped_at_utc": scraped_at_utc,
    }
    if extra:
        section.update(extra)
    return section


def parse_label_value_pairs(container: Optional[Tag]) -> List[Tuple[str, str]]:
    """Read simple label/value groups such as Groww's fund-details strip."""
    pairs: List[Tuple[str, str]] = []
    if container is None:
        return pairs
    for group in container.find_all("div", recursive=False):
        children = [
            child
            for child in group.find_all(recursive=False)
            if text_of(child)
        ]
        if len(children) >= 2:
            label = text_of(children[0])
            value = text_of(children[1])
            if label and value:
                pairs.append((label, value))
    return pairs


def extract_subsection_pairs(container: Optional[Tag]) -> List[Tuple[str, str]]:
    """Read blocks made of an <h4> heading followed by body text."""
    results: List[Tuple[str, str]] = []
    if container is None:
        return results
    for section in container.find_all("div", recursive=False):
        heading_tag = section.find("h4")
        if heading_tag is None:
            continue
        heading = text_of(heading_tag)
        body_parts: List[str] = []
        for sibling in heading_tag.next_siblings:
            if isinstance(sibling, Tag):
                sibling_text = text_of(sibling)
                if sibling_text:
                    body_parts.append(sibling_text)
        results.append((heading, clean_ws(" ".join(body_parts))))
    return results


def find_minimum_investments(main: Tag) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    heading = find_heading(main, "Minimum investments", ("h2", "h3"))
    block: Optional[Tag] = heading
    for _ in range(5):
        if block is None:
            break
        if "Min. for SIP" in text_of(block):
            break
        block = block.parent
    block_text = text_of(block)
    match = re.search(
        r"Min\.\s*for\s*1st investment\s+(.+?)\s+Min\.\s*for\s*2nd investment\s+(.+?)\s+Min\.\s*for\s*SIP\s+(.+?)$",
        block_text,
        re.IGNORECASE,
    )
    if not match:
        return None, None, None
    return (
        clean_ws(match.group(1)),
        clean_ws(match.group(2)),
        clean_ws(match.group(3)),
    )


def find_exit_load_sections(main: Tag) -> List[Tuple[str, str]]:
    container = main.select_one('[class*="exitLoadStampDutyTax_contentContainer"]')
    if container is not None:
        sections = extract_subsection_pairs(container)
        if sections:
            return sections

    heading = find_heading(main, "Exit load, stamp duty and tax", ("h2", "h3"))
    if heading is None:
        return []
    node: Optional[Tag] = heading
    for _ in range(6):
        if node is None:
            break
        if node.find("h4") is not None:
            sections = extract_subsection_pairs(node)
            if sections:
                return sections
        node = node.parent
    return []


def parse_scheme_page(
    source: Dict[str, str],
    soup: BeautifulSoup,
    scraped_at_utc: str,
) -> Dict[str, Any]:
    """Extract curated sections and facts from one scheme page."""
    main = soup.select_one("div.pw14ContentWrapper")
    if main is None:
        h1 = soup.find("h1")
        if h1 is None:
            raise LoadError("{}: no main content or <h1> found.".format(source["id"]))
        main = h1
        while main.parent is not None and main.parent.name != "body":
            main = main.parent

    remove_non_content(main)
    visible_corpus = text_of(main)

    header = main.find("header")
    title_tag = header.find("h1") if header is not None else main.find("h1")
    document_title = text_of(title_tag)
    if not document_title:
        raise LoadError("{}: the page has no visible scheme title.".format(source["id"]))

    pills: List[str] = []
    if header is not None:
        for span in header.find_all("span"):
            pill = text_of(span)
            if pill and pill not in pills:
                pills.append(pill)

    category = next((pill for pill in pills if pill in CATEGORY_VALUES), None)
    lock_pill = next((pill for pill in pills if "lock-in" in pill.lower()), None)
    risk_pill = next((pill for pill in pills if pill.lower().endswith("risk")), None)
    sub_category = next(
        (
            pill
            for pill in pills
            if pill not in {category, lock_pill, risk_pill}
        ),
        None,
    )

    facts_container = main.select_one('[class*="fundDetails_fundDetailsContainer"]')
    detail_pairs = parse_label_value_pairs(facts_container)
    details: Dict[str, str] = {}
    for label, value in detail_pairs:
        details[label.lower()] = value

    nav_as_of: Optional[str] = None
    nav_value: Optional[str] = None
    for label, value in detail_pairs:
        if label.lower().startswith("nav"):
            parts = label.split(":", 1)
            if len(parts) == 2:
                nav_as_of = clean_ws(parts[1])
            nav_value = value
            break

    min_first, min_second, min_sip_table = find_minimum_investments(main)
    if min_sip_table is None:
        min_sip_table = details.get("min. for sip")

    exit_sections = find_exit_load_sections(main)
    exit_map = {heading.lower(): (heading, body) for heading, body in exit_sections}
    exit_load = exit_map.get("exit load", (None, None))[1]
    tax_implication = exit_map.get("tax implication", (None, None))[1]
    stamp_duty: Optional[str] = None
    stamp_heading = next(
        (heading for heading, _body in exit_sections if heading.lower().startswith("stamp duty on investment")),
        None,
    )
    if stamp_heading:
        stamp_match = re.match(r"Stamp duty on investment:\s*(.+)$", stamp_heading, re.IGNORECASE)
        stamp_duty = clean_ws(stamp_match.group(1) if stamp_match else stamp_heading)

    benchmark_row = main.select_one('[class*="benchmarkRow"]')
    benchmark: Optional[str] = None
    benchmark_label: Optional[str] = None
    if benchmark_row is not None:
        row_parts = [text_of(child) for child in benchmark_row.find_all(recursive=False) if text_of(child)]
        if len(row_parts) >= 2:
            benchmark_label, benchmark = row_parts[0], row_parts[1]
    if not benchmark:
        bench_match = re.search(
            r"Fund benchmark\s+(.+?)\s+Scheme Information Document",
            visible_corpus,
            re.IGNORECASE,
        )
        if bench_match:
            benchmark_label = "Fund benchmark"
            benchmark = clean_ws(bench_match.group(1))

    narrative: Optional[str] = None
    objective: Optional[str] = None
    objective_container = main.select_one('[class*="investmentObjective_container"]')
    if objective_container is not None:
        for block in objective_container.select('[class*="readMoreSection"]'):
            block_heading = block.find("h4")
            block_text = text_of(block)
            if block_heading is not None:
                heading_text = text_of(block_heading)
                body = block_text
                if body.lower().startswith(heading_text.lower()):
                    body = clean_ws(body[len(heading_text):])
                if "investment objective" in heading_text.lower():
                    objective = body
            elif block_text:
                narrative = block_text
    if narrative is None:
        about_match = re.search(
            r"About\s+" + re.escape(document_title) + r"\s+(.+?)\s+Investment Objective",
            visible_corpus,
            re.IGNORECASE,
        )
        if about_match:
            narrative = clean_ws(about_match.group(1))

    plan_type = "Direct" if re.search(r"\bdirect\b", document_title, re.IGNORECASE) else None
    option_type = "Growth" if re.search(r"\bgrowth\b", document_title, re.IGNORECASE) else None
    lock_years: Optional[int] = None
    if lock_pill:
        lock_match = re.search(r"(\d+)\s*Y", lock_pill, re.IGNORECASE)
        if lock_match:
            lock_years = int(lock_match.group(1))

    identity_heading = "Scheme identity and classification"
    key_facts_heading = "Key fund facts"
    minimums_heading = "Minimum investment amounts"
    charges_heading = "Exit load, stamp duty and tax"
    benchmark_heading = "Benchmark"
    about_heading = "About the scheme and investment objective"

    identity_lines = ["Scheme name: {}".format(document_title)]
    if plan_type:
        identity_lines.append("Plan: {}".format(plan_type))
    if option_type:
        identity_lines.append("Option: {}".format(option_type))
    if category:
        identity_lines.append("Category: {}".format(category))
    if sub_category:
        identity_lines.append("Sub-category: {}".format(sub_category))
    if risk_pill:
        identity_lines.append("Riskometer level: {}".format(risk_pill))
    if lock_pill:
        identity_lines.append("Lock-in: {}".format(lock_pill))

    key_fact_lines: List[str] = []
    if nav_as_of:
        key_fact_lines.append("NAV as of: {}".format(nav_as_of))
    if nav_value:
        key_fact_lines.append("NAV: {}".format(nav_value))
    if details.get("fund size (aum)"):
        key_fact_lines.append("Fund size (AUM): {}".format(details["fund size (aum)"]))
    if details.get("expense ratio"):
        key_fact_lines.append("Expense ratio: {}".format(details["expense ratio"]))
    if details.get("rating"):
        key_fact_lines.append("Rating: {}".format(details["rating"]))

    minimum_lines: List[str] = []
    if min_first:
        minimum_lines.append("Minimum for 1st investment: {}".format(min_first))
    if min_second:
        minimum_lines.append("Minimum for 2nd investment: {}".format(min_second))
    if min_sip_table:
        minimum_lines.append("Minimum for SIP: {}".format(min_sip_table))

    charge_lines: List[str] = []
    if exit_load:
        charge_lines.append("Exit load: {}".format(exit_load))
    if stamp_duty:
        charge_lines.append("Stamp duty on investment: {}".format(stamp_duty))
    if tax_implication:
        charge_lines.append("Tax implication: {}".format(tax_implication))

    about_parts: List[str] = []
    if narrative:
        about_parts.append(narrative)
    if objective:
        about_parts.append("Investment Objective: {}".format(objective))

    section_specs = [
        (identity_heading, "\n".join(identity_lines), "Visible header <h1> and category/risk/lock-in pills"),
        (
            key_facts_heading,
            "\n".join(key_fact_lines),
            "Visible fund-details strip (labels and adjacent values)",
        ),
        (minimums_heading, "\n".join(minimum_lines), "Visible 'Minimum investments' block"),
        (charges_heading, "\n".join(charge_lines), "Visible 'Exit load, stamp duty and tax' subsections"),
        (benchmark_heading, "Fund benchmark: {}".format(benchmark) if benchmark else "", "Visible 'Fund benchmark' row"),
        (about_heading, "\n".join(about_parts), "Visible 'About' and 'Investment Objective' accordion"),
    ]

    sections: List[Dict[str, Any]] = []
    for heading, text, method in section_specs:
        if clean_ws(text):
            sections.append(
                make_section(
                    source,
                    document_title,
                    scraped_at_utc,
                    len(sections) + 1,
                    heading,
                    text,
                    method,
                )
            )

    facts: Dict[str, Dict[str, Any]] = {
        "scheme_name": make_fact(
            document_title,
            "Visible page <h1>",
            identity_heading,
        ),
        "plan_type": make_fact(
            plan_type,
            "Parsed from the visible page <h1> ('Direct')",
            identity_heading,
            missing_reason="The visible page title does not state a plan (Direct/Regular).",
        ),
        "option_type": make_fact(
            option_type,
            "Parsed from the visible page <h1> ('Growth')",
            identity_heading,
            missing_reason="The visible page title does not state an option (Growth/IDCW).",
        ),
        "category": make_fact(
            category,
            "Visible category pill in the page header",
            identity_heading,
            missing_reason="No category pill is visible in the page header.",
        ),
        "sub_category": make_fact(
            sub_category,
            "Visible sub-category pill in the page header",
            identity_heading,
            missing_reason="No sub-category pill is visible in the page header.",
        ),
        "riskometer_level": make_fact(
            risk_pill,
            "Visible risk pill in the page header (page does not print the word 'Riskometer')",
            identity_heading,
            missing_reason="No risk label is visible in the page header.",
        ),
        "lock_in": make_fact(
            lock_pill,
            "Visible header pill containing 'Lock-in'",
            identity_heading,
            extra={"years": lock_years} if lock_years is not None else None,
            missing_reason="No lock-in text is displayed on this page; only the ELSS page shows a lock-in pill.",
        ),
        "nav_as_of": make_fact(
            nav_as_of,
            "Visible fund-details label 'NAV: <date>'",
            key_facts_heading,
            missing_reason="The fund-details strip has no NAV date.",
        ),
        "nav_value": make_fact(
            nav_value,
            "Visible fund-details value next to the NAV label",
            key_facts_heading,
            missing_reason="The fund-details strip has no NAV value.",
        ),
        "aum": make_fact(
            details.get("fund size (aum)"),
            "Visible fund-details label 'Fund size (AUM)'",
            key_facts_heading,
            missing_reason="The fund-details strip has no 'Fund size (AUM)' value.",
        ),
        "expense_ratio": make_fact(
            details.get("expense ratio"),
            "Visible fund-details label 'Expense ratio'",
            key_facts_heading,
            missing_reason="The fund-details strip has no 'Expense ratio' value.",
        ),
        "rating": make_fact(
            details.get("rating"),
            "Visible fund-details label 'Rating'",
            key_facts_heading,
            missing_reason="The fund-details strip has no rating value.",
        ),
        "min_sip": make_fact(
            min_sip_table,
            "Visible 'Minimum investments' block, 'Min. for SIP' row",
            minimums_heading,
            missing_reason="No minimum SIP amount is visible on the page.",
        ),
        "min_first_investment": make_fact(
            min_first,
            "Visible 'Minimum investments' block, 'Min. for 1st investment' row",
            minimums_heading,
            missing_reason="No minimum first-investment amount is visible on the page.",
        ),
        "min_second_investment": make_fact(
            min_second,
            "Visible 'Minimum investments' block, 'Min. for 2nd investment' row",
            minimums_heading,
            missing_reason="No minimum second-investment amount is visible on the page.",
        ),
        "exit_load": make_fact(
            exit_load,
            "Visible 'Exit load' subsection",
            charges_heading,
            missing_reason="No exit-load text is visible on the page.",
        ),
        "stamp_duty": make_fact(
            stamp_duty,
            "Visible 'Stamp duty on investment' subsection",
            charges_heading,
            missing_reason="No stamp-duty text is visible on the page.",
        ),
        "tax_implication": make_fact(
            tax_implication,
            "Visible 'Tax implication' subsection",
            charges_heading,
            missing_reason="No tax-implication text is visible on the page.",
        ),
        "benchmark": make_fact(
            benchmark,
            "Visible '{}' row".format(benchmark_label or "Fund benchmark"),
            benchmark_heading,
            missing_reason="No benchmark row is visible on the page.",
        ),
        "investment_objective": make_fact(
            objective,
            "Visible 'Investment Objective' block",
            about_heading,
            missing_reason="No 'Investment Objective' block is visible on the page.",
        ),
    }

    missing_fields = [
        name for name, record in facts.items() if record.get("status") == "missing"
    ]
    notes: List[str] = []
    if risk_pill and "riskometer" not in visible_corpus.lower():
        notes.append(
            "The page shows the risk level as '{}' in a pill but never prints the word "
            "'Riskometer'. The pill text is recorded as the riskometer level; no level "
            "was inferred.".format(risk_pill)
        )

    return {
        "document_title": document_title,
        "page_type": "scheme",
        "sections": sections,
        "facts": facts,
        "missing_fields": missing_fields,
        "excluded_sections": [
            {"heading": heading, "reason": reason} for heading, reason in EXCLUDED_SCHEME_BLOCKS
        ],
        "notes": notes,
        "visible_corpus": visible_corpus,
        "pills": pills,
    }

DIRECTORY_COLUMNS = (
    "Fund Name",
    "Category",
    "Risk",
    "NAV",
    "Expense Ratio",
    "Rating",
    "Fund Size (in Cr)",
    "Exit Load",
)


def parse_amc_page(
    source: Dict[str, str],
    soup: BeautifulSoup,
    scraped_at_utc: str,
) -> Dict[str, Any]:
    """Extract curated sections and facts from the HDFC AMC overview page."""
    title_tag = None
    for candidate in soup.find_all("h1"):
        classes = " ".join(candidate.get("class", []))
        if "amcMainPage_heading" in classes:
            title_tag = candidate
            break
    if title_tag is None:
        title_tag = next((candidate for candidate in soup.find_all("h1") if text_of(candidate)), None)
    if title_tag is None:
        raise LoadError("{}: the page has no visible AMC title.".format(source["id"]))

    document_title = text_of(title_tag)
    main = title_tag
    while main.parent is not None:
        classes = main.get("class", [])
        if "layout-main" in classes and "width100" in classes:
            break
        main = main.parent
    if main is None:
        raise LoadError("{}: could not locate the AMC main content container.".format(source["id"]))

    remove_non_content(main)
    visible_corpus = text_of(main)

    cover = title_tag.find_parent("section")
    if cover is None:
        cover = title_tag.parent
    info_strip = cover.select_one('[class*="amcMainPage_infoContainer"]') if cover is not None else None
    info_pairs = parse_label_value_pairs(info_strip)
    info = {label: value for label, value in info_pairs}
    description = ""
    if cover is not None:
        description_tag = cover.select_one("div.bodyLarge")
        description = text_of(description_tag)

    cover_lines = ["AMC name: {}".format(document_title)]
    for label, value in info_pairs:
        cover_lines.append("{}: {}".format(label, value))
    if description:
        cover_lines.append("")
        cover_lines.append(description)

    directory_heading = "List of HDFC Mutual Fund in India"
    directory_tag = find_heading(main, directory_heading, ("h2", "h3"))
    directory_section = directory_tag.find_parent("section") if directory_tag is not None else None
    if directory_section is None and directory_tag is not None:
        directory_section = directory_tag.parent

    table = directory_section.find("table") if directory_section is not None else None
    table_payload: Optional[Dict[str, Any]] = None
    directory_lines: List[str] = []
    if table is not None:
        header_cells = [text_of(cell) for cell in table.find_all("th")]
        if header_cells:
            kept_columns = [column for column in DIRECTORY_COLUMNS if column in header_cells]
            excluded_columns = [column for column in header_cells if column not in kept_columns]
            rows: List[Dict[str, str]] = []
            for row_tag in table.find_all("tr")[1:]:
                cells = [text_of(cell) for cell in row_tag.find_all("td")]
                if len(cells) != len(header_cells):
                    continue
                record = dict(zip(header_cells, cells))
                fund_name = record.get("Fund Name", "")
                if comparable_text(fund_name) == "view all":
                    continue
                rows.append({column: record.get(column, "") for column in kept_columns})
            for row in rows:
                directory_lines.append(
                    "- " + "; ".join(
                        "{}: {}".format(column, row.get(column, "")) for column in kept_columns
                    )
                )
            table_payload = {
                "columns": kept_columns,
                "excluded_columns": excluded_columns,
                "rows": rows,
                "row_count": len(rows),
            }

    key_info_heading = "Key information about HDFC Mutual Fund"
    key_info_tag = find_heading(main, key_info_heading, ("h2", "h3"))
    key_info_section = key_info_tag.parent if key_info_tag is not None else None
    key_info_table = key_info_section.find("table") if key_info_section is not None else None
    key_info_rows: List[Dict[str, Any]] = []
    key_info_lines: List[str] = []
    if key_info_table is not None:
        for row_tag in key_info_table.find_all("tr"):
            cells = [text_of(cell) for cell in row_tag.find_all(["th", "td"])]
            if len(cells) < 2:
                continue
            label = cells[0]
            values = [cell for cell in cells[1:] if cell]
            if not label or not values:
                continue
            key_info_rows.append({"label": label, "values": values})
            key_info_lines.append("- {}: {}".format(label, "; ".join(values)))

    key_map: Dict[str, List[str]] = {
        comparable_text(row["label"]): row["values"] for row in key_info_rows
    }

    def key_values(label: str) -> Optional[str]:
        values = key_map.get(comparable_text(label))
        if not values:
            return None
        return "; ".join(values)

    info_map = {comparable_text(label): value for label, value in info_pairs}

    cover_heading = "{} - AMC overview".format(document_title)
    directory_heading_text = directory_heading
    key_info_heading_text = key_info_heading

    sections: List[Dict[str, Any]] = []
    sections.append(
        make_section(
            source,
            document_title,
            scraped_at_utc,
            1,
            cover_heading,
            "\n".join(cover_lines),
            "Visible AMC header, AUM/scheme-count strip and overview paragraphs",
        )
    )
    if directory_lines:
        sections.append(
            make_section(
                source,
                document_title,
                scraped_at_utc,
                len(sections) + 1,
                directory_heading_text,
                "\n".join(directory_lines),
                "Visible scheme directory <table>; return columns deliberately omitted",
                extra={"table": table_payload},
            )
        )
    if key_info_lines:
        sections.append(
            make_section(
                source,
                document_title,
                scraped_at_utc,
                len(sections) + 1,
                key_info_heading_text,
                "\n".join(key_info_lines),
                "Visible key-information <table> label/value rows",
                extra={"rows": key_info_rows},
            )
        )

    facts: Dict[str, Dict[str, Any]] = {
        "amc_name": make_fact(
            document_title,
            "Visible AMC page <h1>",
            cover_heading,
            missing_reason="No AMC name is visible in the page heading.",
        ),
        "aum": make_fact(
            info_map.get("aum"),
            "Visible AMC info strip, 'AUM' item",
            cover_heading,
            missing_reason="The AMC info strip has no AUM value.",
        ),
        "number_of_schemes": make_fact(
            info_map.get("no of schemes"),
            "Visible AMC info strip, 'No of Schemes' item",
            cover_heading,
            missing_reason="The AMC info strip has no scheme count.",
        ),
        "amc_age": make_fact(
            info_map.get("amc age"),
            "Visible AMC info strip, 'AMC Age' item",
            cover_heading,
            missing_reason="The AMC info strip has no AMC age.",
        ),
        "asset_management_company": make_fact(
            key_values("Asset management company name"),
            "Visible key-information row 'Asset management company name'",
            key_info_heading_text,
            missing_reason="No 'Asset management company name' row is visible.",
        ),
        "amc_incorporation_date": make_fact(
            key_values("AMC Incorporation Date"),
            "Visible key-information row 'AMC Incorporation Date'",
            key_info_heading_text,
            missing_reason="No 'AMC Incorporation Date' row is visible.",
        ),
        "sponsor_name": make_fact(
            key_values("Sponsor name"),
            "Visible key-information row 'Sponsor name'",
            key_info_heading_text,
            missing_reason="No 'Sponsor name' row is visible.",
        ),
        "trustee_organisation": make_fact(
            key_values("Trustee organisation"),
            "Visible key-information row 'Trustee organisation'",
            key_info_heading_text,
            missing_reason="No 'Trustee organisation' row is visible.",
        ),
        "trustees": make_fact(
            key_values("Name of trustees"),
            "Visible key-information row 'Name of trustees'",
            key_info_heading_text,
            missing_reason="No 'Name of trustees' row is visible.",
        ),
        "cio": make_fact(
            key_values("CIO"),
            "Visible key-information row 'CIO'",
            key_info_heading_text,
            missing_reason="No 'CIO' row is visible.",
        ),
        "md": make_fact(
            key_values("MD"),
            "Visible key-information row 'MD'",
            key_info_heading_text,
            missing_reason="No 'MD' row is visible.",
        ),
        "ceo": make_fact(
            key_values("CEO"),
            "Visible key-information row 'CEO'",
            key_info_heading_text,
            missing_reason="No 'CEO' row is visible.",
        ),
        "compliance_officer": make_fact(
            key_values("Compliance Officer"),
            "Visible key-information row 'Compliance Officer'",
            key_info_heading_text,
            missing_reason="No 'Compliance Officer' row is visible.",
        ),
        "investor_service_officer": make_fact(
            key_values("Investor Service Officer"),
            "Visible key-information row 'Investor Service Officer'",
            key_info_heading_text,
            missing_reason="No 'Investor Service Officer' row is visible.",
        ),
        "total_aum": make_fact(
            key_values("Total AUM (as of end of last quarter)"),
            "Visible key-information row 'Total AUM (as of end of last quarter)'",
            key_info_heading_text,
            missing_reason="No 'Total AUM' row is visible.",
        ),
        "address": make_fact(
            key_values("Address"),
            "Visible key-information row 'Address'",
            key_info_heading_text,
            missing_reason="No 'Address' row is visible.",
        ),
    }

    missing_fields = [
        name for name, record in facts.items() if record.get("status") == "missing"
    ]

    notes: List[str] = []
    if table_payload is not None:
        notes.append(
            "The scheme directory table keeps {} visible rows and omits these return "
            "columns: {}.".format(
                table_payload["row_count"],
                ", ".join(table_payload["excluded_columns"]) or "(none)",
            )
        )
        scheme_count = facts["number_of_schemes"]["value"]
        if scheme_count and str(table_payload["row_count"]) != scheme_count:
            notes.append(
                "The page states 'No of Schemes: {}' but its visible directory table lists "
                "{} rows. Both values are recorded exactly as published; the loader does "
                "not reconcile or expand them.".format(scheme_count, table_payload["row_count"])
            )

    return {
        "document_title": document_title,
        "page_type": "amc_overview",
        "sections": sections,
        "facts": facts,
        "missing_fields": missing_fields,
        "excluded_sections": [
            {"heading": heading, "reason": reason} for heading, reason in EXCLUDED_AMC_BLOCKS
        ],
        "notes": notes,
        "visible_corpus": visible_corpus,
        "pills": [],
    }


def read_next_data(soup: BeautifulSoup) -> Tuple[Optional[Any], Optional[str]]:
    node = soup.find("script", id="__NEXT_DATA__")
    if node is None:
        return None, "No __NEXT_DATA__ script was present in the saved HTML."
    payload = node.string or node.get_text()
    if not payload or not payload.strip():
        return None, "The __NEXT_DATA__ script was empty."
    try:
        return json.loads(payload), None
    except json.JSONDecodeError as exc:
        return None, "The __NEXT_DATA__ script was not valid JSON: {}".format(exc)


def normalise_date(value: Any) -> Optional[str]:
    text = clean_ws(value)
    for pattern in ("%d %b %Y", "%d %B %Y", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, pattern).date().isoformat()
        except ValueError:
            continue
    return None


def comparison_record(field: str, visible: Any, embedded: Any, kind: str) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "visible": clean_ws(visible) if visible is not None else None,
        "embedded": embedded,
    }
    if visible is None or clean_ws(visible) == "":
        record["agreement"] = "visible_missing"
        return record
    if embedded is None:
        record["agreement"] = "embedded_missing"
        return record

    if kind == "number":
        visible_number = parsed_amount(visible)
        embedded_number = parsed_amount(embedded)
        if visible_number is None or embedded_number is None:
            record["agreement"] = "uncomparable"
        elif abs(visible_number - embedded_number) < 0.01:
            record["agreement"] = "match"
        else:
            record["agreement"] = "mismatch"
    elif kind == "date":
        visible_date = normalise_date(visible)
        embedded_date = normalise_date(embedded)
        if visible_date is None or embedded_date is None:
            record["agreement"] = "uncomparable"
        elif visible_date == embedded_date:
            record["agreement"] = "match"
        else:
            record["agreement"] = "mismatch"
    else:
        if comparable_text(visible) == comparable_text(embedded):
            record["agreement"] = "match"
        else:
            record["agreement"] = "mismatch"
    return record


def cross_check_scheme(
    facts: Dict[str, Dict[str, Any]],
    next_data: Any,
    parsed: Dict[str, Any],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "available": False,
        "script_id": "__NEXT_DATA__",
        "data_path": "props.pageProps.mfServerSideData",
        "used_for": "verification only; visible page text is authoritative",
        "comparisons": {},
        "mismatches": [],
        "notes": [],
    }
    if not isinstance(next_data, dict):
        result["notes"].append("Embedded JSON could not be read; no cross-check was possible.")
        return result
    try:
        fund_data = next_data["props"]["pageProps"]["mfServerSideData"]
    except (KeyError, TypeError):
        result["notes"].append("No mfServerSideData object was found in __NEXT_DATA__.")
        return result

    result["available"] = True
    checks = (
        ("scheme_name", "scheme_name", "text"),
        ("category", "category", "text"),
        ("sub_category", "sub_category", "text"),
        ("plan_type", "plan_type", "text"),
        ("option_type", "scheme_type", "text"),
        ("expense_ratio", "expense_ratio", "number"),
        ("exit_load", "exit_load", "text"),
        ("benchmark", "benchmark_name", "text"),
        ("min_sip", "min_sip_investment", "number"),
        ("aum", "aum", "number"),
    )
    for fact_key, json_key, kind in checks:
        fact = facts.get(fact_key) or {}
        visible = fact.get("value")
        embedded = fund_data.get(json_key) if isinstance(fund_data, dict) else None
        record = comparison_record(fact_key, visible, embedded, kind)
        result["comparisons"][fact_key] = record
        if record["agreement"] == "mismatch":
            result["mismatches"].append(fact_key)

    lock_fact = facts.get("lock_in") or {}
    embedded_lock = fund_data.get("lock_in") if isinstance(fund_data, dict) else None
    embedded_years = embedded_lock.get("years") if isinstance(embedded_lock, dict) else None
    visible_years = lock_fact.get("years")
    lock_record = comparison_record("lock_in", visible_years, embedded_years, "number")
    result["comparisons"]["lock_in_years"] = lock_record
    if lock_record["agreement"] == "mismatch":
        result["mismatches"].append("lock_in_years")

    nfo_risk = fund_data.get("nfo_risk") if isinstance(fund_data, dict) else None
    visible_risk = (facts.get("riskometer_level") or {}).get("value")
    if nfo_risk and visible_risk:
        if comparable_text(nfo_risk) != comparable_text(visible_risk):
            result["notes"].append(
                "Embedded JSON nfo_risk is '{}' while the visible risk pill is '{}'. "
                "The visible pill is kept; nfo_risk was not used as the risk fact.".format(
                    clean_ws(nfo_risk), visible_risk
                )
            )

    if result["mismatches"]:
        parsed.setdefault("warnings", []).append(
            "Embedded JSON disagrees with visible text for: {}. Visible text was kept.".format(
                ", ".join(result["mismatches"])
            )
        )
    return result


def cross_check_amc(
    facts: Dict[str, Dict[str, Any]],
    next_data: Any,
    parsed: Dict[str, Any],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "available": False,
        "script_id": "__NEXT_DATA__",
        "data_path": "props.pageProps.amcMainPageData",
        "used_for": "verification only; visible page text is authoritative",
        "comparisons": {},
        "mismatches": [],
        "notes": [],
    }
    if not isinstance(next_data, dict):
        result["notes"].append("Embedded JSON could not be read; no cross-check was possible.")
        return result
    try:
        amc_data = next_data["props"]["pageProps"]["amcMainPageData"]
    except (KeyError, TypeError):
        result["notes"].append("No amcMainPageData object was found in __NEXT_DATA__.")
        return result
    if not isinstance(amc_data, list):
        result["notes"].append("amcMainPageData had an unexpected shape; no cross-check was possible.")
        return result

    key_information: Optional[Dict[str, Any]] = None
    embedded_scheme_count: Optional[int] = None
    for item in amc_data:
        if not isinstance(item, dict):
            continue
        if key_information is None and isinstance(item.get("key_information"), dict):
            key_information = item["key_information"]
        if embedded_scheme_count is None and isinstance(item.get("total_results"), int):
            embedded_scheme_count = item["total_results"]
    if key_information is None:
        result["notes"].append("No key_information object was found in amcMainPageData.")
        return result

    result["available"] = True
    checks = (
        ("amc_name", "fund_house", "text"),
        ("asset_management_company", "asset_management_company", "text"),
        ("amc_incorporation_date", "amc_incorporation_date", "date"),
        ("sponsor_name", "sponsor_name", "text"),
        ("trustee_organisation", "trustee_organisation", "text"),
        ("trustees", "name_of_trustee", "text"),
        ("cio", "cio", "text"),
        ("md", "md", "text"),
        ("ceo", "ceo", "text"),
        ("compliance_officer", "compliance_officer", "text"),
        ("investor_service_officer", "investor_service_officer", "text"),
        ("total_aum", "total_aum", "number"),
        ("address", "address", "text"),
    )
    for fact_key, json_key, kind in checks:
        fact = facts.get(fact_key) or {}
        visible = fact.get("value")
        embedded = key_information.get(json_key)
        if isinstance(embedded, list):
            embedded = "; ".join(clean_ws(item) for item in embedded if clean_ws(item))
        record = comparison_record(fact_key, visible, embedded, kind)
        result["comparisons"][fact_key] = record
        if record["agreement"] == "mismatch":
            result["mismatches"].append(fact_key)

    if embedded_scheme_count is not None:
        record = comparison_record(
            "number_of_schemes",
            (facts.get("number_of_schemes") or {}).get("value"),
            embedded_scheme_count,
            "number",
        )
        result["comparisons"]["number_of_schemes"] = record
        if record["agreement"] == "mismatch":
            result["mismatches"].append("number_of_schemes")

    if result["mismatches"]:
        parsed.setdefault("warnings", []).append(
            "Embedded JSON disagrees with visible text for: {}. Visible text was kept.".format(
                ", ".join(result["mismatches"])
            )
        )
    return result


def apply_cross_check(
    facts: Dict[str, Dict[str, Any]], cross_check: Dict[str, Any]
) -> None:
    for field, record in cross_check.get("comparisons", {}).items():
        fact_key = "lock_in" if field == "lock_in_years" else field
        fact = facts.get(fact_key)
        if not fact or fact.get("status") != "present":
            continue
        fact["embedded_json_value"] = record.get("embedded")
        fact["json_agreement"] = record.get("agreement")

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


def load_document(
    source: Dict[str, str],
    manifest: Dict[str, Any],
    manifest_by_id: Dict[str, Dict[str, Any]],
    loaded_at_utc: str,
) -> Dict[str, Any]:
    result = manifest_by_id[source["id"]]
    raw_path = (PROJECT_ROOT / result["saved_filename"]).resolve()
    try:
        raw_bytes = raw_path.read_bytes()
    except OSError as exc:
        raise LoadError("{}: could not read {}: {}".format(source["id"], raw_path, exc))

    digest = sha256_bytes(raw_bytes)
    if digest != result["content_sha256"]:
        raise LoadError(
            "{}: raw HTML SHA-256 does not match the scrape manifest. "
            "The file may have been edited; refusing to clean it.".format(source["id"])
        )
    if len(raw_bytes) != result["file_size_bytes"]:
        raise LoadError(
            "{}: raw HTML size does not match the scrape manifest "
            "({} bytes vs {}).".format(source["id"], len(raw_bytes), result["file_size_bytes"])
        )

    html = raw_bytes.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")
    next_data, next_error = read_next_data(soup)
    scraped_at_utc = result["retrieved_at_utc"]

    if source["page_type"] == "amc_overview":
        parsed = parse_amc_page(source, soup, scraped_at_utc)
    else:
        parsed = parse_scheme_page(source, soup, scraped_at_utc)

    if next_data is not None:
        if source["page_type"] == "amc_overview":
            cross_check = cross_check_amc(parsed["facts"], next_data, parsed)
        else:
            cross_check = cross_check_scheme(parsed["facts"], next_data, parsed)
    else:
        cross_check = {
            "available": False,
            "script_id": "__NEXT_DATA__",
            "used_for": "verification only; visible page text is authoritative",
            "comparisons": {},
            "mismatches": [],
            "notes": [next_error or "Embedded JSON was unavailable."],
        }

    apply_cross_check(parsed["facts"], cross_check)
    parsed.setdefault("warnings", [])
    parsed["notes"].extend(
        note for note in cross_check.get("notes", []) if note not in parsed["notes"]
    )

    required = REQUIRED_AMC_FACTS if source["page_type"] == "amc_overview" else REQUIRED_SCHEME_FACTS
    for field in required:
        fact = parsed["facts"].get(field) or {}
        if fact.get("status") != "present":
            parsed["warnings"].append(
                "Required fact '{}' is missing from the visible page content.".format(field)
            )

    missing_fields = [
        field for field, record in parsed["facts"].items() if record.get("status") == "missing"
    ]

    # Keep the metric, drop the noisy corpus. The corpus is only an in-memory
    # aid; writing it would reintroduce navigation, recommendation widgets and
    # performance content into the cleaned knowledge document.
    visible_text_chars = len(parsed.pop("visible_corpus", ""))

    document: Dict[str, Any] = {
        "document_version": DOCUMENT_VERSION,
        "loader_version": LOADER_VERSION,
        "loaded_at_utc": loaded_at_utc,
        "source_id": source["id"],
        "scheme_name": source["scheme_name"],
        "file_id": source["file_id"],
        "source_url": source["url"],
        "page_type": parsed["page_type"],
        "document_title": parsed["document_title"],
        "scraped_at_utc": scraped_at_utc,
        "scrape_manifest_generated_at_utc": manifest.get("generated_at_utc"),
        "config_file": "config.yaml",
        "scrape_manifest_file": "data/scrape_manifest.json",
        "raw_file": result["saved_filename"],
        "raw_bytes": len(raw_bytes),
        "raw_sha256": digest,
        "manifest_sha256": result["content_sha256"],
        "manifest_file_size_bytes": result["file_size_bytes"],
        "sha256_matches_manifest": True,
        "visible_text_chars": visible_text_chars,
        "page_header_pills": parsed.get("pills", []),
        "facts": parsed["facts"],
        "missing_fields": missing_fields,
        "sections": parsed["sections"],
        "excluded_sections": parsed["excluded_sections"],
        "json_cross_check": cross_check,
        "notes": parsed["notes"],
        "warnings": parsed["warnings"],
    }
    return document


def render_facts_lines(document: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    for field, record in document["facts"].items():
        if record.get("status") == "present":
            suffix_parts: List[str] = []
            if record.get("years") is not None:
                suffix_parts.append("years={}".format(record["years"]))
            if record.get("json_agreement"):
                suffix_parts.append("embedded JSON={}".format(record["json_agreement"]))
            suffix = " ({})".format("; ".join(suffix_parts)) if suffix_parts else ""
            lines.append(
                "- {}: {}{}  [method: {}]".format(
                    field, record["value"], suffix, record.get("extraction_method", "")
                )
            )
        else:
            lines.append(
                "- {}: MISSING - {}".format(field, record.get("reason", "not found"))
            )
    return lines


def render_txt(document: Dict[str, Any]) -> str:
    line = "=" * 78
    thin = "-" * 78
    lines: List[str] = [
        document["document_title"],
        line,
        "Source ID: {}".format(document["source_id"]),
        "Source URL: {}".format(document["source_url"]),
        "Config scheme name: {}".format(document["scheme_name"]),
        "Page type: {}".format(document["page_type"]),
        "Document title (visible): {}".format(document["document_title"]),
        "Scraped at (UTC): {}".format(document["scraped_at_utc"]),
        "Loaded at (UTC): {}".format(document["loaded_at_utc"]),
        "Raw file: {}".format(document["raw_file"]),
        "Raw SHA-256: {}".format(document["raw_sha256"]),
        "SHA-256 matches scrape manifest: yes",
        "Visible page text length: {:,} characters".format(document["visible_text_chars"]),
        "",
        line,
        "KEY FACTS",
        line,
    ]
    lines.extend(render_facts_lines(document))
    lines.append("")
    for section in document["sections"]:
        lines.extend(
            [
                line,
                "SECTION {}: {}".format(section["section_number"], section["heading"]),
                line,
                "Extraction method: {}".format(section["extraction_method"]),
                "Source: {} | {} | scraped {}".format(
                    section["source_id"], section["source_url"], section["scraped_at_utc"]
                ),
                "",
                section["text"],
                "",
            ]
        )

    lines.extend([line, "MISSING FIELDS (recorded, not filled)", line])
    if document["missing_fields"]:
        for field in document["missing_fields"]:
            record = document["facts"].get(field, {})
            lines.append("- {}: {}".format(field, record.get("reason", "not found")))
    else:
        lines.append("(none)")
    lines.append("")

    lines.extend([line, "EXCLUDED CONTENT (not included in the curated text)", line])
    for excluded in document["excluded_sections"]:
        lines.append("- {}: {}".format(excluded["heading"], excluded["reason"]))
    lines.append("")

    lines.extend([line, "NOTES", line])
    if document["notes"]:
        for note in document["notes"]:
            lines.append("- {}".format(note))
    else:
        lines.append("(none)")
    lines.append("")

    lines.extend([line, "EMBEDDED JSON CROSS-CHECK (verification only)", line])
    cross = document.get("json_cross_check", {})
    if cross.get("available"):
        for field, record in cross.get("comparisons", {}).items():
            lines.append(
                "- {}: {} (visible={!r}, embedded={!r})".format(
                    field,
                    record.get("agreement"),
                    record.get("visible"),
                    record.get("embedded"),
                )
            )
    else:
        lines.append(
            "(unavailable) {}".format(
                "; ".join(cross.get("notes", [])) or "no embedded JSON"
            )
        )
    lines.append("")

    if document["warnings"]:
        lines.extend([thin, "LOAD WARNINGS", thin])
        for warning in document["warnings"]:
            lines.append("- {}".format(warning))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_document(document: Dict[str, Any]) -> Tuple[Path, Path]:
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    json_path = CLEANED_DIR / "{}.json".format(document["file_id"])
    txt_path = CLEANED_DIR / "{}.txt".format(document["file_id"])
    json_path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    txt_path.write_text(render_txt(document), encoding="utf-8")
    return json_path, txt_path


def write_load_manifest(payload: Dict[str, Any]) -> None:
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    LOAD_MANIFEST_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    started_at = utc_now()
    print("Phase 3 document loader - local files only, no network requests")
    print("Project: {}".format(PROJECT_ROOT))
    print()

    try:
        sources, _settings = load_config()
        manifest = load_manifest()
        manifest_by_id = validate_manifest_against_config(manifest, sources)
    except LoadError as exc:
        print("FAIL: {}".format(exc))
        return 1

    loaded_at = utc_now()
    summaries: List[Dict[str, Any]] = []
    loaded_count = 0
    failed_count = 0

    for source in sources:
        try:
            document = load_document(source, manifest, manifest_by_id, loaded_at)
            json_path, txt_path = write_document(document)
            section_chars = sum(len(section["text"]) for section in document["sections"])
            warning_count = len(document["warnings"])
            status = "PASS" if warning_count == 0 else "WARNING"
            loaded_count += 1
            print(
                "{} {:7} sections={:<2} chars={:>7,} missing={:<2} warnings={} | {}".format(
                    source["id"],
                    status,
                    len(document["sections"]),
                    section_chars,
                    len(document["missing_fields"]),
                    warning_count,
                    document["document_title"],
                )
            )
            for warning in document["warnings"]:
                print("    WARNING: {}".format(warning))
            summaries.append(
                {
                    "source_id": source["id"],
                    "file_id": source["file_id"],
                    "scheme_name": source["scheme_name"],
                    "document_title": document["document_title"],
                    "page_type": document["page_type"],
                    "status": status,
                    "sections": len(document["sections"]),
                    "section_text_chars": section_chars,
                    "visible_text_chars": document["visible_text_chars"],
                    "missing_fields": document["missing_fields"],
                    "warnings": document["warnings"],
                    "json_file": "data/cleaned/{}.json".format(document["file_id"]),
                    "txt_file": "data/cleaned/{}.txt".format(document["file_id"]),
                    "raw_file": document["raw_file"],
                    "raw_sha256": document["raw_sha256"],
                    "scraped_at_utc": document["scraped_at_utc"],
                    "error": None,
                }
            )
        except Exception as exc:  # keep going so one bad page does not hide the rest
            failed_count += 1
            message = "{}: {}".format(type(exc).__name__, exc)
            print("{} FAIL    {}".format(source["id"], message))
            summaries.append(
                {
                    "source_id": source["id"],
                    "file_id": source["file_id"],
                    "scheme_name": source["scheme_name"],
                    "document_title": None,
                    "page_type": source["page_type"],
                    "status": "FAIL",
                    "sections": 0,
                    "section_text_chars": 0,
                    "visible_text_chars": 0,
                    "missing_fields": [],
                    "warnings": [],
                    "json_file": None,
                    "txt_file": None,
                    "raw_file": manifest_by_id[source["id"]].get("saved_filename"),
                    "raw_sha256": manifest_by_id[source["id"]].get("content_sha256"),
                    "scraped_at_utc": manifest_by_id[source["id"]].get("retrieved_at_utc"),
                    "error": message,
                }
            )

    sections_total = sum(item["sections"] for item in summaries)
    section_chars_total = sum(item["section_text_chars"] for item in summaries)
    warnings_total = sum(len(item["warnings"]) for item in summaries)
    finished_at = utc_now()

    payload = {
        "load_manifest_version": 1,
        "loader_version": LOADER_VERSION,
        "started_at_utc": started_at,
        "generated_at_utc": finished_at,
        "config_file": "config.yaml",
        "scrape_manifest_file": "data/scrape_manifest.json",
        "scrape_manifest_generated_at_utc": manifest.get("generated_at_utc"),
        "documents_expected": len(sources),
        "documents_loaded": loaded_count,
        "documents_failed": failed_count,
        "sections_total": sections_total,
        "cleaned_text_chars_total": section_chars_total,
        "warnings_total": warnings_total,
        "documents": summaries,
    }
    try:
        write_load_manifest(payload)
    except OSError as exc:
        print("WARNING: could not write {}: {}".format(LOAD_MANIFEST_PATH, exc))

    print()
    print("Documents loaded: {}/{}".format(loaded_count, len(sources)))
    print("Documents failed: {}".format(failed_count))
    print("Sections extracted: {}".format(sections_total))
    print("Approx cleaned text: {:,} characters".format(section_chars_total))
    print("Warnings: {}".format(warnings_total))
    print("Output directory: data/cleaned/")
    print("Run manifest: data/cleaned/load_manifest.json")
    print()
    if failed_count:
        print("Overall: FAIL ({} document(s) could not be loaded)".format(failed_count))
        return 1
    print("Overall: PASS - cleaned documents are ready for Phase 4 (not started).")
    return 0


if __name__ == "__main__":
    sys.exit(main())



