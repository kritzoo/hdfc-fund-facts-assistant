#!/usr/bin/env python3
"""Phase 2 scrape-content verifier for the HDFC Mutual Fund Facts Assistant.

This script is READ-ONLY and LOCAL-ONLY:
- it reads config.yaml, data/scrape_manifest.json and the five raw HTML files;
- it never makes network requests, re-scrapes, or modifies raw HTML;
- it writes no files.

It checks whether each saved page is a plausible, complete HTML document for
the expected HDFC source, and separates visible body text from embedded
script/JSON content.

Important limitation:
    "Visible text" here means body text after removing script, style, noscript,
    template and SVG elements. CSS-hidden text is not detected. Keyword
    presence is only a coverage signal, NOT proof that a fact or value is
    correct. Factual values are validated later in Phase 3.

Run from the project root:
    python src/verify_scrape.py
"""

import hashlib
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
MANIFEST_PATH = PROJECT_ROOT / "data" / "scrape_manifest.json"

EXCLUDED_TAGS = {"script", "style", "noscript", "template", "svg"}
SOURCE_KEYS = {"id", "scheme_name", "file_id", "url"}

# Independent canonical allowlist for verification. This is deliberately a
# separate copy from src/scrape.py so the validator does not rely on the code
# that produced the files.
APPROVED_SOURCES = [
    {
        "id": "S1",
        "scheme_name": "HDFC Mutual Fund AMC Overview",
        "file_id": "s1_hdfc_amc_overview",
        "url": "https://groww.in/mutual-funds/amc/hdfc-mutual-funds",
        "aliases": ["HDFC Mutual Fund", "HDFC Asset Management Company"],
        # The AMC overview is not a single scheme page. Its scheme table
        # contains expense ratio, exit load, risk and SIP information;
        # benchmark and lock-in are not expected facts on this page.
        "required_terms": ["expense_ratio", "exit_load", "sip", "risk"],
    },
    {
        "id": "S2",
        "scheme_name": "HDFC Large Cap Fund Direct Growth",
        "file_id": "s2_hdfc_large_cap_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
        "aliases": ["HDFC Large Cap Fund Direct Growth"],
        "required_terms": [
            "expense_ratio",
            "exit_load",
            "sip",
            "risk",
            "benchmark",
        ],
    },
    {
        "id": "S3",
        "scheme_name": "HDFC Flexi Cap Direct Plan Growth",
        "file_id": "s3_hdfc_flexi_cap_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
        "aliases": ["HDFC Flexi Cap Direct Plan Growth"],
        "required_terms": [
            "expense_ratio",
            "exit_load",
            "sip",
            "risk",
            "benchmark",
        ],
    },
    {
        "id": "S4",
        "scheme_name": "HDFC ELSS Tax Saver Fund Direct Plan Growth",
        "file_id": "s4_hdfc_elss_tax_saver_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth",
        "aliases": ["HDFC ELSS Tax Saver Fund Direct Plan Growth"],
        "required_terms": [
            "expense_ratio",
            "exit_load",
            "sip",
            "risk",
            "benchmark",
            "lock_in",
        ],
    },
    {
        "id": "S5",
        "scheme_name": "HDFC Mid Cap Fund Direct Growth",
        "file_id": "s5_hdfc_mid_cap_direct_growth",
        "url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        "aliases": ["HDFC Mid Cap Fund Direct Growth"],
        "required_terms": [
            "expense_ratio",
            "exit_load",
            "sip",
            "risk",
            "benchmark",
        ],
    },
]

TERM_DEFINITIONS = {
    "expense_ratio": (
        "expense ratio",
        r"expense\s*ratio|expenseRatio|expense_ratio",
    ),
    "exit_load": (
        "exit load",
        r"exit\s*load|exitLoad|exit_load",
    ),
    "sip": (
        "SIP",
        r"\bsips?\b|minimumSip|minSip|sipAmount",
    ),
    "risk": (
        "risk / riskometer",
        r"riskometer|riskLevel|\brisk\b",
    ),
    "benchmark": (
        "benchmark",
        r"benchmarks?|benchmarkIndex",
    ),
    "lock_in": (
        "lock-in",
        r"lock[\s-]*in|lockIn|lock_in",
    ),
}

BLOCK_PAGE_PHRASES = [
    "access denied",
    "403 forbidden",
    "request blocked",
    "attention required",
    "verify you are human",
    "captcha",
    "unusual traffic",
    "too many requests",
    "cloudflare",
    "just a moment",
    "enable javascript",
    "page not found",
    "404 not found",
    "something went wrong",
]


class ConfigError(Exception):
    """Raised when config.yaml is not the expected five-source contract."""


class PageParser(HTMLParser):
    """Collect body text, embedded script text and basic document facts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.body_depth = 0
        self.excluded_depth = 0
        self.script_depth = 0
        self.title_depth = 0
        self.tag_count = 0
        self.script_blocks = 0
        self.json_script_blocks = 0
        self.visible_parts: List[str] = []
        self.script_parts: List[str] = []
        self.title_parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag = tag.lower()
        self.tag_count += 1

        if tag == "body":
            self.body_depth += 1
        if tag == "title" and self.body_depth == 0:
            self.title_depth += 1
        if tag in EXCLUDED_TAGS:
            self.excluded_depth += 1
        if tag == "script":
            self.script_depth += 1
            self.script_blocks += 1

            attributes = {key.lower(): (value or "") for key, value in attrs}
            script_type = attributes.get("type", "").lower()
            script_id = attributes.get("id", "")
            if script_type == "application/json" or script_id == "__NEXT_DATA__":
                self.json_script_blocks += 1

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()

        if tag == "body" and self.body_depth:
            self.body_depth -= 1
        if tag == "title" and self.title_depth:
            self.title_depth -= 1
        if tag in EXCLUDED_TAGS and self.excluded_depth:
            self.excluded_depth -= 1
        if tag == "script" and self.script_depth:
            self.script_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.script_depth > 0:
            self.script_parts.append(data)

        if self.excluded_depth == 0 and self.body_depth > 0:
            self.visible_parts.append(data)

        if self.title_depth > 0:
            self.title_parts.append(data)


def normalize_text(parts: List[str]) -> str:
    """Collapse whitespace without changing words or numbers."""
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def contains_phrase(text: str, phrase: str) -> bool:
    """Case-insensitive whitespace-normalized phrase search."""
    normalized_text = re.sub(r"\s+", " ", text).lower()
    normalized_phrase = re.sub(r"\s+", " ", phrase).lower()
    return normalized_phrase in normalized_text


def count_pattern(text: str, pattern: str) -> int:
    return len(re.findall(pattern, text, flags=re.IGNORECASE))


def safe_project_path(value: str, label: str) -> Path:
    """Resolve a relative config path and reject traversal outside the project."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigError("{} must be a non-empty relative path.".format(label))

    path = Path(value.strip())
    if path.is_absolute() or ".." in path.parts:
        raise ConfigError(
            "{} must be relative to the project and may not contain '..'.".format(
                label
            )
        )

    resolved = (PROJECT_ROOT / path).resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError:
        raise ConfigError("{} resolves outside the project.".format(label))
    return resolved


def load_config() -> Tuple[List[Dict[str, Any]], Path]:
    """Load config.yaml and verify exactly the five approved sources."""
    if not CONFIG_PATH.exists():
        raise ConfigError("Missing config.yaml at {}.".format(CONFIG_PATH))

    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError("config.yaml is not valid YAML: {}".format(exc))

    if not isinstance(raw, dict):
        raise ConfigError("config.yaml must contain a YAML mapping.")

    configured = raw.get("sources")
    if not isinstance(configured, list):
        raise ConfigError("config.yaml must contain a 'sources' list.")
    if len(configured) != 5:
        raise ConfigError(
            "Exactly five approved content sources are required; found {}.".format(
                len(configured)
            )
        )

    approved_by_id = {source["id"]: source for source in APPROVED_SOURCES}
    seen_ids = set()
    sources: List[Dict[str, Any]] = []

    for index, item in enumerate(configured, start=1):
        if not isinstance(item, dict):
            raise ConfigError("Source #{} must be a YAML mapping.".format(index))

        extra_keys = set(item.keys()) - SOURCE_KEYS
        missing_keys = SOURCE_KEYS - set(item.keys())
        if extra_keys:
            raise ConfigError(
                "Source #{} has unexpected key(s): {}.".format(
                    index, ", ".join(sorted(extra_keys))
                )
            )
        if missing_keys:
            raise ConfigError(
                "Source #{} is missing key(s): {}.".format(
                    index, ", ".join(sorted(missing_keys))
                )
            )

        source_id = item["id"]
        if not isinstance(source_id, str) or source_id not in approved_by_id:
            raise ConfigError(
                "Source ID {!r} is not approved. Expected S1-S5.".format(source_id)
            )
        if source_id in seen_ids:
            raise ConfigError("Duplicate source ID {!r}.".format(source_id))
        seen_ids.add(source_id)

        approved = approved_by_id[source_id]
        for field in ("scheme_name", "file_id", "url"):
            value = item.get(field)
            if not isinstance(value, str) or value.strip() != approved[field]:
                raise ConfigError(
                    "Source {} field '{}' must be exactly {!r}.".format(
                        source_id, field, approved[field]
                    )
                )

        merged = dict(approved)
        sources.append(merged)

    if seen_ids != set(approved_by_id.keys()):
        raise ConfigError("config.yaml must contain exactly S1, S2, S3, S4 and S5.")

    scraping = raw.get("scraping", {})
    if not isinstance(scraping, dict):
        raise ConfigError("config.yaml 'scraping' must be a mapping.")

    raw_dir_value = scraping.get("html_output_dir", "data/raw")
    raw_dir = safe_project_path(raw_dir_value, "scraping.html_output_dir")

    return sources, raw_dir


def load_manifest() -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Load the manifest, returning a clear error string on failure."""
    if not MANIFEST_PATH.exists():
        return None, "Manifest not found at {}.".format(MANIFEST_PATH)

    try:
        with MANIFEST_PATH.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except json.JSONDecodeError as exc:
        return None, "Manifest is not valid JSON: {}".format(exc)
    except OSError as exc:
        return None, "Could not read manifest: {}".format(exc)

    if not isinstance(manifest, dict):
        return None, "Manifest root must be a JSON object."

    return manifest, None


def resolve_saved_path(value: Any) -> Optional[Path]:
    """Resolve a manifest path inside the project, or return None."""
    if not isinstance(value, str) or not value.strip():
        return None

    path = Path(value.strip())
    resolved = path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError:
        return None
    return resolved


def is_under(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def new_page_state(source: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "source": source,
        "failures": [],
        "warnings": [],
        "notes": [],
        "term_rows": [],
        "status": "PASS",
        "saved_filename": None,
        "manifest": {},
        "visible_chars": 0,
        "word_count": 0,
        "script_chars": 0,
        "script_blocks": 0,
        "json_blocks": 0,
        "title": "",
        "identity": "",
        "html_summary": "",
        "integrity": "",
        "file_size": 0,
    }


def verify_page(
    source: Dict[str, Any],
    entry: Optional[Dict[str, Any]],
    raw_dir: Path,
) -> Dict[str, Any]:
    """Verify one expected page using local files only."""
    state = new_page_state(source)
    expected_path = raw_dir / "{}.html".format(source["file_id"])
    page_path: Optional[Path] = expected_path

    # ---- Manifest entry checks -------------------------------------------
    if entry is None:
        state["failures"].append(
            "No manifest entry exists for {}. The page cannot be traced to an "
            "approved retrieval.".format(source["id"])
        )
        state["manifest"] = {}
    else:
        state["manifest"] = entry

        if entry.get("url") != source["url"]:
            state["failures"].append(
                "Manifest URL does not match the approved URL. Manifest: {!r}; "
                "approved: {!r}.".format(entry.get("url"), source["url"])
            )

        if entry.get("scheme_name") != source["scheme_name"]:
            state["warnings"].append(
                "Manifest scheme_name differs from config: {!r} vs {!r}.".format(
                    entry.get("scheme_name"), source["scheme_name"]
                )
            )

        if entry.get("status") != "success":
            state["failures"].append(
                "Manifest status is {!r}, not 'success'.".format(
                    entry.get("status")
                )
            )
        if entry.get("http_status") != 200:
            state["failures"].append(
                "Manifest HTTP status is {!r}, not 200.".format(
                    entry.get("http_status")
                )
            )
        if entry.get("error"):
            state["failures"].append(
                "Manifest records an error: {}.".format(entry.get("error"))
            )
        if entry.get("redirect_location"):
            state["warnings"].append(
                "Manifest records a redirect location: {!r}. Redirects should "
                "not have been followed.".format(entry.get("redirect_location"))
            )

        content_type = entry.get("content_type")
        if not isinstance(content_type, str) or not content_type.lower().startswith(
            ("text/html", "application/xhtml+xml")
        ):
            state["failures"].append(
                "Manifest Content-Type is {!r}, not HTML.".format(content_type)
            )

        saved = entry.get("saved_filename")
        resolved = resolve_saved_path(saved)
        if resolved is None:
            state["failures"].append(
                "Manifest saved_filename is missing or points outside the "
                "project: {!r}.".format(saved)
            )
        else:
            state["saved_filename"] = resolved.relative_to(PROJECT_ROOT).as_posix()
            page_path = resolved
            if not is_under(resolved, raw_dir):
                state["failures"].append(
                    "Saved file is not under the configured raw directory "
                    "{}: {}.".format(
                        raw_dir.relative_to(PROJECT_ROOT).as_posix(),
                        state["saved_filename"],
                    )
                )
            if resolved != expected_path.resolve():
                state["warnings"].append(
                    "Saved filename differs from the expected path {}.".format(
                        expected_path.relative_to(PROJECT_ROOT).as_posix()
                    )
                )

        retrieved = entry.get("retrieved_at_utc")
        if not isinstance(retrieved, str) or not retrieved.endswith("Z"):
            state["warnings"].append(
                "Manifest retrieved_at_utc is missing or not an explicit UTC "
                "timestamp ending in Z."
            )

    if page_path is None:
        state["failures"].append("No local HTML path is available for this source.")
        return finalize_state(state)

    state["saved_filename"] = page_path.relative_to(PROJECT_ROOT).as_posix()

    # ---- File checks ------------------------------------------------------
    if not page_path.exists():
        state["failures"].append(
            "HTML file does not exist: {}.".format(state["saved_filename"])
        )
        return finalize_state(state)

    if not page_path.is_file():
        state["failures"].append(
            "Saved path is not a regular file: {}.".format(state["saved_filename"])
        )
        return finalize_state(state)

    try:
        raw_bytes = page_path.read_bytes()
    except OSError as exc:
        state["failures"].append("Could not read HTML file: {}.".format(exc))
        return finalize_state(state)

    state["file_size"] = len(raw_bytes)
    if len(raw_bytes) == 0:
        state["failures"].append("HTML file is empty (0 bytes).")
        return finalize_state(state)

    if b"\x00" in raw_bytes:
        state["failures"].append(
            "HTML file contains NUL bytes, so it is not a normal text HTML file."
        )

    actual_hash = hashlib.sha256(raw_bytes).hexdigest()
    manifest_hash = None
    manifest_size = None
    if entry is not None:
        manifest_hash = entry.get("content_sha256")
        manifest_size = entry.get("file_size_bytes")

    if isinstance(manifest_size, int):
        if manifest_size != len(raw_bytes):
            state["warnings"].append(
                "Actual file size ({:,} bytes) differs from manifest "
                "file_size_bytes ({:,} bytes).".format(len(raw_bytes), manifest_size)
            )
    else:
        state["warnings"].append(
            "Manifest file_size_bytes is missing, so size integrity cannot be "
            "confirmed."
        )

    if isinstance(manifest_hash, str) and manifest_hash:
        if manifest_hash.lower() != actual_hash:
            state["failures"].append(
                "SHA-256 mismatch. Manifest records {} but the local file is {}. "
                "The file may have been edited or corrupted after scraping.".format(
                    manifest_hash, actual_hash
                )
            )
        else:
            state["integrity"] = "SHA-256 and file size match manifest"
    else:
        state["warnings"].append(
            "Manifest content_sha256 is missing, so file integrity cannot be "
            "confirmed."
        )

    text = raw_bytes.decode("utf-8", errors="replace")
    if "\ufffd" in text:
        state["warnings"].append(
            "The file contains UTF-8 replacement characters; encoding is not "
            "clean."
        )

    # ---- HTML structure checks -------------------------------------------
    doctype = text.lstrip().lower().startswith("<!doctype html")
    has_html = bool(re.search(r"<html\b", text, re.IGNORECASE))
    has_head = bool(re.search(r"<head\b", text, re.IGNORECASE))
    has_body = bool(re.search(r"<body\b", text, re.IGNORECASE))
    has_close_body = bool(re.search(r"</body\s*>", text, re.IGNORECASE))
    has_close_html = bool(re.search(r"</html\s*>", text, re.IGNORECASE))

    parser = PageParser()
    parse_error = None
    try:
        parser.feed(text)
        parser.close()
    except Exception as exc:  # HTMLParser is lenient; this is a safety net.
        parse_error = str(exc)

    if parse_error:
        state["failures"].append("HTML parsing failed: {}.".format(parse_error))
    if not has_html:
        state["failures"].append("Missing <html> tag; file does not look like HTML.")
    if not has_body:
        state["failures"].append("Missing <body> tag; file is not a normal HTML page.")
    if parser.tag_count < 20:
        state["failures"].append(
            "Only {} HTML tags found; this looks like an empty shell, not a full "
            "page.".format(parser.tag_count)
        )
    if not doctype:
        state["warnings"].append("Missing <!DOCTYPE html> declaration.")
    if not has_head:
        state["warnings"].append("Missing <head> section.")
    if not has_close_body:
        state["warnings"].append("Missing closing </body> tag.")
    if not has_close_html:
        state["warnings"].append("Missing closing </html> tag.")

    visible_text = normalize_text(parser.visible_parts)
    script_text = normalize_text(parser.script_parts)
    title = normalize_text(parser.title_parts)

    state["visible_chars"] = len(visible_text)
    state["word_count"] = len(re.findall(r"\b[\w'-]+\b", visible_text))
    state["script_chars"] = len(script_text)
    state["script_blocks"] = parser.script_blocks
    state["json_blocks"] = parser.json_script_blocks
    state["title"] = title
    state["html_summary"] = (
        "doctype={}, html={}, head={}, body={}, tags={}, parse={}".format(
            "yes" if doctype else "no",
            "yes" if has_html else "no",
            "yes" if has_head else "no",
            "yes" if has_body else "no",
            parser.tag_count,
            "ok" if not parse_error else "error",
        )
    )

    # ---- Empty-shell and access-error checks -----------------------------
    if state["visible_chars"] < 200:
        state["failures"].append(
            "Only {} characters of visible body text found. This looks like an "
            "empty JavaScript shell or a failed page.".format(state["visible_chars"])
        )
    elif state["visible_chars"] < 1000:
        state["warnings"].append(
            "Only {} characters of visible body text found; content is unusually "
            "thin.".format(state["visible_chars"])
        )

    searchable_visible = "{} {}".format(title, visible_text).lower()
    block_hits = [phrase for phrase in BLOCK_PAGE_PHRASES if phrase in searchable_visible]
    if block_hits:
        state["failures"].append(
            "Possible access-error/block page wording found: {}.".format(
                ", ".join(repr(phrase) for phrase in block_hits)
            )
        )

    if "hdfc" not in visible_text.lower():
        state["failures"].append(
            "No 'HDFC' text was found in the visible body; the page may be "
            "irrelevant or a shell."
        )

    # ---- Identity checks --------------------------------------------------
    aliases = source.get("aliases", [source["scheme_name"]])
    visible_alias = next(
        (alias for alias in aliases if contains_phrase(visible_text, alias)), None
    )
    title_alias = next(
        (alias for alias in aliases if contains_phrase(title, alias)), None
    )
    script_alias = next(
        (alias for alias in aliases if contains_phrase(script_text, alias)), None
    )

    if visible_alias:
        state["identity"] = (
            "PASS — expected identity {!r} found in visible body text.".format(
                visible_alias
            )
        )
        if visible_alias != source["scheme_name"]:
            state["notes"].append(
                "Config label {!r} is descriptive; the page visibly identifies "
                "itself as {!r}.".format(source["scheme_name"], visible_alias)
            )
    elif title_alias:
        state["identity"] = (
            "WARNING — identity found only in the page title, not the visible "
            "body."
        )
        state["warnings"].append(
            "Expected identity {!r} appears in the title but not in visible body "
            "text.".format(title_alias)
        )
    elif script_alias:
        state["identity"] = (
            "WARNING — identity found only in embedded scripts/JSON, not visible "
            "body text."
        )
        state["warnings"].append(
            "Expected identity {!r} appears only in scripts/JSON. Do not treat "
            "script metadata as visible page content without Phase 3 review.".format(
                script_alias
            )
        )
    else:
        state["identity"] = "FAIL — expected identity was not found anywhere."
        state["failures"].append(
            "Expected HDFC identity {!r} was not found in visible text, title, "
            "or scripts. This is probably the wrong page.".format(
                source["scheme_name"]
            )
        )

    # ---- Fact-term coverage ----------------------------------------------
    required = set(source["required_terms"])
    for term_key, (label, pattern) in TERM_DEFINITIONS.items():
        visible_count = count_pattern(visible_text, pattern)
        script_count = count_pattern(script_text, pattern)
        applicable = term_key in required

        if not applicable:
            result = "N/A for this page"
        elif visible_count > 0:
            result = "visible"
        elif script_count > 0:
            result = "script/JSON only"
            state["warnings"].append(
                "Required term {!r} appears only in embedded scripts/JSON, not in "
                "visible body text. Review before Phase 3; do not assume the fact "
                "is page-visible.".format(label)
            )
        else:
            result = "not found"
            state["warnings"].append(
                "Required term {!r} was not found in visible text or scripts. The "
                "page may use different wording or the fact may be missing. Do "
                "not assume it exists.".format(label)
            )

        state["term_rows"].append(
            {
                "key": term_key,
                "label": label,
                "applicable": applicable,
                "visible_count": visible_count,
                "script_count": script_count,
                "result": result,
            }
        )

    # Literal "riskometer" is useful context. Some pages express risk as
    # "Very High Risk" instead of using the word "riskometer".
    if "risk" in required:
        riskometer_visible = count_pattern(visible_text, r"riskometer")
        riskometer_script = count_pattern(script_text, r"riskometer")
        if riskometer_visible == 0:
            if riskometer_script > 0:
                state["notes"].append(
                    "Literal 'riskometer' appears only in scripts/JSON, not in "
                    "visible text. Check how the risk level is presented."
                )
            else:
                state["notes"].append(
                    "Literal 'riskometer' was not found; the page may present the "
                    "risk level as a phrase such as 'Very High Risk'."
                )

    # General context notes, not warning conditions.
    state["notes"].append(
        "Visible text excludes script, style, noscript, template and SVG content; "
        "CSS-hidden text is not detected."
    )
    state["notes"].append(
        "Keyword presence is only a coverage signal. It does not prove that a "
        "value (for example an expense ratio or exit load) is correct."
    )
    if state["script_chars"] > state["visible_chars"]:
        state["notes"].append(
            "Embedded scripts/JSON are larger than the visible body text; they "
            "were intentionally excluded from visible-content checks."
        )

    return finalize_state(state)


def finalize_state(state: Dict[str, Any]) -> Dict[str, Any]:
    if state["failures"]:
        state["status"] = "FAIL"
    elif state["warnings"]:
        state["status"] = "WARNING"
    else:
        state["status"] = "PASS"
    return state


def print_header(
    sources: List[Dict[str, Any]],
    manifest: Optional[Dict[str, Any]],
    manifest_error: Optional[str],
) -> None:
    print("HDFC Mutual Fund Facts Assistant — Phase 2 scrape verification")
    print("Mode: LOCAL FILES ONLY — no network requests, no re-scraping, no writes.")
    print("Project: {}".format(PROJECT_ROOT))
    print("Config:  {}".format(CONFIG_PATH.relative_to(PROJECT_ROOT).as_posix()))
    print("Manifest: {}".format(MANIFEST_PATH.relative_to(PROJECT_ROOT).as_posix()))
    print("Approved content sources required: {}".format(len(sources)))
    print("")

    if manifest_error:
        print("[FAIL] Manifest problem: {}".format(manifest_error))
    elif manifest:
        print(
            "Manifest generated: {} | source entries: {} | summary: {} succeeded, "
            "{} failed, {} skipped".format(
                manifest.get("generated_at_utc", "unknown"),
                len(manifest.get("results", []))
                if isinstance(manifest.get("results"), list)
                else "invalid",
                manifest.get("summary", {}).get("succeeded", "?"),
                manifest.get("summary", {}).get("failed", "?"),
                manifest.get("summary", {}).get("skipped", "?"),
            )
        )
        robots = manifest.get("robots", {})
        if isinstance(robots, dict):
            print(
                "Robots check at scrape time: {} (HTTP {}) | snapshot: {} | "
                "not a content source".format(
                    robots.get("status", "unknown"),
                    robots.get("http_status", "unknown"),
                    robots.get("snapshot_filename") or "none",
                )
            )
    print("")


def print_page(state: Dict[str, Any]) -> None:
    source = state["source"]
    print("-" * 78)
    print("{} — {}".format(source["id"], source["scheme_name"]))
    print("Status: {}".format(state["status"]))
    print("URL: {}".format(source["url"]))
    print("File: {}".format(state["saved_filename"] or "(not available)"))

    entry = state["manifest"]
    if entry:
        print(
            "Manifest: status={!r}, HTTP {!r}, file_size_bytes={!r}, error={!r}".format(
                entry.get("status"),
                entry.get("http_status"),
                entry.get("file_size_bytes"),
                entry.get("error"),
            )
        )
    else:
        print("Manifest: (no usable entry)")

    if state["integrity"]:
        print("Integrity: {}".format(state["integrity"]))
    print("HTML: {}".format(state["html_summary"] or "(not parsed)"))
    print(
        "Visible text: {:,} chars / {:,} words".format(
            state["visible_chars"], state["word_count"]
        )
    )
    print(
        "Embedded scripts/JSON: {:,} chars, {} script blocks, {} JSON blocks "
        "(excluded from visible checks)".format(
            state["script_chars"], state["script_blocks"], state["json_blocks"]
        )
    )
    print("Title: {}".format(state["title"] or "(none)"))
    print("Identity: {}".format(state["identity"] or "(not checked)"))

    if state["term_rows"]:
        print("Fact-term coverage:")
        print(
            "  {:<16} {:<9} {:>8} {:>8}  {}".format(
                "Term", "Applicable", "Visible", "Scripts", "Result"
            )
        )
        for row in state["term_rows"]:
            print(
                "  {:<16} {:<9} {:>8} {:>8}  {}".format(
                    row["label"],
                    "yes" if row["applicable"] else "no",
                    row["visible_count"] if row["applicable"] else "-",
                    row["script_count"] if row["applicable"] else "-",
                    row["result"],
                )
            )

    if state["warnings"]:
        print("Warnings:")
        for warning in state["warnings"]:
            print("  - {}".format(warning))

    if state["failures"]:
        print("Failures:")
        for failure in state["failures"]:
            print("  - {}".format(failure))

    if state["notes"]:
        print("Notes:")
        for note in state["notes"]:
            print("  - {}".format(note))
    print("")


def run_global_checks(
    sources: List[Dict[str, Any]],
    manifest: Optional[Dict[str, Any]],
    manifest_error: Optional[str],
    raw_dir: Path,
) -> Tuple[List[Tuple[str, str]], Dict[str, Dict[str, Any]], int]:
    """Return global check results, manifest entries by ID, and duplicate count."""
    checks: List[Tuple[str, str]] = []
    entries_by_id: Dict[str, Dict[str, Any]] = {}
    duplicate_count = 0

    if manifest_error or manifest is None:
        checks.append(
            (
                "FAIL",
                "Manifest could not be loaded, so entries cannot be verified. "
                "{}".format(manifest_error or "No manifest data."),
            )
        )
        results = []
    else:
        results = manifest.get("results")
        if not isinstance(results, list):
            checks.append(("FAIL", "Manifest 'results' is not a list."))
            results = []

    expected_ids = {source["id"] for source in sources}

    if len(results) == 5:
        checks.append(("PASS", "Manifest contains exactly five result entries."))
    else:
        checks.append(
            (
                "FAIL",
                "Manifest must contain exactly five result entries; found {}.".format(
                    len(results)
                ),
            )
        )

    for entry in results:
        if not isinstance(entry, dict):
            continue
        source_id = entry.get("id")
        if source_id in entries_by_id:
            duplicate_count += 1
        elif isinstance(source_id, str):
            entries_by_id[source_id] = entry

    if duplicate_count:
        checks.append(
            (
                "FAIL",
                "Manifest contains {} duplicate source ID(s).".format(duplicate_count),
            )
        )
    else:
        checks.append(("PASS", "Manifest source IDs are unique."))

    found_ids = set(entries_by_id.keys())
    missing_ids = expected_ids - found_ids
    extra_ids = found_ids - expected_ids
    if missing_ids:
        checks.append(
            (
                "FAIL",
                "Manifest is missing expected source(s): {}.".format(
                    ", ".join(sorted(missing_ids))
                ),
            )
        )
    if extra_ids:
        checks.append(
            (
                "FAIL",
                "Manifest contains unapproved source ID(s): {}.".format(
                    ", ".join(sorted(extra_ids))
                ),
            )
        )
    if not missing_ids and not extra_ids:
        checks.append(("PASS", "Manifest contains exactly S1, S2, S3, S4 and S5."))

    for source in sources:
        entry = entries_by_id.get(source["id"])
        if entry is None:
            continue
        if entry.get("url") != source["url"]:
            checks.append(
                (
                    "FAIL",
                    "{} manifest URL is not the approved URL: {!r}.".format(
                        source["id"], entry.get("url")
                    ),
                )
            )
    if all(
        entries_by_id.get(source["id"], {}).get("url") == source["url"]
        for source in sources
    ):
        checks.append(("PASS", "All manifest URLs match the approved URLs."))

    if manifest is not None:
        summary = manifest.get("summary")
        if isinstance(summary, dict):
            actual_success = sum(
                1 for entry in results if isinstance(entry, dict) and entry.get("status") == "success"
            )
            actual_failed = sum(
                1 for entry in results if isinstance(entry, dict) and entry.get("status") == "failed"
            )
            actual_skipped = sum(
                1 for entry in results if isinstance(entry, dict) and entry.get("status") == "skipped"
            )
            expected_summary = {
                "total": len(results),
                "succeeded": actual_success,
                "failed": actual_failed,
                "skipped": actual_skipped,
            }
            if all(summary.get(key) == value for key, value in expected_summary.items()):
                checks.append(("PASS", "Manifest summary counts match its results."))
            else:
                checks.append(
                    (
                        "WARNING",
                        "Manifest summary does not match its results: manifest={}, "
                        "calculated={}.".format(summary, expected_summary),
                    )
                )
        else:
            checks.append(("WARNING", "Manifest has no readable summary object."))

    expected_files = {
        (raw_dir / "{}.html".format(source["file_id"])).resolve()
        for source in sources
    }
    actual_files = {path.resolve() for path in raw_dir.glob("*.html")}
    extra_files = sorted(actual_files - expected_files)
    if extra_files:
        checks.append(
            (
                "WARNING",
                "Unexpected HTML file(s) in {}: {}. These are not approved "
                "content sources and must not be ingested.".format(
                    raw_dir.relative_to(PROJECT_ROOT).as_posix(),
                    ", ".join(
                        path.relative_to(PROJECT_ROOT).as_posix()
                        for path in extra_files
                    ),
                ),
            )
        )
    else:
        checks.append(
            (
                "PASS",
                "No unexpected HTML files were found in {}.".format(
                    raw_dir.relative_to(PROJECT_ROOT).as_posix()
                ),
            )
        )

    robots_path = MANIFEST_PATH.parent.parent / "data" / "raw" / "robots.txt"
    if manifest and isinstance(manifest.get("robots"), dict):
        snapshot = manifest["robots"].get("snapshot_filename")
        if snapshot:
            snapshot_path = resolve_saved_path(snapshot)
            if snapshot_path and snapshot_path.exists():
                checks.append(
                    (
                        "PASS",
                        "robots.txt snapshot exists at {} and is excluded from "
                        "content sources.".format(snapshot),
                    )
                )
            else:
                checks.append(
                    (
                        "WARNING",
                        "robots.txt snapshot is recorded but missing locally: "
                        "{}.".format(snapshot),
                    )
                )
        else:
            checks.append(
                ("WARNING", "Manifest does not record a robots.txt snapshot.")
            )
    elif robots_path.exists():
        checks.append(
            (
                "PASS",
                "robots.txt snapshot exists locally and is not a content source.",
            )
        )
    else:
        checks.append(("WARNING", "No robots.txt snapshot is available for audit."))

    return checks, entries_by_id, duplicate_count


def main() -> int:
    print("Starting local verification...")
    print("")

    try:
        sources, raw_dir = load_config()
    except ConfigError as exc:
        print_header([], None, str(exc))
        print("GLOBAL CHECKS")
        print("  [FAIL] config.yaml is not the approved five-source contract.")
        print("  {}".format(exc))
        print("")
        print("Overall: FAIL — fix config.yaml before validating pages.")
        return 1

    manifest, manifest_error = load_manifest()
    print_header(sources, manifest, manifest_error)

    checks, entries_by_id, _ = run_global_checks(
        sources, manifest, manifest_error, raw_dir
    )

    print("GLOBAL CHECKS")
    for status, message in checks:
        print("  [{}] {}".format(status, message))
    print("")

    page_states = []
    for source in sources:
        state = verify_page(source, entries_by_id.get(source["id"]), raw_dir)
        page_states.append(state)
        print_page(state)

    pass_count = sum(1 for state in page_states if state["status"] == "PASS")
    warning_count = sum(1 for state in page_states if state["status"] == "WARNING")
    fail_count = sum(1 for state in page_states if state["status"] == "FAIL")

    global_failures = sum(1 for status, _ in checks if status == "FAIL")
    global_warnings = sum(1 for status, _ in checks if status == "WARNING")

    print("=" * 78)
    print("OVERALL SUMMARY")
    print(
        "  Pages: PASS={}, WARNING={}, FAIL={}".format(
            pass_count, warning_count, fail_count
        )
    )
    print(
        "  Global checks: FAIL={}, WARNING={}".format(
            global_failures, global_warnings
        )
    )
    print("")
    print("How to interpret this report:")
    print(
        "  PASS    = local file, HTML structure, identity and applicable fact "
        "terms look plausible."
    )
    print(
        "  WARNING = inspect the listed issue before Phase 3. A missing or "
        "script-only term does not prove the fact is absent."
    )
    print(
        "  FAIL    = do not proceed to Phase 3 until the listed problem is fixed."
    )
    print(
        "  PASS/FAIL here is structural only. Keyword matches do NOT prove that "
        "factual values are correct; Phase 3 must extract and validate facts."
    )

    total_failures = fail_count + global_failures
    total_warnings = warning_count + global_warnings

    print("")
    if total_failures:
        print(
            "Overall: FAIL — {} failure(s), {} warning(s). Do not run Phase 3 "
            "yet.".format(total_failures, total_warnings)
        )
        return 1
    if total_warnings:
        print(
            "Overall: PASS WITH WARNINGS — {} warning(s). Review them before "
            "Phase 3.".format(total_warnings)
        )
        return 0

    print("Overall: PASS — all five local pages passed structural checks.")
    print("Next: review the notes, then proceed to Phase 3 document loading.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
