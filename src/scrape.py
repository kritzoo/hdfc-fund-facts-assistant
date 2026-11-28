#!/usr/bin/env python3
"""Phase 2 scraper for the HDFC Mutual Fund Facts Assistant.

This script:
- reads exactly five approved Groww content URLs from config.yaml;
- checks Groww's robots.txt before making content requests;
- fetches each approved page once, without following links or redirects;
- saves successful responses as raw HTML under data/raw/;
- writes data/scrape_manifest.json with per-page status and metadata.

It does NOT clean, chunk, embed, store, or answer questions. Those are later phases.

Run from the project root with:
    python src/scrape.py
"""

import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# robots.txt is an access-policy check only. It is NOT a sixth content source
# and is never written to the knowledge base.
ROBOTS_URL = "https://groww.in/robots.txt"
ROBOTS_USER_AGENT_TOKEN = "HDFC-Fund-Facts-Assistant"

SCRAPER_VERSION = "phase2-scraper-v1"
STOP_ON_HTTP_STATUS = {401, 403, 429, 451, 503}
REDIRECT_STATUS_CODES = set(range(300, 400))

# Canonical allowlist. config.yaml must match this exactly. Keeping a second
# copy in code prevents accidental scope creep from a config edit.
CANONICAL_SOURCES = [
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
]

SOURCE_KEYS = {"id", "scheme_name", "file_id", "url"}
SCRAPING_KEYS = {
    "user_agent",
    "request_timeout_seconds",
    "delay_between_requests_seconds",
    "max_response_bytes",
    "html_output_dir",
    "manifest_path",
    "robots_snapshot_path",
}


class ConfigError(Exception):
    """Raised when config.yaml does not match the approved scraping contract."""


def utc_now() -> str:
    """Return the current UTC time as an ISO 8601 string ending in Z."""
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def safe_project_path(value: str, label: str) -> Path:
    """Resolve a config path inside the project and reject path traversal."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigError("{} must be a non-empty relative path.".format(label))

    path = Path(value.strip())
    if path.is_absolute() or ".." in path.parts:
        raise ConfigError(
            "{} must be a relative path inside the project (no absolute paths "
            "or '..').".format(label)
        )
    return PROJECT_ROOT / path


def load_config() -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """Load and strictly validate config.yaml."""
    if not CONFIG_PATH.exists():
        raise ConfigError(
            "config.yaml was not found at {}. Run this script from the project "
            "root.".format(CONFIG_PATH)
        )

    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError("config.yaml is not valid YAML: {}".format(exc))

    if not isinstance(raw, dict):
        raise ConfigError("config.yaml must contain a YAML mapping.")

    unknown_top_level = set(raw.keys()) - {"sources", "scraping", "chunking", "embedding", "vector_db", "retrieval"}
    if unknown_top_level:
        raise ConfigError(
            "Unknown top-level config key(s): {}. Only 'sources', 'scraping', "
            "'chunking', 'embedding', 'vector_db' and 'retrieval' are allowed.".format(", ".join(sorted(unknown_top_level)))
        )

    configured_sources = raw.get("sources")
    if not isinstance(configured_sources, list):
        raise ConfigError("config.yaml must contain a 'sources' list.")
    if len(configured_sources) != 5:
        raise ConfigError(
            "Exactly five approved sources are required; found {}.".format(
                len(configured_sources)
            )
        )

    expected_by_id = {source["id"]: source for source in CANONICAL_SOURCES}
    seen_ids = set()
    sources = []

    for index, item in enumerate(configured_sources, start=1):
        if not isinstance(item, dict):
            raise ConfigError("Source #{} must be a YAML mapping.".format(index))

        extra_keys = set(item.keys()) - SOURCE_KEYS
        missing_keys = SOURCE_KEYS - set(item.keys())
        if extra_keys:
            raise ConfigError(
                "Source #{} has unexpected key(s): {}. Only id, scheme_name, "
                "file_id and url are allowed.".format(
                    index, ", ".join(sorted(extra_keys))
                )
            )
        if missing_keys:
            raise ConfigError(
                "Source #{} is missing key(s): {}.".format(
                    index, ", ".join(sorted(missing_keys))
                )
            )

        for key in SOURCE_KEYS:
            if not isinstance(item[key], str) or not item[key].strip():
                raise ConfigError(
                    "Source #{} field '{}' must be a non-empty string.".format(
                        index, key
                    )
                )

        source_id = item["id"].strip()
        if source_id not in expected_by_id:
            raise ConfigError(
                "Source ID '{}' is not approved. Expected only S1-S5.".format(
                    source_id
                )
            )
        if source_id in seen_ids:
            raise ConfigError("Duplicate source ID '{}'.".format(source_id))
        seen_ids.add(source_id)

        expected = expected_by_id[source_id]
        for field in ("scheme_name", "file_id", "url"):
            if item[field].strip() != expected[field]:
                raise ConfigError(
                    "Source {} field '{}' does not match the approved value. "
                    "Expected: {!r}".format(source_id, field, expected[field])
                )

        if not re.fullmatch(r"[a-z0-9_]+", item["file_id"].strip()):
            raise ConfigError(
                "Source {} file_id may contain only lowercase letters, digits "
                "and underscores.".format(source_id)
            )

        parsed = urlparse(item["url"].strip())
        if (
            parsed.scheme != "https"
            or parsed.netloc != "groww.in"
            or parsed.query
            or parsed.fragment
        ):
            raise ConfigError(
                "Source {} URL is not an approved clean https://groww.in "
                "page: {}".format(source_id, item["url"])
            )

        sources.append(
            {
                "id": source_id,
                "scheme_name": item["scheme_name"].strip(),
                "file_id": item["file_id"].strip(),
                "url": item["url"].strip(),
            }
        )

    if seen_ids != set(expected_by_id.keys()):
        raise ConfigError("config.yaml must contain exactly S1, S2, S3, S4 and S5.")

    settings = raw.get("scraping")
    if not isinstance(settings, dict):
        raise ConfigError("config.yaml must contain a 'scraping' mapping.")

    unknown_settings = set(settings.keys()) - SCRAPING_KEYS
    missing_settings = SCRAPING_KEYS - set(settings.keys())
    if unknown_settings:
        raise ConfigError(
            "Unknown scraping setting(s): {}.".format(
                ", ".join(sorted(unknown_settings))
            )
        )
    if missing_settings:
        raise ConfigError(
            "Missing scraping setting(s): {}.".format(
                ", ".join(sorted(missing_settings))
            )
        )

    user_agent = settings["user_agent"]
    if not isinstance(user_agent, str) or not user_agent.strip():
        raise ConfigError("scraping.user_agent must be a non-empty string.")
    if len(user_agent) > 300:
        raise ConfigError("scraping.user_agent is unreasonably long.")

    try:
        timeout = float(settings["request_timeout_seconds"])
        delay = float(settings["delay_between_requests_seconds"])
        max_response_bytes = int(settings["max_response_bytes"])
    except (TypeError, ValueError):
        raise ConfigError(
            "Timeout, delay and max_response_bytes must be numeric values."
        )

    if timeout < 10 or timeout > 120:
        raise ConfigError(
            "scraping.request_timeout_seconds must be between 10 and 120."
        )
    if delay < 3:
        raise ConfigError(
            "scraping.delay_between_requests_seconds must be at least 3 seconds "
            "to keep requests polite."
        )
    if max_response_bytes < 1024 or max_response_bytes > 20_000_000:
        raise ConfigError(
            "scraping.max_response_bytes must be between 1024 and 20,000,000."
        )

    parsed_settings = {
        "user_agent": user_agent.strip(),
        "request_timeout_seconds": timeout,
        "delay_between_requests_seconds": delay,
        "max_response_bytes": max_response_bytes,
        "html_output_dir": safe_project_path(
            settings["html_output_dir"], "scraping.html_output_dir"
        ),
        "manifest_path": safe_project_path(
            settings["manifest_path"], "scraping.manifest_path"
        ),
        "robots_snapshot_path": safe_project_path(
            settings["robots_snapshot_path"], "scraping.robots_snapshot_path"
        ),
    }

    return sources, parsed_settings


def atomic_write_bytes(path: Path, content: bytes) -> None:
    """Write bytes to a temporary file, then atomically replace the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".part")
    with temporary_path.open("wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    temporary_path.replace(path)


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON to disk atomically."""
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    atomic_write_bytes(path, serialized.encode("utf-8"))


def build_session(user_agent: str) -> requests.Session:
    """Create a session with an honest User-Agent. Redirects stay disabled."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    return session


def fetch_robots(
    session: requests.Session,
    settings: Dict[str, Any],
) -> Tuple[Dict[str, Any], Optional[RobotFileParser], Optional[str]]:
    """Fetch and parse robots.txt without following redirects.

    Returns:
        (manifest_robots_info, parser_or_None, robots_text_or_None)

    parser is None when access rules could not be verified safely. In that case
    the caller must not scrape any content page.
    """
    info = {
        "url": ROBOTS_URL,
        "checked_at_utc": utc_now(),
        "status": "unavailable",
        "http_status": None,
        "redirect_location": None,
        "snapshot_filename": None,
        "error": None,
    }

    try:
        response = session.get(
            ROBOTS_URL,
            allow_redirects=False,
            timeout=settings["request_timeout_seconds"],
        )
    except requests.RequestException as exc:
        info["error"] = "Could not fetch robots.txt: {}".format(exc)
        return info, None, None

    info["http_status"] = response.status_code

    if 300 <= response.status_code < 400:
        location = response.headers.get("Location")
        info["status"] = "redirect_not_followed"
        info["redirect_location"] = location
        info["error"] = (
            "robots.txt returned HTTP {} and a redirect to {!r}. Redirects are "
            "disabled; review manually before scraping.".format(
                response.status_code, location
            )
        )
        return info, None, None

    if response.status_code == 404:
        # No robots.txt means no published rules; an empty parser allows access.
        parser = RobotFileParser()
        parser.set_url(ROBOTS_URL)
        parser.parse([])
        info["status"] = "not_found_no_rules"
        return info, parser, None

    if response.status_code != 200:
        info["error"] = (
            "robots.txt returned HTTP {}. Not scraping because access rules "
            "could not be verified.".format(response.status_code)
        )
        return info, None, None

    text = response.text
    parser = RobotFileParser()
    parser.set_url(ROBOTS_URL)
    parser.parse(text.splitlines())

    info["status"] = "loaded"
    return info, parser, text


def robots_allows(parser: RobotFileParser, url: str) -> bool:
    """Return True only when robots.txt explicitly permits this URL."""
    try:
        return bool(parser.can_fetch(ROBOTS_USER_AGENT_TOKEN, url))
    except Exception:
        return False


def new_result(source: Dict[str, str]) -> Dict[str, Any]:
    """Create a manifest result entry for one source."""
    return {
        "id": source["id"],
        "scheme_name": source["scheme_name"],
        "url": source["url"],
        "status": "failed",
        "http_status": None,
        "retrieved_at_utc": utc_now(),
        "saved_filename": None,
        "file_size_bytes": None,
        "content_sha256": None,
        "content_type": None,
        "redirect_location": None,
        "error": None,
    }


def fetch_page(
    session: requests.Session,
    source: Dict[str, str],
    settings: Dict[str, Any],
) -> Tuple[Dict[str, Any], bool]:
    """Fetch one approved page and save it only on a valid success.

    Returns:
        (manifest_result, should_stop_remaining_requests)
    """
    result = new_result(source)
    timeout = settings["request_timeout_seconds"]
    max_bytes = settings["max_response_bytes"]
    output_dir = settings["html_output_dir"]

    try:
        with session.get(
            source["url"],
            allow_redirects=False,
            timeout=timeout,
            stream=True,
        ) as response:
            result["http_status"] = response.status_code

            if 300 <= response.status_code < 400:
                location = response.headers.get("Location")
                result["redirect_location"] = location
                result["error"] = (
                    "HTTP {} redirect to {!r} was not followed. The destination "
                    "is outside this approved one-page fetch; review manually."
                ).format(response.status_code, location)
                return result, False

            if response.status_code != 200:
                result["error"] = "HTTP {} from approved URL.".format(
                    response.status_code
                )
                return result, response.status_code in STOP_ON_HTTP_STATUS

            content_type = response.headers.get("Content-Type", "")
            result["content_type"] = content_type or None
            normalized_content_type = content_type.lower().strip()
            if not normalized_content_type.startswith(
                ("text/html", "application/xhtml+xml")
            ):
                result["error"] = (
                    "Unexpected Content-Type {!r}; only HTML pages are saved. "
                    "PDFs and other file types are not downloaded.".format(
                        content_type or "missing"
                    )
                )
                return result, False

            declared_length = response.headers.get("Content-Length")
            if declared_length:
                try:
                    if int(declared_length) > max_bytes:
                        result["error"] = (
                            "Declared Content-Length {} exceeds the {} byte "
                            "limit; download refused.".format(
                                declared_length, max_bytes
                            )
                        )
                        return result, False
                except ValueError:
                    pass

            chunks = []
            total_bytes = 0
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    result["error"] = (
                        "Response exceeded the {} byte limit; download refused "
                        "and nothing was saved.".format(max_bytes)
                    )
                    return result, False
                chunks.append(chunk)

            body = b"".join(chunks)
            if not body:
                result["error"] = "The server returned an empty response body."
                return result, False

            output_path = output_dir / "{}.html".format(source["file_id"])
            atomic_write_bytes(output_path, body)

            result["status"] = "success"
            result["saved_filename"] = output_path.relative_to(
                PROJECT_ROOT
            ).as_posix()
            result["file_size_bytes"] = len(body)
            result["content_sha256"] = hashlib.sha256(body).hexdigest()
            result["error"] = None
            return result, False

    except requests.exceptions.Timeout:
        result["error"] = (
            "Request timed out after {} seconds. No file was saved.".format(
                timeout
            )
        )
        return result, False
    except requests.exceptions.SSLError as exc:
        result["error"] = "TLS/SSL error: {}. No file was saved.".format(exc)
        return result, False
    except requests.exceptions.ConnectionError as exc:
        result["error"] = (
            "Connection error: {}. No file was saved.".format(exc)
        )
        return result, False
    except requests.exceptions.RequestException as exc:
        result["error"] = (
            "Request failed: {}. No file was saved.".format(exc)
        )
        return result, False
    except OSError as exc:
        result["error"] = "Could not write the raw file: {}".format(exc)
        return result, False


def print_result(result: Dict[str, Any]) -> None:
    """Print one clear per-page line."""
    label = result["status"].upper()
    base = "[{}] {} {}".format(label, result["id"], result["scheme_name"])

    if result["status"] == "success":
        print(
            "{} -> {} ({:,} bytes, HTTP {})".format(
                base,
                result["saved_filename"],
                result["file_size_bytes"],
                result["http_status"],
            )
        )
    else:
        print(
            "{} — {} (HTTP {})".format(
                base,
                result["error"] or "Unknown error",
                result["http_status"] if result["http_status"] is not None else "n/a",
            )
        )


def main() -> int:
    """Run the complete Phase 2 scrape once."""
    print("HDFC Mutual Fund Facts Assistant — Phase 2 scraper")
    print("Config: {}".format(CONFIG_PATH.relative_to(PROJECT_ROOT).as_posix()))
    print("")

    try:
        sources, settings = load_config()
    except ConfigError as exc:
        print("CONFIG ERROR: {}".format(exc), file=sys.stderr)
        return 1

    print("Approved content sources: {}".format(len(sources)))
    print(
        "Polite delay: {:.1f}s | Timeout: {:.0f}s | Max page size: {:,} bytes".format(
            settings["delay_between_requests_seconds"],
            settings["request_timeout_seconds"],
            settings["max_response_bytes"],
        )
    )
    print("")

    session = build_session(settings["user_agent"])
    robots_info, robot_parser, robots_text = fetch_robots(session, settings)

    # Save the robots.txt snapshot for auditability only. It is never ingested.
    if robots_text is not None:
        try:
            atomic_write_bytes(
                settings["robots_snapshot_path"], robots_text.encode("utf-8")
            )
            robots_info["snapshot_filename"] = settings[
                "robots_snapshot_path"
            ].relative_to(PROJECT_ROOT).as_posix()
        except OSError as exc:
            robots_info["error"] = (
                "robots.txt was read but could not be snapshotted: {}".format(exc)
            )

    if robots_info["status"] == "loaded":
        print("robots.txt: loaded (HTTP 200) — access rules will be respected.")
    elif robots_info["status"] == "not_found_no_rules":
        print("robots.txt: HTTP 404 — no published rules; proceeding politely.")
    else:
        print(
            "robots.txt: ACCESS RULES NOT VERIFIED — no content will be "
            "requested."
        )
        if robots_info["error"]:
            print("  {}".format(robots_info["error"]))
    print("")

    results = []
    stop_remaining_reason = None

    for source in sources:
        if robot_parser is None:
            result = new_result(source)
            result["status"] = "skipped"
            result["error"] = (
                "robots.txt access rules could not be verified, so this page was "
                "not requested."
            )
            results.append(result)
            print_result(result)
            continue

        if stop_remaining_reason is not None:
            result = new_result(source)
            result["status"] = "skipped"
            result["error"] = stop_remaining_reason
            results.append(result)
            print_result(result)
            continue

        if not robots_allows(robot_parser, source["url"]):
            result = new_result(source)
            result["status"] = "skipped"
            result["error"] = (
                "Disallowed by robots.txt for the declared user agent "
                "'{}'.".format(ROBOTS_USER_AGENT_TOKEN)
            )
            results.append(result)
            print_result(result)
            continue

        # Wait between every content request. This is deliberately simple and
        # polite: five pages maximum, no crawling, no retries.
        time.sleep(settings["delay_between_requests_seconds"])

        result, should_stop = fetch_page(session, source, settings)
        results.append(result)
        print_result(result)

        if should_stop:
            stop_remaining_reason = (
                "Not requested because {} returned HTTP {}. Remaining requests "
                "were stopped to respect access limits.".format(
                    source["id"], result["http_status"]
                )
            )

    success_count = sum(1 for result in results if result["status"] == "success")
    failed_count = sum(1 for result in results if result["status"] == "failed")
    skipped_count = sum(1 for result in results if result["status"] == "skipped")

    manifest = {
        "manifest_version": 1,
        "scraper_version": SCRAPER_VERSION,
        "generated_at_utc": utc_now(),
        "config_file": "config.yaml",
        "approved_source_count": len(sources),
        "robots": robots_info,
        "summary": {
            "total": len(results),
            "succeeded": success_count,
            "failed": failed_count,
            "skipped": skipped_count,
        },
        "results": results,
    }

    try:
        atomic_write_json(settings["manifest_path"], manifest)
    except OSError as exc:
        print(
            "ERROR: Could not write manifest to {}: {}".format(
                settings["manifest_path"], exc
            ),
            file=sys.stderr,
        )
        return 1

    manifest_display = settings["manifest_path"].relative_to(
        PROJECT_ROOT
    ).as_posix()

    print("")
    print("Scrape summary")
    print("  Total configured: {}".format(len(results)))
    print("  Succeeded:        {}".format(success_count))
    print("  Failed:           {}".format(failed_count))
    print("  Skipped:          {}".format(skipped_count))
    print("  Manifest:         {}".format(manifest_display))

    if success_count == len(sources):
        print("")
        print("All five approved pages were saved. Phase 2 is complete.")
        print("Do not start Phase 3 until you inspect the manifest and HTML files.")
        return 0

    print("")
    print(
        "Not all five pages were saved. Do not run Phase 3. Review the failures "
        "and the manifest; never substitute dummy files.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
