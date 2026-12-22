"""Anonymous, read-only version update checker (zero external dependencies).

Fetches a small static JSON manifest (``https://retype.uriv.me/version.json``)
and compares the advertised version locally against ``retype.__version__``.
No current version, OS, machine ID, or user data is sent in the request.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import urllib.error
import urllib.request
import webbrowser
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit

from . import __version__
from .paths import is_frozen

log = logging.getLogger("retype.update_check")

DEFAULT_VERSION_URL = "https://retype.uriv.me/version.json"
DEFAULT_DOWNLOAD_URL = "https://github.com/uriva/retype/releases/latest"
VERSION_URL_ENV_VAR = "RETYPE_VERSION_URL"
NO_UPDATE_CHECK_ENV_VAR = "RETYPE_NO_UPDATE_CHECK"

UPDATE_CHECK_INTERVAL_S = 24 * 60 * 60
UPDATE_CHECK_STARTUP_DELAY_S = 30.0
UPDATE_CHECK_TIMEOUT_S = 5.0
MAX_MANIFEST_BYTES = 16_384

_VERSION_RE = re.compile(r"^\s*v?(\d+(?:\.\d+){1,3})(?:[-+].*)?\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class UpdateCheckResult:
    ok: bool
    current_version: str
    latest_version: str = ""
    download_url: str = DEFAULT_DOWNLOAD_URL
    notes: str = ""
    update_available: bool = False
    error: str = ""


def parse_version(version_str: str) -> Optional[tuple[int, ...]]:
    """Parse a semantic version string (e.g. '0.2.5' or 'v0.2.5') into a comparable int tuple."""
    if not isinstance(version_str, str):
        return None
    m = _VERSION_RE.match(version_str)
    if not m:
        return None
    parts = tuple(int(p) for p in m.group(1).split("."))
    return parts


def normalize_version(version_str: str) -> str:
    """Return a clean numeric version string without a leading 'v', or '' if invalid."""
    parsed = parse_version(version_str)
    if parsed is None:
        return ""
    return ".".join(str(p) for p in parsed)


def is_newer_version(latest: str, current: Optional[str] = None) -> bool:
    """Return True iff *latest* is strictly newer than *current* (defaults to __version__)."""
    cur_t = parse_version(__version__ if current is None else current)
    lat_t = parse_version(latest)
    if cur_t is None or lat_t is None:
        return False
    max_len = max(len(cur_t), len(lat_t))
    cur_pad = cur_t + (0,) * (max_len - len(cur_t))
    lat_pad = lat_t + (0,) * (max_len - len(lat_t))
    return lat_pad > cur_pad


def is_update_check_disabled_by_env() -> bool:
    raw = os.environ.get(NO_UPDATE_CHECK_ENV_VAR, "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _is_allowed_url(url: str, *, allow_localhost_http: bool = False) -> bool:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme == "https" and bool(parsed.netloc):
        return True
    if (
        allow_localhost_http
        and parsed.scheme == "http"
        and (parsed.hostname or "").lower() in ("localhost", "127.0.0.1", "::1")
    ):
        return True
    return False


def resolve_version_url(url: Optional[str] = None) -> str:
    candidate = (url or os.environ.get(VERSION_URL_ENV_VAR) or DEFAULT_VERSION_URL).strip()
    return candidate or DEFAULT_VERSION_URL


def fetch_latest_version(
    url: Optional[str] = None,
    *,
    timeout_s: float = UPDATE_CHECK_TIMEOUT_S,
    current_version: Optional[str] = None,
) -> UpdateCheckResult:
    """Fetch the static version manifest anonymously and compare locally."""
    cur = normalize_version(__version__ if current_version is None else current_version) or __version__
    target = resolve_version_url(url)
    if not _is_allowed_url(target, allow_localhost_http=True):
        return UpdateCheckResult(
            ok=False,
            current_version=cur,
            error="Invalid update manifest URL",
        )

    req = urllib.request.Request(
        target,
        method="GET",
        headers={
            "Accept": "application/json",
            # Deliberately generic — never send current version, OS, or user identifiers.
            "User-Agent": "retype",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read(MAX_MANIFEST_BYTES)
    except urllib.error.HTTPError as exc:
        return UpdateCheckResult(
            ok=False,
            current_version=cur,
            error=f"HTTP {exc.code}",
        )
    except Exception as exc:
        return UpdateCheckResult(
            ok=False,
            current_version=cur,
            error=str(exc) or exc.__class__.__name__,
        )

    try:
        data = json.loads(raw.decode("utf-8", errors="replace"))
    except (ValueError, TypeError):
        return UpdateCheckResult(
            ok=False,
            current_version=cur,
            error="Invalid JSON in update manifest",
        )

    if not isinstance(data, dict):
        return UpdateCheckResult(
            ok=False,
            current_version=cur,
            error="Malformed update manifest",
        )

    latest = normalize_version(str(data.get("version") or ""))
    if not latest:
        return UpdateCheckResult(
            ok=False,
            current_version=cur,
            error="Missing or invalid version in manifest",
        )

    raw_url = str(data.get("url") or "").strip()
    download_url = raw_url if _is_allowed_url(raw_url) else DEFAULT_DOWNLOAD_URL
    notes = str(data.get("notes") or "").strip()
    return UpdateCheckResult(
        ok=True,
        current_version=cur,
        latest_version=latest,
        download_url=download_url,
        notes=notes,
        update_available=is_newer_version(latest, cur),
    )


def format_update_toast(
    latest_version: str,
    *,
    current_version: Optional[str] = None,
    frozen: Optional[bool] = None,
    platform_str: Optional[str] = None,
) -> str:
    """Build a concise desktop notification message for an available update."""
    latest = normalize_version(latest_version) or latest_version.strip()
    cur = normalize_version(__version__ if current_version is None else current_version) or __version__
    is_pkg = is_frozen() if frozen is None else bool(frozen)
    plat = sys.platform if platform_str is None else platform_str
    if is_pkg:
        return f"Retype v{latest} is available (you have v{cur}). Click the tray icon to download."
    cmd = "python -m retype update" if plat == "win32" else "retype update"
    return f"Retype v{latest} is available (you have v{cur}). Run '{cmd}' to upgrade."


def format_update_cli_hint(
    latest_version: str,
    *,
    current_version: Optional[str] = None,
    frozen: Optional[bool] = None,
    platform_str: Optional[str] = None,
    download_url: str = DEFAULT_DOWNLOAD_URL,
) -> str:
    """Build a single-line CLI update hint for ``retype status``."""
    latest = normalize_version(latest_version) or latest_version.strip()
    cur = normalize_version(__version__ if current_version is None else current_version) or __version__
    is_pkg = is_frozen() if frozen is None else bool(frozen)
    plat = sys.platform if platform_str is None else platform_str
    if is_pkg:
        return f"v{cur} -> v{latest} (download: {download_url})"
    cmd = "python -m retype update" if plat == "win32" else "retype update"
    return f"v{cur} -> v{latest} (run '{cmd}')"


def open_download_url(url: Optional[str] = None) -> bool:
    """Open the validated HTTPS release/download URL in the user's default browser."""
    target = (url or "").strip()
    if not _is_allowed_url(target):
        target = DEFAULT_DOWNLOAD_URL
    try:
        return bool(webbrowser.open(target))
    except Exception as exc:
        log.debug("Could not open update URL %s: %s", target, exc)
        return False
