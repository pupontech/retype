"""Configuration, persistent ignore/extra word lists, and runtime paths."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Set


def config_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    p = Path(base) / "retype"
    p.mkdir(parents=True, exist_ok=True)
    return p


def runtime_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
        p = Path(base) / "retype" / "run"
    else:
        uid = os.getuid() if hasattr(os, "getuid") else 0
        base = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/retype-{uid}"
        p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


def control_socket_path() -> Path:
    return runtime_dir() / "retype.sock"


def reports_path() -> Path:
    return config_dir() / "reports.jsonl"


def usage_state_path() -> Path:
    return config_dir() / "state.json"


REPORT_HINT_CORRECTION_THRESHOLD = 50


@dataclass
class UsageState:
    """Minimal local-only usage state (counts & update cache; never stores typed text)."""

    correction_count: int = 0
    report_hint_shown: bool = False
    last_update_check_ts: float = 0.0
    latest_known_version: str = ""
    latest_download_url: str = ""
    last_notified_version: str = ""

    @classmethod
    def load(cls, path: Path | None = None) -> "UsageState":
        target = usage_state_path() if path is None else path
        if not target.is_file():
            return cls()
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            return cls()
        if not isinstance(data, dict):
            return cls()
        try:
            count = max(0, int(data.get("correction_count", 0)))
        except (TypeError, ValueError):
            count = 0
        shown = bool(data.get("report_hint_shown", False))
        try:
            last_check = max(0.0, float(data.get("last_update_check_ts", 0.0)))
        except (TypeError, ValueError):
            last_check = 0.0
        latest_ver = str(data.get("latest_known_version") or "").strip()
        latest_url = str(data.get("latest_download_url") or "").strip()
        notified_ver = str(data.get("last_notified_version") or "").strip()
        return cls(
            correction_count=count,
            report_hint_shown=shown,
            last_update_check_ts=last_check,
            latest_known_version=latest_ver,
            latest_download_url=latest_url,
            last_notified_version=notified_ver,
        )

    def save(self, path: Path | None = None) -> None:
        target = usage_state_path() if path is None else path
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        payload = {
            "correction_count": int(self.correction_count),
            "report_hint_shown": bool(self.report_hint_shown),
            "last_update_check_ts": float(self.last_update_check_ts),
            "latest_known_version": str(self.latest_known_version or "").strip(),
            "latest_download_url": str(self.latest_download_url or "").strip(),
            "last_notified_version": str(self.last_notified_version or "").strip(),
        }
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, target)


# Keyboard-only toggle hotkeys (shown in taskbar/tray menu and selectable via config/CLI)
TOGGLE_HOTKEY_OPTIONS: list[tuple[str, str]] = [
    ("double_rshift", "Double-tap Right Shift"),
    ("double_lshift", "Double-tap Left Shift"),
    ("double_rctrl", "Double-tap Right Ctrl"),
    ("double_lctrl", "Double-tap Left Ctrl"),
    ("double_ralt", "Double-tap Right Alt"),
    ("scrolllock", "Scroll Lock"),
    ("pause", "Pause / Break"),
    ("none", "Disabled (Tray only)"),
]
VALID_TOGGLE_HOTKEYS = {k for k, _ in TOGGLE_HOTKEY_OPTIONS}


def toggle_hotkey_label(hotkey_id: str) -> str:
    for k, label in TOGGLE_HOTKEY_OPTIONS:
        if k == hotkey_id:
            return label
    return hotkey_id


@dataclass
class Config:
    enabled: bool = True
    # Layouts to auto-switch between (matched against OS layout codes)
    layouts: list[str] = field(default_factory=lambda: ["us", "il"])
    # Minimum word length to auto-switch (2 is smart-gated; set to 3 to be even more conservative)
    min_word_length: int = 2
    # Live mid-word auto-switching in pass-through mode (switches as soon as prefix is unambiguous)
    mid_word_switch: bool = True
    # Brief idle-pause live correction in pass-through mode (ms; 0 to disable)
    idle_correction_ms: int = 350
    # Automatically switch to Latin ('us') before forwarding Ctrl/Alt letter shortcuts when in Hebrew
    switch_on_shortcut: bool = True
    # Opt-out: minimal single-char typo correction (repetition, adjacent swap, or omission)
    minor_typo_correction: bool = True
    # Customizable keyboard-only toggle hotkey (see TOGGLE_HOTKEY_OPTIONS)
    toggle_hotkey: str = "double_rshift"
    # Customizable keyboard-only issue-capture hotkey (saves rolling flight-recorder snapshot locally)
    report_hotkey: str = "double_rctrl"
    # Opt-in: automatically capture a report when arrow keys + Backspace/Delete are used to fix typed text
    auto_report_on_edit: bool = False
    # Show a desktop toast notification when a manual report hotkey saves a report
    report_toast: bool = True
    # Show a desktop toast notification when an automatic arrow-key edit saves a report
    auto_report_toast: bool = True
    # Upload sanitized, PII-verified sentence snippet ONLY when the user explicitly hits the report hotkey
    reporting_enabled: bool = True
    # Optional custom report submission endpoint (empty = RETYPE_REPORT_URL env var or default endpoint)
    report_endpoint: str = ""
    # Opt-out: anonymous once-per-24h read-only check for newer Retype releases
    check_updates: bool = True
    # Legacy flag kept for backwards compatibility with older config.json files
    manual_hotkey_enabled: bool = True
    manual_hotkey_window_ms: int = 380
    # Show taskbar / menu bar icon (Linux SNI, macOS NSStatusBar, Windows tray)
    tray_enabled: bool = True
    # Timing tuning (ms) for virtual keystroke injection
    key_delay_ms: float = 3.5
    pre_delete_settle_ms: float = 12.0
    switch_settle_ms: float = 25.0
    switch_timeout_ms: float = 300.0
    # Beep/log verbosity
    verbose: bool = False

    @classmethod
    def load(cls) -> "Config":
        path = config_dir() / "config.json"
        if not path.is_file():
            cfg = cls()
            cfg.save()
            return cfg
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return cls()
        cfg = cls()
        for k, v in data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        if cfg.toggle_hotkey not in VALID_TOGGLE_HOTKEYS:
            cfg.toggle_hotkey = "double_rshift"
        if cfg.report_hotkey not in VALID_TOGGLE_HOTKEYS:
            cfg.report_hotkey = "double_rctrl"
        cfg.auto_report_on_edit = bool(cfg.auto_report_on_edit)
        cfg.report_toast = bool(cfg.report_toast)
        cfg.auto_report_toast = bool(cfg.auto_report_toast)
        cfg.reporting_enabled = bool(cfg.reporting_enabled)
        cfg.report_endpoint = str(cfg.report_endpoint or "").strip()
        cfg.check_updates = bool(cfg.check_updates)
        if not cfg.manual_hotkey_enabled and "toggle_hotkey" not in data:
            cfg.toggle_hotkey = "none"
        return cfg

    def save(self) -> None:
        path = config_dir() / "config.json"
        data = {
            "enabled": self.enabled,
            "layouts": self.layouts,
            "min_word_length": self.min_word_length,
            "mid_word_switch": self.mid_word_switch,
            "idle_correction_ms": self.idle_correction_ms,
            "switch_on_shortcut": self.switch_on_shortcut,
            "minor_typo_correction": self.minor_typo_correction,
            "toggle_hotkey": self.toggle_hotkey,
            "report_hotkey": self.report_hotkey,
            "auto_report_on_edit": bool(self.auto_report_on_edit),
            "report_toast": bool(self.report_toast),
            "auto_report_toast": bool(self.auto_report_toast),
            "reporting_enabled": bool(self.reporting_enabled),
            "report_endpoint": str(self.report_endpoint or "").strip(),
            "check_updates": bool(self.check_updates),
            "manual_hotkey_enabled": self.toggle_hotkey != "none",
            "manual_hotkey_window_ms": self.manual_hotkey_window_ms,
            "tray_enabled": self.tray_enabled,
            "key_delay_ms": self.key_delay_ms,
            "pre_delete_settle_ms": self.pre_delete_settle_ms,
            "switch_settle_ms": self.switch_settle_ms,
            "switch_timeout_ms": self.switch_timeout_ms,
            "verbose": self.verbose,
        }
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _load_wordlist(filename: str) -> Set[str]:
    path = config_dir() / filename
    if not path.is_file():
        return set()
    words: Set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        w = line.strip()
        if w and not w.startswith("#"):
            words.add(w.lower())
    return words


def load_ignore_words() -> Set[str]:
    return _load_wordlist("ignore.txt")


def add_ignore_word(word: str) -> None:
    word = word.strip().lower()
    if not word:
        return
    existing = load_ignore_words()
    if word in existing:
        return
    path = config_dir() / "ignore.txt"
    with path.open("a", encoding="utf-8") as f:
        f.write(word + "\n")


def load_extra_words(layout: str) -> Set[str]:
    return _load_wordlist(f"{layout}_extra.txt")
