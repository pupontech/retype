"""Tests for anonymous version update checking, daemon notifications, and CLI wiring."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from retype import __version__, cli
from retype.config import Config, UsageState
from retype.daemon import RetypeDaemon
from retype.update_check import (
    DEFAULT_DOWNLOAD_URL,
    UpdateCheckResult,
    fetch_latest_version,
    format_update_cli_hint,
    format_update_toast,
    is_newer_version,
    normalize_version,
    parse_version,
)


class _DummyLayoutMgr:
    def get_current_layout(self) -> str:
        return "us"

    def get_sources(self) -> list[str]:
        return ["us", "il"]

    def preferred_switch_method(self) -> str:
        return "dummy"


class _DummyMonitor:
    is_passthrough = True
    keyboards: list = []
    pointers: list = []
    permission_errors: list = []

    def close(self) -> None:
        pass


class _DummyVkbd:
    def close(self) -> None:
        pass


class _DummyDetector:
    min_word_length = 2
    model_info = "dummy"

    def reload_user_lists(self) -> None:
        pass


class TestUpdateVersionParsing(unittest.TestCase):
    def test_parse_and_compare_versions(self) -> None:
        self.assertEqual(parse_version("0.2.4"), (0, 2, 4))
        self.assertEqual(parse_version("v0.2.5"), (0, 2, 5))
        self.assertEqual(parse_version("1.2.3-beta1"), (1, 2, 3))
        self.assertIsNone(parse_version(""))
        self.assertIsNone(parse_version("not-a-version"))

        self.assertEqual(normalize_version("v0.2.5"), "0.2.5")
        self.assertTrue(is_newer_version("0.2.5", "0.2.4"))
        self.assertTrue(is_newer_version("v0.10.0", "0.9.9"))
        self.assertTrue(is_newer_version("1.0", "0.9.9"))
        self.assertFalse(is_newer_version("0.2.4", "0.2.4"))
        self.assertFalse(is_newer_version("0.2.3", "0.2.4"))
        self.assertFalse(is_newer_version("bad", "0.2.4"))

    def test_site_version_manifest_matches_package_version(self) -> None:
        manifest = Path(__file__).resolve().parent.parent / "site" / "version.json"
        self.assertTrue(manifest.is_file(), "site/version.json should exist")
        data = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertEqual(normalize_version(data["version"]), normalize_version(__version__))
        self.assertTrue(str(data["url"]).startswith("https://"))


class TestFetchLatestVersion(unittest.TestCase):
    def test_fetch_latest_version_is_anonymous_and_parses_manifest(self) -> None:
        captured: dict = {}

        class _FakeResp:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self, _limit: int = -1) -> bytes:
                return self._payload

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *_args) -> None:
                return None

        def _fake_urlopen(req, timeout=5.0):
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            captured["headers"] = {k.lower(): v for k, v in req.header_items()}
            body = json.dumps(
                {
                    "version": "9.9.9",
                    "url": "https://github.com/uriva/retype/releases/tag/v9.9.9",
                    "notes": "Bug fixes",
                }
            ).encode("utf-8")
            return _FakeResp(body)

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            res = fetch_latest_version(
                "https://retype.uriv.me/version.json",
                current_version="0.2.4",
            )

        self.assertTrue(res.ok)
        self.assertTrue(res.update_available)
        self.assertEqual(res.latest_version, "9.9.9")
        self.assertEqual(res.download_url, "https://github.com/uriva/retype/releases/tag/v9.9.9")
        self.assertEqual(captured["method"], "GET")
        self.assertEqual(captured["headers"].get("user-agent"), "retype")
        self.assertNotIn("0.2.4", captured["url"])
        self.assertNotIn("0.2.4", json.dumps(captured["headers"]))

    def test_fetch_rejects_non_https_remote_url(self) -> None:
        res = fetch_latest_version("http://example.com/version.json", current_version="0.2.4")
        self.assertFalse(res.ok)
        self.assertFalse(res.update_available)

    def test_fetch_handles_network_error_cleanly(self) -> None:
        with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
            res = fetch_latest_version("https://retype.uriv.me/version.json", current_version="0.2.4")
        self.assertFalse(res.ok)
        self.assertFalse(res.update_available)
        self.assertIn("offline", res.error)

    def test_format_helpers_for_packaged_and_source(self) -> None:
        pkg_msg = format_update_toast("0.3.0", current_version="0.2.4", frozen=True)
        self.assertIn("v0.3.0", pkg_msg)
        self.assertIn("tray icon", pkg_msg)

        src_msg = format_update_toast("0.3.0", current_version="0.2.4", frozen=False, platform_str="linux")
        self.assertIn("retype update", src_msg)

        win_hint = format_update_cli_hint("0.3.0", current_version="0.2.4", frozen=False, platform_str="win32")
        self.assertIn("python -m retype update", win_hint)


class TestUsageStateAndDaemonUpdateNotifications(unittest.TestCase):
    def test_usage_state_roundtrip_and_legacy_compat(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "state.json"
            p.write_text('{"correction_count": 12, "report_hint_shown": true}\n', encoding="utf-8")
            st = UsageState.load(p)
            self.assertEqual(st.correction_count, 12)
            self.assertTrue(st.report_hint_shown)
            self.assertEqual(st.last_update_check_ts, 0.0)
            self.assertEqual(st.latest_known_version, "")

            st.last_update_check_ts = 12345.0
            st.latest_known_version = "0.2.5"
            st.latest_download_url = "https://github.com/uriva/retype/releases/tag/v0.2.5"
            st.last_notified_version = "0.2.5"
            st.save(p)

            reloaded = UsageState.load(p)
            self.assertEqual(reloaded.last_update_check_ts, 12345.0)
            self.assertEqual(reloaded.latest_known_version, "0.2.5")
            self.assertEqual(reloaded.last_notified_version, "0.2.5")

    def test_daemon_notifies_once_per_new_version_and_reports_in_ipc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            state_path = Path(td) / "state.json"
            results = [
                UpdateCheckResult(
                    ok=True,
                    current_version=__version__,
                    latest_version="9.9.9",
                    download_url=DEFAULT_DOWNLOAD_URL,
                    update_available=True,
                ),
                UpdateCheckResult(
                    ok=True,
                    current_version=__version__,
                    latest_version="9.9.9",
                    download_url=DEFAULT_DOWNLOAD_URL,
                    update_available=True,
                ),
                UpdateCheckResult(
                    ok=True,
                    current_version=__version__,
                    latest_version="9.9.10",
                    download_url=DEFAULT_DOWNLOAD_URL,
                    update_available=True,
                ),
            ]
            idx = {"i": 0}

            def _fake_checker() -> UpdateCheckResult:
                r = results[idx["i"]]
                idx["i"] += 1
                return r

            daemon = RetypeDaemon(
                Config(),
                layout_mgr=_DummyLayoutMgr(),
                detector=_DummyDetector(),
                monitor=_DummyMonitor(),
                vkbd=_DummyVkbd(),
                usage_state_path=state_path,
                update_checker=_fake_checker,
            )
            toasts: list[str] = []
            daemon._notify = lambda msg, **_kw: toasts.append(msg)  # type: ignore[method-assign]

            # First background check -> notifies once
            daemon._run_update_check_sync(manual=False)
            self.assertEqual(len(toasts), 1)
            self.assertIn("v9.9.9", toasts[0])

            # Second background check for same version -> does NOT nag again
            daemon._run_update_check_sync(manual=False)
            self.assertEqual(len(toasts), 1)

            # IPC status reflects the available update
            status = daemon._dispatch_ipc("status")
            self.assertTrue(status["update_available"])
            self.assertEqual(status["latest_version"], "9.9.9")

            # Newer version 9.9.10 -> notifies once for the new version
            daemon._run_update_check_sync(manual=False)
            self.assertEqual(len(toasts), 2)
            self.assertIn("v9.9.10", toasts[1])

            # Persisted across restarts
            persisted = UsageState.load(state_path)
            self.assertEqual(persisted.last_notified_version, "9.9.10")


class TestCliUpdatesAndStatus(unittest.TestCase):
    def _invoke(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_status_prints_update_available_line(self) -> None:
        fake_resp = {
            "version": "0.2.4",
            "enabled": True,
            "pid": 1234,
            "uptime_s": 42,
            "current_layout": "us",
            "gnome_sources": ["us", "il"],
            "switch_method": "ibus",
            "toggle_hotkey": "double_rshift",
            "report_hotkey": "double_rctrl",
            "reporting_enabled": True,
            "check_updates": True,
            "update_available": True,
            "latest_version": "0.3.0",
            "latest_download_url": DEFAULT_DOWNLOAD_URL,
            "minor_typo_correction": True,
            "model": "dummy",
            "keyboards": ["kb"],
            "switch_count": 0,
            "recent_switches": [],
        }
        with mock.patch.object(cli, "_send_ipc", return_value=fake_resp), mock.patch.object(
            cli, "load_reports", return_value=[]
        ):
            rc, out, _ = self._invoke(["status"])
        self.assertEqual(rc, 0)
        self.assertIn("Update check: ON", out)
        self.assertIn("Update:       AVAILABLE", out)
        self.assertIn("v0.3.0", out)

    def test_cli_updates_toggle_persists_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": td}, clear=False), mock.patch.object(
                cli, "_send_ipc", return_value=None
            ):
                rc, out, _ = self._invoke(["updates", "off"])
                self.assertEqual(rc, 0)
                self.assertIn("OFF", out)
                self.assertFalse(Config.load().check_updates)

                rc, out, _ = self._invoke(["updates", "on"])
                self.assertEqual(rc, 0)
                self.assertIn("ON", out)
                self.assertTrue(Config.load().check_updates)


if __name__ == "__main__":
    unittest.main()
