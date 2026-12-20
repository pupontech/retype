"""Tests for the Windows control pipe and the Tkinter dashboard helpers."""

from __future__ import annotations

import re
import secrets
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from retype import ipc, ui_tk
from retype.ui_theme import DARK_PALETTE, LIGHT_PALETTE

HEX = re.compile(r"#[0-9a-fA-F]{6}")


class TestTkThemeHelpers(unittest.TestCase):
    def test_blend_flattens_rgba_and_passes_hex_through(self) -> None:
        self.assertEqual(ui_tk.blend("rgba(0, 0, 0, 0.5)", "#ffffff"), "#808080")
        self.assertEqual(ui_tk.blend("rgba(255,255,255,1)", "#000000"), "#ffffff")
        self.assertEqual(ui_tk.blend("rgba(255,0,0,0)", "#123456"), "#123456")
        self.assertEqual(ui_tk.blend("#DD6528", "#000000"), "#DD6528")

    def test_tk_palette_is_all_plain_hex(self) -> None:
        for dark in (True, False):
            p = ui_tk.tk_palette(dark)
            self.assertEqual(set(p), set(DARK_PALETTE if dark else LIGHT_PALETTE))
            for key, value in p.items():
                self.assertRegex(value, HEX, f"{key}={value!r} is not a Tk color")

    def test_kind_colors_cover_every_kind_with_a_fallback(self) -> None:
        p = ui_tk.tk_palette(True)
        self.assertEqual(ui_tk.kind_colors("layout", p), (p["accent_tint"], p["accent"]))
        self.assertEqual(ui_tk.kind_colors("spacing", p), (p["blue_tint"], p["blue"]))
        self.assertEqual(ui_tk.kind_colors("something-new", p), (p["green_tint"], p["green"]))

    def test_clip(self) -> None:
        self.assertEqual(ui_tk.clip("short"), "short")
        self.assertEqual(ui_tk.clip(None), "")
        clipped = ui_tk.clip("x" * 50, 10)
        self.assertEqual(len(clipped), 10)
        self.assertTrue(clipped.endswith("\u2026"))

    def test_theme_override_env(self) -> None:
        with mock.patch.dict("os.environ", {"RETYPE_UI_THEME": "light"}):
            self.assertFalse(ui_tk.detect_dark())
        with mock.patch.dict("os.environ", {"RETYPE_UI_THEME": "dark"}):
            self.assertTrue(ui_tk.detect_dark())

    def test_logo_path_finds_bundled_pngs(self) -> None:
        self.assertTrue(ui_tk.logo_path(30).endswith("retype-30.png"))
        self.assertTrue(ui_tk.logo_path(45).endswith("retype-52.png"))
        self.assertTrue(ui_tk.logo_path(999).endswith("retype-256.png"))


class TestStatusTracker(unittest.TestCase):
    @staticmethod
    def _status(pid: int, *seqs: int) -> dict:
        return {"pid": pid, "recent_switches": [{"seq": s, "to_text": f"w{s}"} for s in reversed(seqs)]}

    def test_first_poll_and_daemon_restart_report_nothing(self) -> None:
        t = ui_tk.StatusTracker()
        self.assertEqual(t.new_events(self._status(1, 1, 2, 3)), [])
        self.assertEqual(t.new_events(self._status(2, 1)), [])  # new pid: old list is not "new"

    def test_reports_only_new_corrections_in_order(self) -> None:
        t = ui_tk.StatusTracker()
        t.new_events(self._status(1, 1, 2))
        fresh = t.new_events(self._status(1, 1, 2, 3, 4))
        self.assertEqual([e["seq"] for e in fresh], [3, 4])
        self.assertEqual(t.new_events(self._status(1, 1, 2, 3, 4)), [])

    def test_ignores_junk_entries(self) -> None:
        t = ui_tk.StatusTracker()
        t.new_events({"pid": 1, "recent_switches": []})
        fresh = t.new_events({"pid": 1, "recent_switches": ["bad", None, {"seq": 1}]})
        self.assertEqual(fresh, [{"seq": 1}])


class TestIpcHelpers(unittest.TestCase):
    def test_split_command(self) -> None:
        self.assertEqual(ipc.split_command("typos  on \n"), ("typos", "on"))
        self.assertEqual(ipc.split_command(""), ("status", ""))
        self.assertEqual(ipc.split_command("report a b c"), ("report", "a b c"))

    def test_pipe_address_is_a_local_named_pipe(self) -> None:
        self.assertTrue(ipc.pipe_address().startswith("\\\\.\\pipe\\retype-"))


@unittest.skipUnless(sys.platform == "win32", "named pipes are Windows-only")
class TestNamedPipeRoundTrip(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        key_path = Path(self._tmp.name) / "ipc.key"
        address = rf"\\.\pipe\retype-test-{secrets.token_hex(6)}"
        for target, value in (("pipe_key_path", key_path), ("pipe_address", address)):
            patcher = mock.patch.object(ipc, target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.key_path = key_path

    def test_commands_reach_the_handler_and_return_json(self) -> None:
        calls = []

        def handler(cmd: str, arg: str) -> dict:
            calls.append((cmd, arg))
            return {"running": True, "cmd": cmd, "arg": arg}

        server = ipc.PipeIpcServer(handler)
        self.assertTrue(server.start())
        try:
            self.assertTrue(self.key_path.is_file())
            self.assertEqual(ipc.send_ipc("status", timeout=2.0), {"running": True, "cmd": "status", "arg": ""})
            self.assertEqual(ipc.send_ipc("typos off", timeout=2.0)["arg"], "off")
            self.assertEqual(calls, [("status", ""), ("typos", "off")])
        finally:
            server.close()
        self.assertFalse(self.key_path.exists(), "the key is removed when the daemon stops")
        self.assertIsNone(ipc.send_ipc("status", timeout=0.5))

    def test_wrong_key_is_rejected(self) -> None:
        server = ipc.PipeIpcServer(lambda cmd, arg: {"ok": True})
        self.assertTrue(server.start())
        try:
            self.key_path.write_bytes(b"0" * 32)  # a client holding a different key
            self.assertIsNone(ipc.send_ipc("status", timeout=1.0))
        finally:
            server.close()

    def test_close_returns_when_the_server_thread_already_stopped(self) -> None:
        """Regression: close() used an authenticated wake-up Client, which waited forever
        for a challenge when the accept thread had already exited (hung CI for 20 min)."""
        import threading
        import time

        server = ipc.PipeIpcServer(lambda cmd, arg: {"ok": True})
        self.assertTrue(server.start())
        server._stop.set()
        with open(ipc.pipe_address(), "r+b", buffering=0):
            pass  # let the accept loop see _stop and exit first
        server._thread.join(timeout=2.0)
        done = threading.Event()
        t = threading.Thread(target=lambda: (server.close(), done.set()), daemon=True)
        started = time.monotonic()
        t.start()
        self.assertTrue(done.wait(5.0), "close() hung")
        self.assertLess(time.monotonic() - started, 3.0)

    def test_no_daemon_means_none(self) -> None:
        self.assertIsNone(ipc.send_ipc("status", timeout=0.3))


if __name__ == "__main__":
    unittest.main()
