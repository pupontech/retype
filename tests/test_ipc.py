"""Tests for the Windows named-pipe control channel."""

from __future__ import annotations

import secrets
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from retype import ipc


class TestIpcHelpers(unittest.TestCase):
    def test_split_command(self) -> None:
        self.assertEqual(ipc.split_command("typos  on \n"), ("typos", "on"))
        self.assertEqual(ipc.split_command(""), ("status", ""))
        self.assertEqual(ipc.split_command("report a b c"), ("report", "a b c"))

    def test_pipe_address_is_a_local_named_pipe(self) -> None:
        self.assertTrue(ipc.pipe_address().startswith("\\\\.\\pipe\\retype-"))

    def test_failed_start_does_not_clobber_existing_key(self) -> None:
        existing_key = b"existing-live-key-0123456789abcd"
        with tempfile.TemporaryDirectory() as tmp:
            key_path = Path(tmp) / "ipc.key"
            key_path.write_bytes(existing_key)
            with (
                mock.patch.object(ipc, "pipe_key_path", return_value=key_path),
                mock.patch("multiprocessing.connection.Listener", side_effect=OSError("pipe busy")),
            ):
                server = ipc.PipeIpcServer(lambda cmd, arg: {"ok": True})
                self.assertFalse(server.start())
                server.close()
            self.assertTrue(key_path.exists())
            self.assertEqual(key_path.read_bytes(), existing_key)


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
