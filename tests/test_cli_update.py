"""Tests for the cross-platform `retype update` CLI command."""

from __future__ import annotations

import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from retype import cli


def _run_git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def _make_local_and_remote_repo(tmp: Path) -> tuple[Path, Path]:
    """Create a bare origin repo and a local clone tracking origin/main."""
    remote = tmp / "origin.git"
    work = tmp / "work"
    clone = tmp / "clone"

    _run_git(tmp, "init", "--bare", str(remote))
    _run_git(tmp, "init", str(work))
    _run_git(work, "config", "user.email", "test@example.com")
    _run_git(work, "config", "user.name", "Test User")
    (work / "pyproject.toml").write_text(
        '[project]\nname = "retype"\ndependencies = ["numpy>=1.24", "wordfreq>=3.0"]\n',
        encoding="utf-8",
    )
    (work / "hello.txt").write_text("v1\n", encoding="utf-8")
    _run_git(work, "add", ".")
    _run_git(work, "commit", "-m", "Initial commit")
    branch = _run_git(work, "rev-parse", "--abbrev-ref", "HEAD")
    _run_git(work, "remote", "add", "origin", str(remote))
    _run_git(work, "push", "-u", "origin", branch)

    _run_git(tmp, "clone", str(remote), str(clone))
    _run_git(clone, "config", "user.email", "test@example.com")
    _run_git(clone, "config", "user.name", "Test User")
    return work, clone


def _push_commit(work: Path, filename: str, content: str, message: str) -> None:
    (work / filename).write_text(content, encoding="utf-8")
    _run_git(work, "add", filename)
    _run_git(work, "commit", "-m", message)
    _run_git(work, "push")


class TestCliUpdate(unittest.TestCase):
    def _invoke(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_update_check_and_already_up_to_date(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work, clone = _make_local_and_remote_repo(Path(td))
            with mock.patch.object(cli, "_find_repo_dir", return_value=clone):
                rc, out, err = self._invoke(["update", "--check"])
                self.assertEqual(rc, 0, err)
                self.assertIn("up to date", out)

                _push_commit(work, "hello.txt", "v2\n", "Add v2")
                rc, out, err = self._invoke(["update", "--check"])
                self.assertEqual(rc, 0, err)
                self.assertIn("Update available (1 new commit(s)", out)
                self.assertIn("Add v2", out)
                # --check must not modify the working tree
                self.assertEqual((clone / "hello.txt").read_text(encoding="utf-8"), "v1\n")

    def test_update_refuses_dirty_tracked_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, clone = _make_local_and_remote_repo(Path(td))
            (clone / "hello.txt").write_text("dirty\n", encoding="utf-8")
            with mock.patch.object(cli, "_find_repo_dir", return_value=clone):
                rc, _, err = self._invoke(["update"])
                self.assertEqual(rc, 1)
                self.assertIn("uncommitted changes", err)

    def test_update_linux_restarts_service_and_syncs_deps_on_pyproject_change(self) -> None:
        real_git = cli.shutil.which("git")
        self.assertIsNotNone(real_git)
        with tempfile.TemporaryDirectory() as td:
            work, clone = _make_local_and_remote_repo(Path(td))
            _push_commit(
                work,
                "pyproject.toml",
                '[project]\nname = "retype"\ndependencies = ["numpy>=1.24", "wordfreq>=3.0"]\n# bump\n',
                "Update pyproject",
            )
            real_run = subprocess.run
            systemctl_calls: list[list[str]] = []

            def fake_run(cmd, *args, **kwargs):
                if isinstance(cmd, list) and cmd and cmd[0] == "systemctl":
                    systemctl_calls.append(cmd)
                    return subprocess.CompletedProcess(cmd, 0)
                return real_run(cmd, *args, **kwargs)

            def fake_call(cmd, *args, **kwargs):
                systemctl_calls.append(list(cmd))
                return 0

            def fake_which(name: str):
                if name == "git":
                    return real_git
                if name == "systemctl":
                    return "/usr/bin/systemctl"
                return None

            with (
                mock.patch.object(cli, "_find_repo_dir", return_value=clone),
                mock.patch.object(cli.sys, "platform", "linux"),
                mock.patch.object(cli, "_sync_dependencies", return_value=True) as m_sync,
                mock.patch.object(cli.shutil, "which", side_effect=fake_which),
                mock.patch.object(cli.subprocess, "run", side_effect=fake_run),
                mock.patch.object(cli.subprocess, "call", side_effect=fake_call),
            ):
                rc, out, err = self._invoke(["update"])
                self.assertEqual(rc, 0, err)
                self.assertIn("Updated retype:", out)
                self.assertIn("Restarted retype.service.", out)
                m_sync.assert_called_once_with(clone)
                self.assertIn(["systemctl", "--user", "restart", "retype.service"], systemctl_calls)

                # Second run is already up to date and should not restart again
                systemctl_calls.clear()
                rc2, out2, _ = self._invoke(["update"])
                self.assertEqual(rc2, 0)
                self.assertIn("already up to date", out2)
                self.assertEqual(systemctl_calls, [])

    def test_update_macos_and_windows_guidance_no_systemctl(self) -> None:
        real_git = cli.shutil.which("git")
        self.assertIsNotNone(real_git)
        for plat, expected_hint in [
            ("darwin", "retype run"),
            ("win32", "python -m retype run"),
        ]:
            with tempfile.TemporaryDirectory() as td:
                work, clone = _make_local_and_remote_repo(Path(td))
                _push_commit(work, "hello.txt", "v2\n", f"Update for {plat}")
                with (
                    mock.patch.object(cli, "_find_repo_dir", return_value=clone),
                    mock.patch.object(cli.shutil, "which", side_effect=lambda x: real_git if x == "git" else None),
                    mock.patch.object(cli.sys, "platform", plat),
                    mock.patch.object(cli, "_send_ipc", return_value=None),
                    mock.patch.object(cli, "_sync_dependencies") as m_sync,
                ):
                    rc, out, err = self._invoke(["update"])
                    self.assertEqual(rc, 0, err)
                    self.assertIn("Updated retype:", out)
                    self.assertIn(expected_hint, out)
                    self.assertEqual((clone / "hello.txt").read_text(encoding="utf-8"), "v2\n")
                    m_sync.assert_not_called()

    def test_update_no_restart_flag_and_non_git_error(self) -> None:
        real_git = cli.shutil.which("git")
        self.assertIsNotNone(real_git)
        with tempfile.TemporaryDirectory() as td:
            work, clone = _make_local_and_remote_repo(Path(td))
            _push_commit(work, "hello.txt", "v2\n", "No restart test")
            with (
                mock.patch.object(cli, "_find_repo_dir", return_value=clone),
                mock.patch.object(cli.shutil, "which", side_effect=lambda x: real_git if x == "git" else None),
                mock.patch.object(cli.sys, "platform", "linux"),
                mock.patch.object(cli.subprocess, "call") as m_call,
            ):
                rc, out, err = self._invoke(["update", "--no-restart"])
                self.assertEqual(rc, 0, err)
                self.assertIn("Updated retype:", out)
                m_call.assert_not_called()

        with mock.patch.object(cli, "_find_repo_dir", return_value=None):
            rc, _, err = self._invoke(["update"])
            self.assertEqual(rc, 1)
            self.assertIn("not running from a git checkout", err)


class TestCliUx(unittest.TestCase):
    def _invoke(self, argv):
        out = io.StringIO()
        err = io.StringIO()
        with mock.patch.object(cli.sys, "stdout", out), mock.patch.object(cli.sys, "stderr", err):
            rc = cli.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_no_args_prints_help_and_exits_zero(self):
        rc, out, err = self._invoke([])
        self.assertEqual(rc, 0, err)
        self.assertIn("usage: retype", out)
        self.assertIn("<command>", out)

    def test_help_command_and_topic(self):
        rc, out, err = self._invoke(["help"])
        self.assertEqual(rc, 0, err)
        self.assertIn("usage: retype", out)

        rc2, out2, err2 = self._invoke(["help", "status"])
        self.assertEqual(rc2, 0, err2)
        self.assertIn("usage: retype status", out2)

    def test_activate_enable_disable_aliases_and_not_running_hint(self):
        with mock.patch.object(cli, "_send_ipc", return_value={"enabled": True}) as m_ipc:
            rc, out, _ = self._invoke(["activate"])
            self.assertEqual(rc, 0)
            self.assertIn("ACTIVE", out)
            m_ipc.assert_called_once_with("resume")

        with mock.patch.object(cli, "_send_ipc", return_value={"enabled": False}) as m_ipc:
            rc, out, _ = self._invoke(["disable"])
            self.assertEqual(rc, 0)
            self.assertIn("PAUSED", out)
            m_ipc.assert_called_once_with("pause")

        with mock.patch.object(cli, "_send_ipc", return_value=None):
            rc, _, err = self._invoke(["toggle"])
            self.assertEqual(rc, 1)
            self.assertIn("retype start", err)


if __name__ == "__main__":
    unittest.main()
