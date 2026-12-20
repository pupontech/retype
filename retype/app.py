"""No-terminal desktop application entrypoint for Retype.

- When invoked with CLI arguments (e.g. ``retype test "akuo"``, ``retype status``,
  ``retype --version``), delegates directly to ``retype.cli.main``.
- When launched with no arguments (double-click on Retype.app, Retype.exe,
  Linux app launcher, or Login Item), runs the background daemon directly with
  native menu bar / system tray controls, file logging, single-instance locking,
  and guided macOS Accessibility onboarding.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from logging.handlers import RotatingFileHandler
from typing import List, Optional

from .config import Config, config_dir, runtime_dir

log = logging.getLogger("retype.app")

WINDOWS_SINGLE_INSTANCE_MUTEX = r"Local\RetypeSingleInstanceMutex"


def _strip_launcher_args(argv: List[str]) -> List[str]:
    """Remove OS launcher arguments such as macOS LaunchServices -psn_* flags."""
    return [arg for arg in argv if not arg.startswith("-psn_")]


def _configure_desktop_logging(verbose: bool = False) -> None:
    """Configure file logging safely even when stdout/stderr are None (--windowed)."""
    level = logging.DEBUG if verbose else logging.INFO
    handlers: list[logging.Handler] = []
    try:
        log_path = config_dir() / "retype.log"
        handlers.append(
            RotatingFileHandler(
                log_path,
                maxBytes=1_000_000,
                backupCount=2,
                encoding="utf-8",
            )
        )
    except OSError:
        pass
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers or None,
        force=True,
    )


class SingleInstanceLock:
    """Prevent duplicate Retype desktop instances across macOS, Windows, and Linux."""

    def __init__(self, name: str = WINDOWS_SINGLE_INSTANCE_MUTEX) -> None:
        self._name = name
        self._handle: Optional[int] = None
        self._fd: Optional[int] = None

    def acquire(self) -> bool:
        if sys.platform == "win32":
            try:
                import ctypes

                kernel32 = ctypes.windll.kernel32
                kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
                kernel32.CreateMutexW.restype = ctypes.c_void_p
                handle = kernel32.CreateMutexW(None, False, self._name)
                if not handle:
                    return True
                ERROR_ALREADY_EXISTS = 183
                if kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
                    kernel32.CloseHandle(handle)
                    return False
                self._handle = int(handle)
                return True
            except Exception as exc:
                log.debug("Windows single-instance mutex check skipped: %s", exc)
                return True

        try:
            import fcntl

            lock_path = runtime_dir() / "retype.lock"
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                return False
            self._fd = fd
            return True
        except Exception as exc:
            log.debug("POSIX single-instance lock skipped: %s", exc)
            return True

    def release(self) -> None:
        if sys.platform == "win32" and self._handle is not None:
            try:
                import ctypes

                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(self._handle))
            except Exception:
                pass
            self._handle = None
        if self._fd is not None:
            try:
                import fcntl

                fcntl.flock(self._fd, fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None


def _open_macos_accessibility_settings() -> None:
    try:
        subprocess.Popen(
            [
                "open",
                "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        log.debug("Failed to open macOS Accessibility Settings: %s", exc)


def _wait_for_macos_accessibility() -> bool:
    """Guide the user to enable Accessibility without requiring a terminal.

    Returns True once Accessibility permission is granted, or False if the user
    quits while waiting.
    """
    from .platform_mac import is_accessibility_trusted
    from .tray import MacMenuBarTray, TrayController

    if is_accessibility_trusted(prompt=False):
        return True

    # Trigger native macOS dialog once so Retype appears in the Accessibility list.
    if not os.environ.get("CI"):
        is_accessibility_trusted(prompt=True)

    quit_requested = [False]

    def _on_quit() -> None:
        quit_requested[0] = True

    ctrl = TrayController(
        get_state=lambda: {
            "enabled": False,
            "minor_typo_correction": True,
            "toggle_hotkey": "double_rshift",
            "layout": "setup",
            "needs_accessibility": True,
        },
        set_enabled=lambda _v: _open_macos_accessibility_settings(),
        set_minor_typo_correction=lambda _v: None,
        set_toggle_hotkey=lambda _h: None,
        request_quit=_on_quit,
        open_accessibility_settings=_open_macos_accessibility_settings,
    )
    tray = MacMenuBarTray(ctrl)
    tray.start()
    log.info("Waiting for macOS Accessibility permission (use menu bar item to open Settings)")
    try:
        last_check = 0.0
        while not quit_requested[0]:
            tray.pump()
            now = time.monotonic()
            if now - last_check >= 0.5:
                last_check = now
                if is_accessibility_trusted(prompt=False):
                    log.info("macOS Accessibility permission granted")
                    return True
            time.sleep(0.05)
        return False
    finally:
        tray.stop()


def _run_desktop() -> int:
    cfg = Config.load()
    cfg.tray_enabled = True
    _configure_desktop_logging(verbose=cfg.verbose)

    lock = SingleInstanceLock()
    if not lock.acquire():
        log.info("Retype is already running; exiting duplicate launch.")
        return 0

    try:
        if sys.platform == "darwin":
            if not _wait_for_macos_accessibility():
                return 0

        from .daemon import RetypeDaemon

        daemon = RetypeDaemon(cfg)

        def _handle_sig(_signum, _frame):
            daemon.request_quit()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handle_sig)
            except (OSError, ValueError):
                pass

        daemon.run()
        return 0
    except PermissionError as exc:
        log.error("Retype permission error: %s", exc)
        return 1
    except Exception:
        log.exception("Retype crashed unexpectedly")
        return 1
    finally:
        lock.release()


def main(argv: Optional[List[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    cleaned = _strip_launcher_args(raw_args)
    if cleaned:
        from .ui import fast_ui_entry

        fast = fast_ui_entry(cleaned)
        if fast is not None:
            return fast
        from .cli import main as cli_main

        return cli_main(cleaned)
    return _run_desktop()


if __name__ == "__main__":
    raise SystemExit(main())
