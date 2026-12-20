"""Launcher and CLI entrypoint for Retype's dashboard / correction popups.

Linux uses the GTK4 UI in :mod:`retype.ui_gtk`; Windows and macOS use the
Tkinter UI in :mod:`retype.ui_tk`. Both are imported lazily so this module can be
imported on headless machines and in tests without either toolkit.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from typing import List, Optional

from .config import config_dir
from .paths import is_frozen

log = logging.getLogger("retype.ui")


def ui_argv(hidden: bool = False) -> List[str]:
    """Build the argv needed to launch (or remotely activate) the UI process."""
    if is_frozen():
        args = [sys.executable, "ui"]
    else:
        args = [sys.executable, "-m", "retype", "ui"]
    if hidden:
        args.append("--hidden")
    return args


def launch_ui(hidden: bool = False) -> Optional[subprocess.Popen]:
    """Spawn the UI in the background. A second launch activates the existing window.

    Returns the child process, or None if it could not be started.
    """
    try:
        log_file = open(config_dir() / "ui.log", "a", encoding="utf-8")
    except OSError:
        log_file = subprocess.DEVNULL
    kwargs: dict = {}
    if sys.platform == "win32":
        # No console window when started from python.exe in a source checkout.
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if not hidden:
            # A tray click gives us foreground rights; pass them on so the dashboard
            # window comes to the front instead of opening behind other windows.
            try:
                import ctypes

                ctypes.WinDLL("user32").AllowSetForegroundWindow(0xFFFFFFFF)  # ASFW_ANY
            except Exception:
                pass
    else:
        kwargs["start_new_session"] = True
    try:
        return subprocess.Popen(
            ui_argv(hidden=hidden),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log_file,
            close_fds=True,
            **kwargs,
        )
    except OSError as exc:
        log.warning("Could not launch Retype UI: %s", exc)
        return None
    finally:
        if hasattr(log_file, "close"):
            log_file.close()


def run_ui(hidden: bool = False) -> int:
    """Run the dashboard in this process: GTK4 on Linux, Tkinter on Windows and macOS."""
    if sys.platform == "win32" or sys.platform == "darwin":
        try:
            from .ui_tk import run_tk_ui
        except Exception as exc:
            print(f"Retype UI needs Tkinter: {exc}", file=sys.stderr)
            return 1
        return run_tk_ui(hidden=hidden)
    if not (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")):
        print("Retype UI needs a graphical session (Wayland or X11).", file=sys.stderr)
        return 1
    try:
        from .ui_gtk import run_gtk_ui
    except Exception as exc:
        print(
            "Retype UI needs GTK 4 (install python3-gobject and gtk4): " f"{exc}",
            file=sys.stderr,
        )
        return 1
    return run_gtk_ui(hidden=hidden)


def fast_ui_entry(argv: List[str]) -> Optional[int]:
    """Run ``ui [--hidden]`` without importing the CLI (which loads numpy & wordfreq).

    Returns None when ``argv`` is anything else, so the caller falls back to the CLI.
    """
    if not argv or argv[0] != "ui" or any(a not in ("--hidden",) for a in argv[1:]):
        return None
    return run_ui(hidden="--hidden" in argv[1:])
