"""Launcher and CLI entrypoint for Retype's native GTK4 dashboard / correction popups.

The GTK code lives in :mod:`retype.ui_gtk` so this module can be imported on
headless machines and in tests without PyGObject.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from typing import List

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


def launch_ui(hidden: bool = False) -> bool:
    """Spawn the UI in the background. A second launch activates the existing window."""
    try:
        log_file = open(config_dir() / "ui.log", "a", encoding="utf-8")
    except OSError:
        log_file = subprocess.DEVNULL
    try:
        subprocess.Popen(
            ui_argv(hidden=hidden),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log_file,
            start_new_session=True,
            close_fds=True,
        )
        return True
    except OSError as exc:
        log.warning("Could not launch Retype UI: %s", exc)
        return False
    finally:
        if hasattr(log_file, "close"):
            log_file.close()


def run_ui(hidden: bool = False) -> int:
    """Run the GTK4 UI in this process (single-instance via GApplication)."""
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
