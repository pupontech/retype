"""Tkinter implementation of Retype's dashboard and live correction popup (Windows, macOS).

Mirrors the GTK4 UI in :mod:`retype.ui_gtk`: the same four pages, controls, colors
(:mod:`retype.ui_theme`) and floating correction card. Tkinter ships with Python,
so this adds no dependencies.

The dashboard runs in its own process and talks to the daemon over IPC, so drawing
the UI never competes with the daemon's keyboard hook for the GIL. On Windows the
daemon starts it hidden (``retype ui --hidden``) to show correction popups; opening
the dashboard from the tray signals that running instance to show its window.
"""

from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import tkinter as tk
    import tkinter.font as tkfont
    from tkinter import ttk
except ImportError:  # pragma: no cover - only on Pythons built without Tk
    tk = None  # type: ignore[assignment]
    tkfont = None  # type: ignore[assignment]
    ttk = None  # type: ignore[assignment]

from . import __version__
from .config import TOGGLE_HOTKEY_OPTIONS, Config, UsageState, toggle_hotkey_label, usage_state_path
from .ipc import send_ipc
from .paths import bundle_root
from .ui_theme import format_count, kind_label, palette

POLL_S = 0.35
TOAST_MS = 2800
# A hidden helper exits once its daemon has been gone this long (or never showed up).
OFFLINE_EXIT_S = 6.0
STARTUP_GRACE_S = 30.0

UI_MUTEX = r"Local\RetypeUiSingleInstance"
UI_SHOW_EVENT = r"Local\RetypeUiShowEvent"

NAV_ITEMS = [
    ("overview", "Overview", "\u2302"),
    ("corrections", "Corrections", "\u2630"),
    ("settings", "Settings", "\u2699"),
    ("about", "About", "\u24d8"),
]

KIND_COLORS = {
    "typo": "green",
    "layout": "accent",
    "shortcut": "purple",
    "punctuation": "orange",
    "spacing": "blue",
}


# ---------------------------------------------------------------------------
# Pure helpers (no Tk needed; unit tested)
# ---------------------------------------------------------------------------

_RGBA = re.compile(r"rgba\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([0-9.]+)\s*\)")


def _hex_rgb(color: str) -> tuple[int, int, int]:
    c = color.lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def blend(color: str, background: str) -> str:
    """Flatten a theme color onto a background, since Tk has no alpha. Hex passes through."""
    m = _RGBA.fullmatch(color.strip())
    if not m:
        return color
    r, g, b = (int(m.group(i)) for i in (1, 2, 3))
    a = max(0.0, min(1.0, float(m.group(4))))
    br, bg, bb = _hex_rgb(background)
    mix = lambda fg, base: round(fg * a + base * (1 - a))  # noqa: E731
    return f"#{mix(r, br):02x}{mix(g, bg):02x}{mix(b, bb):02x}"


def tk_palette(dark: bool) -> dict[str, str]:
    """The shared ui_theme palette with every rgba() flattened to a Tk-usable hex color."""
    p = dict(palette(dark))
    p["hover_bg"] = blend(p["hover_bg"], p["sidebar_bg"])
    for key in ("accent_tint", "green_tint", "orange_tint", "purple_tint", "blue_tint"):
        p[key] = blend(p[key], p["card_bg"])
    p["shadow"] = blend(p["shadow"], p["window_bg"])
    return p


def kind_colors(kind: str, p: dict[str, str]) -> tuple[str, str]:
    """(background, foreground) of the pill for a correction kind."""
    name = KIND_COLORS.get(kind, "green")
    return p[f"{name}_tint"], p[name]


def clip(text: object, limit: int = 40) -> str:
    s = str(text or "")
    return s if len(s) <= limit else s[: limit - 1] + "\u2026"


def detect_dark() -> bool:
    override = os.environ.get("RETYPE_UI_THEME", "").strip().lower()
    if override in ("dark", "light"):
        return override == "dark"
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
            ) as key:
                return int(winreg.QueryValueEx(key, "AppsUseLightTheme")[0]) == 0
        except OSError:
            return False
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["defaults", "read", "-g", "AppleInterfaceStyle"],
                capture_output=True,
                text=True,
                timeout=1.0,
            )
            return "dark" in out.stdout.lower()
        except Exception:
            return False
    return True


class StatusTracker:
    """Finds corrections that are new since the last status poll (same rules as the GTK UI)."""

    def __init__(self) -> None:
        self._pid: Any = None
        self._seq = 0

    def new_events(self, status: dict) -> list[dict]:
        events = [e for e in (status.get("recent_switches") or []) if isinstance(e, dict)]
        seqs = [int(e.get("seq") or 0) for e in events]
        pid = status.get("pid")
        if pid != self._pid:
            # First poll, or the daemon restarted: everything listed is old news.
            self._pid = pid
            self._seq = max(seqs, default=0)
            return []
        fresh = sorted((e for e in events if int(e.get("seq") or 0) > self._seq), key=lambda e: int(e.get("seq") or 0))
        if fresh:
            self._seq = int(fresh[-1].get("seq") or 0)
        return fresh


def logo_path(size: int) -> Optional[str]:
    """Smallest bundled logo PNG at least ``size`` px, else the largest one."""
    sizes = [30, 34, 52, 128, 256]
    ordered = [s for s in sizes if s >= size] + sorted((s for s in sizes if s < size), reverse=True)
    for s in ordered:
        for base in (Path(__file__).resolve().parent / "assets", bundle_root() / "retype" / "assets"):
            candidate = base / f"retype-{s}.png"
            if candidate.is_file():
                return str(candidate)
    return None


# ---------------------------------------------------------------------------
# Windows integration
# ---------------------------------------------------------------------------


class _Win32:
    """Small typed ctypes surface for the Windows-only window tweaks."""

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self.ctypes = ctypes
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        u, k = self.user32, self.kernel32
        k.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        k.CreateMutexW.restype = wintypes.HANDLE
        k.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        k.CreateEventW.restype = wintypes.HANDLE
        k.SetEvent.argtypes = [wintypes.HANDLE]
        k.SetEvent.restype = wintypes.BOOL
        k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k.WaitForSingleObject.restype = wintypes.DWORD
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        k.CloseHandle.restype = wintypes.BOOL
        u.AllowSetForegroundWindow.argtypes = [wintypes.DWORD]
        u.AllowSetForegroundWindow.restype = wintypes.BOOL
        u.SetForegroundWindow.argtypes = [wintypes.HWND]
        u.SetForegroundWindow.restype = wintypes.BOOL
        u.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
        u.GetWindowLongPtrW.restype = ctypes.c_ssize_t
        u.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        u.SetWindowLongPtrW.restype = ctypes.c_ssize_t
        u.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        u.ShowWindow.restype = wintypes.BOOL
        u.SetWindowPos.argtypes = [
            wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT,
        ]
        u.SetWindowPos.restype = wintypes.BOOL
        u.SystemParametersInfoW.argtypes = [wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT]
        u.SystemParametersInfoW.restype = wintypes.BOOL
        self.wintypes = wintypes
        try:
            self.dwmapi = ctypes.WinDLL("dwmapi")
            self.dwmapi.DwmSetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        except OSError:
            self.dwmapi = None

    @staticmethod
    def set_dpi_aware() -> None:
        import ctypes

        try:
            ctypes.WinDLL("shcore").SetProcessDpiAwareness(1)  # system DPI aware
        except Exception:
            try:
                ctypes.WinDLL("user32").SetProcessDPIAware()
            except Exception:
                pass

    def dwm_int(self, hwnd: int, attribute: int, value: int) -> None:
        if self.dwmapi is None:
            return
        v = self.ctypes.c_int(value)
        try:
            self.dwmapi.DwmSetWindowAttribute(hwnd, attribute, self.ctypes.byref(v), self.ctypes.sizeof(v))
        except Exception:
            pass

    def dark_titlebar(self, hwnd: int, dark: bool) -> None:
        self.dwm_int(hwnd, 20, 1 if dark else 0)  # DWMWA_USE_IMMERSIVE_DARK_MODE

    def round_corners(self, hwnd: int) -> None:
        self.dwm_int(hwnd, 33, 2)  # DWMWA_WINDOW_CORNER_PREFERENCE = DWMWCP_ROUND (Windows 11)

    def make_overlay(self, hwnd: int) -> None:
        """Never activate, stay out of the taskbar & Alt+Tab, and let clicks pass through."""
        GWL_EXSTYLE = -20
        style = self.user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
        style |= 0x08000000 | 0x00000080 | 0x00000008 | 0x00080000 | 0x00000020
        # WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT
        self.user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style)

    def show_noactivate(self, hwnd: int, x: int, y: int, w: int, h: int) -> None:
        SWP_NOACTIVATE, SWP_SHOWWINDOW = 0x0010, 0x0040
        self.user32.SetWindowPos(hwnd, -1, x, y, w, h, SWP_NOACTIVATE | SWP_SHOWWINDOW)  # HWND_TOPMOST
        self.user32.ShowWindow(hwnd, 4)  # SW_SHOWNOACTIVATE

    def hide(self, hwnd: int) -> None:
        self.user32.ShowWindow(hwnd, 0)  # SW_HIDE

    def work_area(self) -> Optional[tuple[int, int, int, int]]:
        rect = self.wintypes.RECT()
        if self.user32.SystemParametersInfoW(0x0030, 0, self.ctypes.byref(rect), 0):  # SPI_GETWORKAREA
            return rect.left, rect.top, rect.right, rect.bottom
        return None


class SingleInstance:
    """One dashboard process per session on Windows; later launches ask it to show itself."""

    def __init__(self) -> None:
        self._win: Optional[_Win32] = None
        self._mutex = None
        self._event = None

    def acquire(self) -> bool:
        if sys.platform != "win32":
            return True
        try:
            self._win = _Win32()
        except Exception:
            return True
        k = self._win.kernel32
        self._event = k.CreateEventW(None, False, False, UI_SHOW_EVENT)
        self._mutex = k.CreateMutexW(None, False, UI_MUTEX)
        if self._mutex and self._win.ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
            k.CloseHandle(self._mutex)
            self._mutex = None
            return False
        return True

    def signal_existing(self) -> None:
        if self._win is not None and self._event:
            # Windows only lets the running helper come to the front if we pass on our
            # foreground rights (we were just launched from a tray click).
            self._win.user32.AllowSetForegroundWindow(0xFFFFFFFF)  # ASFW_ANY
            self._win.kernel32.SetEvent(self._event)

    def show_requested(self) -> bool:
        if self._win is None or not self._event:
            return False
        return self._win.kernel32.WaitForSingleObject(self._event, 0) == 0  # WAIT_OBJECT_0


# ---------------------------------------------------------------------------
# Background IPC worker
# ---------------------------------------------------------------------------


class IpcWorker:
    """Polls the daemon and sends commands off the Tk thread, so a busy daemon never freezes the UI."""

    def __init__(self) -> None:
        self.commands: "queue.Queue[str]" = queue.Queue()
        self.results: "queue.Queue[Optional[dict]]" = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="retype-ui-ipc", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def send(self, command: str) -> None:
        self.commands.put(command)

    def _run(self) -> None:
        while True:
            try:
                cmd = self.commands.get(timeout=POLL_S)
            except queue.Empty:
                cmd = "status"
            self.results.put(send_ipc(cmd, timeout=1.0))


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------


class ToggleSwitch:
    """Pill switch drawn on a canvas, matching the GTK `.toggle` style."""

    def __init__(self, parent: Any, ui: "RetypeTkUi", active: bool, on_change: Callable[[bool], None]) -> None:
        self.ui = ui
        self.active = bool(active)
        self.on_change = on_change
        s = ui.s
        self.w, self.h = round(46 * s), round(26 * s)
        self.widget = tk.Canvas(
            parent, width=self.w, height=self.h, bg=parent["bg"], highlightthickness=0, bd=0, cursor="hand2"
        )
        self.widget.bind("<Button-1>", self._click)
        self._draw()

    def _draw(self) -> None:
        c, p, s = self.widget, self.ui.p, self.ui.s
        c.delete("all")
        w, h = self.w, self.h
        track = p["accent"] if self.active else p["track_off"]
        edge = p["accent"] if self.active else p["toggle_off"]
        r = h / 2
        for x0 in (0, w - h):
            c.create_oval(x0 + 1, 1, x0 + h - 1, h - 1, fill=track, outline=edge, width=max(1, round(1.5 * s)))
        c.create_rectangle(r, 1, w - r, h - 1, fill=track, outline="")
        c.create_line(r, 1, w - r, 1, fill=edge, width=max(1, round(1.5 * s)))
        c.create_line(r, h - 1, w - r, h - 1, fill=edge, width=max(1, round(1.5 * s)))
        if self.active:
            d, m = round(18 * s), round(4 * s)
            x = w - m - d
            c.create_oval(x, m, x + d, m + d, fill=p["badge_text"], outline="")
        else:
            d, m = round(16 * s), round(5 * s)
            c.create_oval(m, m, m + d, m + d, fill=p["toggle_off"], outline="")

    def set(self, active: bool) -> None:
        if bool(active) != self.active:
            self.active = bool(active)
            self._draw()

    def _click(self, _event: Any) -> None:
        self.active = not self.active
        self._draw()
        self.on_change(self.active)


class FlatButton:
    def __init__(self, parent: Any, ui: "RetypeTkUi", text: str, on_click: Callable[[], None]) -> None:
        self.ui, self.on_click, self.enabled = ui, on_click, True
        p = ui.p
        self.widget = tk.Label(
            parent, text=text, font=ui.f["btn"], bg=p["keycap_bg"], fg=p["text_primary"],
            padx=round(14 * ui.s), pady=round(6 * ui.s), cursor="hand2",
            highlightthickness=1, highlightbackground=p["card_border"], highlightcolor=p["card_border"],
        )
        self.widget.bind("<Button-1>", lambda _e: self.enabled and self.on_click())
        self.widget.bind("<Enter>", lambda _e: self.enabled and self.widget.configure(bg=p["nav_sel"]))
        self.widget.bind("<Leave>", lambda _e: self.widget.configure(bg=p["keycap_bg"]))

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)
        p = self.ui.p
        self.widget.configure(
            fg=p["text_primary"] if enabled else p["text_secondary"], cursor="hand2" if enabled else "arrow"
        )


class HotkeyMenu:
    def __init__(self, parent: Any, ui: "RetypeTkUi", on_select: Callable[[int], None]) -> None:
        p = ui.p
        self.var = tk.IntVar(value=0)
        self.widget = tk.Menubutton(
            parent, text=TOGGLE_HOTKEY_OPTIONS[0][1] + "  \u25be", font=ui.f["body"], bg=p["keycap_bg"],
            fg=p["text_primary"], activebackground=p["nav_sel"], activeforeground=p["text_primary"],
            relief="flat", highlightthickness=1, highlightbackground=p["card_border"],
            padx=round(10 * ui.s), pady=round(4 * ui.s), width=24, anchor="w", cursor="hand2", direction="below",
        )
        menu = tk.Menu(
            self.widget, tearoff=0, font=ui.f["body"], bg=p["card_bg"], fg=p["text_primary"],
            activebackground=p["accent"], activeforeground=p["badge_text"], selectcolor=p["accent"],
        )
        for index, (_hk, label) in enumerate(TOGGLE_HOTKEY_OPTIONS):
            menu.add_radiobutton(label=label, value=index, variable=self.var, command=lambda i=index: on_select(i))
        self.widget.configure(menu=menu)

    def set_index(self, index: int) -> None:
        self.var.set(index)
        self.widget.configure(text=TOGGLE_HOTKEY_OPTIONS[index][1] + "  \u25be")


class ScrollPage:
    """A scrollable page whose inner frame always fills the visible width."""

    def __init__(self, parent: Any, ui: "RetypeTkUi") -> None:
        p, s = ui.p, ui.s
        self.outer = tk.Frame(parent, bg=p["window_bg"])
        self.canvas = tk.Canvas(self.outer, bg=p["window_bg"], highlightthickness=0, bd=0)
        self.bar = ttk.Scrollbar(self.outer, orient="vertical", command=self.canvas.yview, style="Retype.Vertical.TScrollbar")
        self.canvas.configure(yscrollcommand=self._on_scroll)
        self.inner = tk.Frame(self.canvas, bg=p["window_bg"], padx=round(28 * s), pady=round(26 * s))
        self._win = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))

    def _on_scroll(self, first: str, last: str) -> None:
        if float(first) <= 0.0 and float(last) >= 1.0:
            self.bar.pack_forget()
        else:
            self.bar.pack(side="right", fill="y")
        self.bar.set(first, last)

    def wheel(self, delta_units: int) -> None:
        first, last = self.canvas.yview()
        if first > 0.0 or last < 1.0:
            self.canvas.yview_scroll(delta_units, "units")


# ---------------------------------------------------------------------------
# Correction popup
# ---------------------------------------------------------------------------


class Toast:
    """Bottom-center correction card that never takes keyboard focus."""

    def __init__(self, ui: "RetypeTkUi") -> None:
        self.ui = ui
        self.win32 = ui.win32
        self._hide_job: Optional[str] = None
        self.top = tk.Toplevel(ui.root)
        self.top.overrideredirect(True)
        self.top.attributes("-topmost", True)
        if sys.platform == "win32":
            self.top.attributes("-alpha", 0.0)
        self._build()
        self.top.update_idletasks()
        self._hwnd = 0
        if self.win32 is not None:
            try:
                self._hwnd = int(self.top.wm_frame(), 16)
                self.win32.make_overlay(self._hwnd)
                self.win32.round_corners(self._hwnd)
                self.win32.hide(self._hwnd)
                self.top.attributes("-alpha", 0.97)
            except Exception:
                self._hwnd = 0
        if not self._hwnd:
            self.top.withdraw()

    def _build(self) -> None:
        ui, p, s = self.ui, self.ui.p, self.ui.s
        self.card = tk.Frame(
            self.top, bg=p["card_bg"], highlightthickness=1, highlightbackground=p["card_border"],
            padx=round(16 * s), pady=round(12 * s),
        )
        self.card.pack(fill="both", expand=True)
        img = ui.image(34)
        if img is not None:
            tk.Label(self.card, image=img, bg=p["card_bg"]).pack(side="left", padx=(0, round(12 * s)))
        col = tk.Frame(self.card, bg=p["card_bg"])
        col.pack(side="left")
        top = tk.Frame(col, bg=p["card_bg"])
        top.pack(anchor="w")
        tk.Label(top, text="CORRECTED", font=ui.f["kicker"], fg=p["text_secondary"], bg=p["card_bg"]).pack(side="left")
        self.pill = tk.Label(top, font=ui.f["pill"], padx=round(8 * s), pady=round(1 * s))
        self.pill.pack(side="left", padx=(round(8 * s), 0))
        row = tk.Frame(col, bg=p["card_bg"])
        row.pack(anchor="w", pady=(round(2 * s), 0))
        self.old = tk.Label(row, font=ui.f["toast_old"], fg=p["text_secondary"], bg=p["card_bg"])
        self.old.pack(side="left")
        tk.Label(row, text="\u2192", font=ui.f["toast_new"], fg=p["accent"], bg=p["card_bg"]).pack(side="left", padx=round(8 * s))
        self.new = tk.Label(row, font=ui.f["toast_new"], fg=p["text_primary"], bg=p["card_bg"])
        self.new.pack(side="left")
        count_col = tk.Frame(self.card, bg=p["card_bg"])
        count_col.pack(side="left", padx=(round(18 * s), 0))
        self.count = tk.Label(count_col, font=ui.f["toast_count"], fg=p["text_primary"], bg=p["card_bg"])
        self.count.pack(anchor="e")
        tk.Label(count_col, text="FIXED", font=ui.f["kicker_small"], fg=p["text_secondary"], bg=p["card_bg"]).pack(anchor="e")

    def show(self, event: dict, total: int) -> None:
        p = self.ui.p
        kind = str(event.get("kind") or "typo")
        bg, fg = kind_colors(kind, p)
        self.pill.configure(text=kind_label(kind), bg=bg, fg=fg)
        self.old.configure(text=clip(event.get("from_text"), 32))
        self.new.configure(text=clip(event.get("to_text"), 32))
        self.count.configure(text=format_count(total))
        self.top.update_idletasks()
        w, h = self.top.winfo_reqwidth(), self.top.winfo_reqheight()
        area = self.win32.work_area() if self.win32 is not None else None
        if area is None:
            left, top, right, bottom = 0, 0, self.top.winfo_screenwidth(), self.top.winfo_screenheight()
            margin = round(72 * self.ui.s)
        else:
            left, top, right, bottom = area
            margin = round(24 * self.ui.s)
        x, y = left + (right - left - w) // 2, bottom - margin - h
        if self._hwnd:
            self.win32.show_noactivate(self._hwnd, x, y, w, h)
        else:
            self.top.geometry(f"{w}x{h}+{x}+{y}")
            self.top.deiconify()
            self.top.lift()
        if self._hide_job is not None:
            self.top.after_cancel(self._hide_job)
        self._hide_job = self.top.after(TOAST_MS, self.hide)

    def hide(self) -> None:
        self._hide_job = None
        if self._hwnd:
            self.win32.hide(self._hwnd)
        else:
            self.top.withdraw()

    def destroy(self) -> None:
        try:
            self.top.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------


class RetypeTkUi:
    def __init__(self, root: Any, hidden: bool, instance: SingleInstance) -> None:
        self.root = root
        self.instance = instance
        self.win32: Optional[_Win32] = None
        if sys.platform == "win32":
            try:
                self.win32 = _Win32()
            except Exception:
                self.win32 = None
        self.s = max(1.0, float(root.winfo_fpixels("1i")) / 96.0)
        self.config = Config.load()
        self.dark = detect_dark()
        self.p = tk_palette(self.dark)
        self.f: dict[str, Any] = {}
        self._images: dict[int, Any] = {}
        self.status: Optional[dict] = None
        self.tracker = StatusTracker()
        self.worker = IpcWorker()
        self._syncing = False
        self._visible = not hidden
        self._started = time.monotonic()
        self._last_online: Optional[float] = None
        self._ever_online = False
        self._events_sig: Any = None
        self._theme_checked = time.monotonic()
        self.toast: Optional[Toast] = None
        self._sized = False

    # -- lifecycle --------------------------------------------------------

    def start(self) -> None:
        self.root.title("Retype")
        self.root.protocol("WM_DELETE_WINDOW", self.hide_window)
        self.root.bind_all("<MouseWheel>", self._on_wheel)
        self._build_all()
        if self._visible:
            self.show_window()
        else:
            self.root.withdraw()
        self.worker.start()
        self.root.after(100, self._drain)
        self.root.after(250, self._housekeeping)

    def show_window(self) -> None:
        self._visible = True
        self.root.deiconify()
        self.root.lift()
        if self.win32 is not None:
            try:
                self.win32.user32.SetForegroundWindow(int(self.root.wm_frame(), 16))
            except Exception:
                pass
        try:
            self.root.focus_force()
        except Exception:
            pass

    def hide_window(self) -> None:
        # The process stays alive while the daemon runs, so correction popups keep working.
        self._visible = False
        self.root.withdraw()

    def _housekeeping(self) -> None:
        if self.instance.show_requested():
            self.show_window()
        now = time.monotonic()
        if not self._visible:
            if self._ever_online and self._last_online is not None and now - self._last_online > OFFLINE_EXIT_S:
                self.root.destroy()
                return
            if not self._ever_online and now - self._started > STARTUP_GRACE_S:
                self.root.destroy()
                return
        if now - self._theme_checked > 5.0:
            self._theme_checked = now
            dark = detect_dark()
            if dark != self.dark:
                self.dark, self.p = dark, tk_palette(dark)
                self._build_all()
        self.root.after(250, self._housekeeping)

    def _drain(self) -> None:
        latest = None
        got = False
        try:
            while True:
                latest = self.worker.results.get_nowait()
                got = True
        except queue.Empty:
            pass
        if got:
            self._apply_status(latest)
        self.root.after(100, self._drain)

    # -- theme & fonts ----------------------------------------------------

    def _fonts(self) -> None:
        s = self.s
        sans = "Segoe UI" if sys.platform == "win32" else "Helvetica Neue"
        serif = "Georgia"
        # Georgia draws old-style figures (a "0" looks like an "o"); Cambria's are lining.
        numbers = "Cambria" if sys.platform == "win32" else serif
        px = lambda n: -round(n * s)  # noqa: E731 - negative sizes are pixels in Tk
        spec = {
            "body": (sans, px(14), "normal"),
            "row": (sans, px(14), "bold"),
            "caption": (sans, px(13), "normal"),
            "tiny": (sans, px(11), "normal"),
            "btn": (sans, px(13), "bold"),
            "nav": (sans, px(14), "normal"),
            "nav_sel": (sans, px(14), "bold"),
            "nav_icon": ("Segoe UI Symbol" if sys.platform == "win32" else sans, px(15), "normal"),
            "brand": (sans, px(16), "bold"),
            "page": (serif, px(32), "normal"),
            "hero": (sans, px(22), "bold"),
            "section": (sans, px(13), "bold"),
            "stat": (numbers, px(32), "normal"),
            "stat_inline": (numbers, px(26), "normal"),
            "pill": (sans, px(11), "bold"),
            "kicker": (sans, px(11), "bold"),
            "kicker_small": (sans, px(10), "bold"),
            "corr_time": (sans, px(12), "normal"),
            "corr_reason": (sans, px(12), "normal"),
            "corr_new": (sans, px(14), "bold"),
            "toast_new": (sans, px(15), "bold"),
            "toast_count": (numbers, px(22), "normal"),
            "link": (sans, px(13), "underline"),
        }
        self.f = {}
        for name, (family, size, style) in spec.items():
            self.f[name] = tkfont.Font(
                root=self.root, family=family, size=size,
                weight="bold" if style == "bold" else "normal", underline=style == "underline",
            )
        self.f["corr_old"] = tkfont.Font(root=self.root, family=sans, size=px(14), overstrike=True)
        self.f["toast_old"] = tkfont.Font(root=self.root, family=sans, size=px(15), overstrike=True)

    def image(self, size: int) -> Any:
        target = round(size * self.s)
        if target not in self._images:
            path = logo_path(target)
            self._images[target] = tk.PhotoImage(master=self.root, file=path) if path else None
        return self._images[target]

    def _style_ttk(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        p = self.p
        style.configure(
            "Retype.Vertical.TScrollbar", troughcolor=p["window_bg"], background=p["track_off"],
            bordercolor=p["window_bg"], lightcolor=p["track_off"], darkcolor=p["track_off"],
            arrowcolor=p["text_secondary"], gripcount=0, arrowsize=round(12 * self.s),
        )
        style.map("Retype.Vertical.TScrollbar", background=[("active", p["toggle_off"])])

    # -- building ---------------------------------------------------------

    def _build_all(self) -> None:
        for child in self.root.winfo_children():
            child.destroy()
        if self.toast is not None:
            self.toast.destroy()
        self._fonts()
        self._style_ttk()
        p, s = self.p, self.s
        self.root.configure(bg=p["window_bg"])
        if not self._sized:
            self._sized = True
            self.root.geometry(f"{round(980 * s)}x{round(700 * s)}")
            self.root.minsize(round(800 * s), round(560 * s))
        icon = self.image(128)
        if icon is not None:
            self.root.iconphoto(True, icon)
        self._enabled_switches: list[ToggleSwitch] = []
        self._typo_switches: list[ToggleSwitch] = []
        self._toast_switches: list[ToggleSwitch] = []
        self._total_labels: list[Any] = []
        self._hotkey_menus: dict[str, HotkeyMenu] = {}
        self._nav: dict[str, tuple[Any, Any, Any]] = {}
        self._pages: dict[str, ScrollPage] = {}
        self._current = "overview"

        sidebar = tk.Frame(self.root, bg=p["sidebar_bg"], width=round(218 * s))
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        tk.Frame(self.root, bg=p["card_border"], width=1).pack(side="left", fill="y")
        self._build_sidebar(sidebar)

        self.content = tk.Frame(self.root, bg=p["window_bg"])
        self.content.pack(side="left", fill="both", expand=True)
        for key, builder in (
            ("overview", self._build_overview),
            ("corrections", self._build_corrections),
            ("settings", self._build_settings),
            ("about", self._build_about),
        ):
            page = ScrollPage(self.content, self)
            builder(page.inner)
            self._pages[key] = page
        self.show_page("overview")
        self.toast = Toast(self)
        if self.win32 is not None:
            self.root.update_idletasks()
            try:
                hwnd = int(self.root.wm_frame(), 16)
                self.win32.dark_titlebar(hwnd, self.dark)
            except Exception:
                pass
        self._events_sig = None
        self._apply_status(self.status)

    def _label(self, parent: Any, text: str, font: str, fg: str = "text_primary", **kw: Any) -> Any:
        return tk.Label(parent, text=text, font=self.f[font], fg=self.p[fg], bg=parent["bg"], **kw)

    def _card(self, parent: Any, padx: int = 16, pady: int = 6) -> Any:
        card = tk.Frame(
            parent, bg=self.p["card_bg"], highlightthickness=1, highlightbackground=self.p["card_border"],
            padx=round(padx * self.s), pady=round(pady * self.s),
        )
        card.pack(fill="x")
        return card

    def _sep(self, parent: Any) -> None:
        tk.Frame(parent, bg=self.p["card_border"], height=1).pack(fill="x")

    def _section(self, parent: Any, title: str) -> Any:
        row = tk.Frame(parent, bg=self.p["window_bg"])
        row.pack(fill="x", pady=(round(20 * self.s), round(8 * self.s)))
        self._label(row, title, "section").pack(side="left")
        return row

    def _setting_row(self, card: Any, title: str, caption: str) -> tuple[Any, Any, Any]:
        s = self.s
        row = tk.Frame(card, bg=card["bg"])
        row.pack(fill="x", pady=round(12 * s))
        right = tk.Frame(row, bg=card["bg"])
        right.pack(side="right", padx=(round(16 * s), 0))
        text = tk.Frame(row, bg=card["bg"])
        text.pack(side="left", fill="x", expand=True)
        self._label(text, title, "row", anchor="w").pack(fill="x")
        cap = None
        if caption:
            cap = self._label(text, caption, "caption", fg="text_secondary", anchor="w", justify="left", wraplength=round(520 * s))
            cap.pack(fill="x")
        return row, right, cap

    def _switch(self, parent: Any, on_change: Callable[[bool], None], bucket: list) -> ToggleSwitch:
        sw = ToggleSwitch(parent, self, True, on_change)
        sw.widget.pack(side="right")
        bucket.append(sw)
        return sw

    def _dot(self, parent: Any) -> Any:
        d = round(9 * self.s)
        c = tk.Canvas(parent, width=d, height=d, bg=parent["bg"], highlightthickness=0, bd=0)
        c.create_oval(0, 0, d - 1, d - 1, fill=self.p["green"], outline="", tags="dot")
        return c

    def _set_dot(self, dot: Any, on: bool) -> None:
        dot.itemconfigure("dot", fill=self.p["green"] if on else self.p["orange"])

    def _build_sidebar(self, side: Any) -> None:
        p, s = self.p, self.s
        brand = tk.Frame(side, bg=p["sidebar_bg"])
        brand.pack(fill="x", padx=round(18 * s), pady=(round(20 * s), round(16 * s)))
        img = self.image(30)
        if img is not None:
            tk.Label(brand, image=img, bg=p["sidebar_bg"]).pack(side="left", padx=(0, round(10 * s)))
        text = tk.Frame(brand, bg=p["sidebar_bg"])
        text.pack(side="left")
        self._label(text, "Retype", "brand", anchor="w").pack(fill="x")
        self._label(text, f"Version {__version__}", "tiny", fg="text_secondary", anchor="w").pack(fill="x")

        for key, title, icon in NAV_ITEMS:
            item = tk.Frame(side, bg=p["sidebar_bg"], cursor="hand2", padx=round(10 * s), pady=round(8 * s))
            item.pack(fill="x", padx=round(10 * s), pady=1)
            ic = tk.Label(item, text=icon, font=self.f["nav_icon"], fg=p["accent"], bg=p["sidebar_bg"], width=2)
            ic.pack(side="left")
            lb = tk.Label(item, text=title, font=self.f["nav"], fg=p["text_secondary"], bg=p["sidebar_bg"], anchor="w")
            lb.pack(side="left", fill="x", expand=True, padx=(round(6 * s), 0))
            for w in (item, ic, lb):
                w.bind("<Button-1>", lambda _e, k=key: self.show_page(k))
                w.bind("<Enter>", lambda _e, k=key: self._hover_nav(k, True))
                w.bind("<Leave>", lambda _e, k=key: self._hover_nav(k, False))
            self._nav[key] = (item, ic, lb)

        footer = tk.Frame(side, bg=p["card_bg"], highlightthickness=1, highlightbackground=p["card_border"],
                          padx=round(12 * s), pady=round(10 * s))
        footer.pack(side="bottom", fill="x", padx=round(14 * s), pady=round(14 * s))
        row = tk.Frame(footer, bg=p["card_bg"])
        row.pack(fill="x")
        self._side_dot = self._dot(row)
        self._side_dot.pack(side="left", padx=(0, round(8 * s)))
        self._side_status = self._label(row, "Connecting\u2026", "row", anchor="w")
        self._side_status.pack(side="left")
        self._side_note = self._label(footer, "", "tiny", fg="text_secondary", anchor="w")
        self._side_note.pack(fill="x")

    def _hover_nav(self, key: str, inside: bool) -> None:
        if key == self._current:
            return
        bg = self.p["hover_bg"] if inside else self.p["sidebar_bg"]
        for w in self._nav[key]:
            w.configure(bg=bg)

    def show_page(self, key: str) -> None:
        self._current = key
        for k, page in self._pages.items():
            if k == key:
                page.outer.pack(fill="both", expand=True)
            else:
                page.outer.pack_forget()
        p = self.p
        for k, (item, ic, lb) in self._nav.items():
            sel = k == key
            bg = p["nav_sel"] if sel else p["sidebar_bg"]
            for w in (item, ic, lb):
                w.configure(bg=bg)
            lb.configure(fg=p["text_primary"] if sel else p["text_secondary"], font=self.f["nav_sel" if sel else "nav"])

    def _on_wheel(self, event: Any) -> None:
        page = self._pages.get(self._current)
        if page is not None and event.delta:
            page.wheel(-1 if event.delta > 0 else 1)

    def _hero(self, page: Any, blurb: str, local_pill: bool) -> None:
        s = self.s
        card = self._card(page, padx=18, pady=16)
        img = self.image(52)
        if img is not None:
            tk.Label(card, image=img, bg=card["bg"]).pack(side="left", padx=(0, round(14 * s)))
        if local_pill:
            tk.Label(card, text="Local only", font=self.f["pill"], bg=self.p["green_tint"], fg=self.p["green"],
                     padx=round(9 * s), pady=round(3 * s)).pack(side="right")
        col = tk.Frame(card, bg=card["bg"])
        col.pack(side="left", fill="x", expand=True)
        top = tk.Frame(col, bg=card["bg"])
        top.pack(fill="x")
        self._label(top, "Retype", "hero").pack(side="left")
        self._label(top, f"Version {__version__}", "caption", fg="text_secondary").pack(side="left", padx=round(8 * s), pady=(round(6 * s), 0))
        self._label(col, blurb, "caption", fg="text_secondary", anchor="w", justify="left", wraplength=round(560 * s)).pack(fill="x")

    def _build_overview(self, page: Any) -> None:
        s = self.s
        self._label(page, "Overview", "page", anchor="w").pack(fill="x", pady=(0, round(14 * s)))
        self._hero(page, "Fixes typos and wrong-layout words as you type \u2014 100% on your computer.", True)

        self._section(page, "Status")
        card = self._card(page)
        _row, right, self._status_caption = self._setting_row(
            card, "Retype", "Pause or resume automatic corrections."
        )
        self._switch(right, self._on_enabled, self._enabled_switches)
        self._ov_status = self._label(right, "Active", "row")
        self._ov_status.pack(side="right", padx=(0, round(10 * s)))
        self._ov_dot = self._dot(right)
        self._ov_dot.pack(side="right", padx=(0, round(8 * s)))
        self._sep(card)
        _row, right, self._overview_caption = self._setting_row(card, "Corrections", "Words fixed since you installed Retype.")
        total = self._label(right, "0", "stat_inline")
        total.pack(side="right")
        self._total_labels.append(total)
        self._sep(card)
        _row, right, _ = self._setting_row(card, "Typo fixes", "Fixes small spelling slips like \u201cteh\u201d \u2192 \u201cthe\u201d without switching layout.")
        self._switch(right, self._on_typos, self._typo_switches)
        self._sep(card)
        _row, right, _ = self._setting_row(card, "Correction popups", "Show a card at the bottom of the screen whenever a word is fixed.")
        self._switch(right, self._on_toast, self._toast_switches)

        head = self._section(page, "Recent corrections")
        FlatButton(head, self, "View all", lambda: self.show_page("corrections")).widget.pack(side="right")
        FlatButton(head, self, "Preview popup", self._on_preview).widget.pack(side="right", padx=round(8 * s))
        self._recent_box = self._card(page, padx=14, pady=4)

    def _build_corrections(self, page: Any) -> None:
        s = self.s
        self._label(page, "Corrections", "page", anchor="w").pack(fill="x", pady=(0, round(14 * s)))
        stats = tk.Frame(page, bg=self.p["window_bg"])
        stats.pack(fill="x")
        self._stats: dict[str, Any] = {}
        for col, (key, caption) in enumerate(
            (("total", "All-time fixes"), ("session", "This session"), ("typos", "Typos fixed"), ("layout", "Layout switches"))
        ):
            stats.columnconfigure(col, weight=1, uniform="stat")
            card = tk.Frame(stats, bg=self.p["card_bg"], highlightthickness=1, highlightbackground=self.p["card_border"],
                            padx=round(16 * s), pady=round(14 * s))
            card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else round(6 * s), 0 if col == 3 else round(6 * s)))
            self._stats[key] = self._label(card, "0", "stat", anchor="w")
            self._stats[key].pack(fill="x")
            self._label(card, caption, "caption", fg="text_secondary", anchor="w").pack(fill="x")

        head = self._section(page, "Recent corrections")
        self._clear_btn = FlatButton(head, self, "Clear recent", self._on_clear)
        self._clear_btn.widget.pack(side="right")
        self._label(
            page,
            "Recent words stay in memory only and disappear when Retype restarts. Only the numeric counters are saved to disk.",
            "caption", fg="text_secondary", anchor="w", justify="left", wraplength=round(640 * s),
        ).pack(fill="x", pady=(0, round(8 * s)))
        self._history_box = self._card(page, padx=14, pady=4)

    def _build_settings(self, page: Any) -> None:
        s = self.s
        self._label(page, "Settings", "page", anchor="w").pack(fill="x")
        self._section(page, "Corrections")
        card = self._card(page)
        _r, right, _ = self._setting_row(card, "Automatic correction", "Apply layout switches and fixes while you type.")
        self._switch(right, self._on_enabled, self._enabled_switches)
        self._sep(card)
        _r, right, _ = self._setting_row(card, "Minor typo fixes", "Fix small spelling slips in the current layout.")
        self._switch(right, self._on_typos, self._typo_switches)
        self._sep(card)
        _r, right, _ = self._setting_row(card, "Correction popups", "Show the floating correction card at the bottom of the screen.")
        self._switch(right, self._on_toast, self._toast_switches)

        self._section(page, "Keyboard")
        card = self._card(page)
        _r, right, _ = self._setting_row(card, "Toggle key", "Double-tap this key to pause or resume Retype.")
        menu = HotkeyMenu(right, self, lambda i: self._on_hotkey("hotkey", "toggle_hotkey", i))
        menu.widget.pack(side="right")
        self._hotkey_menus["toggle_hotkey"] = menu
        self._sep(card)
        _r, right, _ = self._setting_row(card, "Report key", "Double-tap this key to save a local issue report.")
        menu = HotkeyMenu(right, self, lambda i: self._on_hotkey("report_hotkey", "report_hotkey", i))
        menu.widget.pack(side="right")
        self._hotkey_menus["report_hotkey"] = menu

        self._section(page, "Privacy")
        card = self._card(page, padx=16, pady=16)
        self._label(
            card,
            "Keystrokes never leave your computer. The words in Recent corrections are kept in memory only; "
            f"only the counters in {usage_state_path()} are written to disk.",
            "caption", fg="text_secondary", anchor="w", justify="left", wraplength=round(640 * s),
        ).pack(fill="x")

    def _build_about(self, page: Any) -> None:
        s = self.s
        self._label(page, "About", "page", anchor="w").pack(fill="x", pady=(0, round(14 * s)))
        self._hero(
            page,
            "Automatic keyboard layout switching and local typo correction, with a Cotabby-inspired "
            "dashboard on Linux, Windows and macOS.",
            False,
        )
        self._section(page, "Project")
        card = self._card(page, padx=16, pady=16)
        self._label(
            card,
            "A fork of uriva/retype. The interface follows the warm charcoal / warm paper palette, serif "
            "headings, soft cards and pill switches of our Cotabby app.",
            "caption", fg="text_secondary", anchor="w", justify="left", wraplength=round(640 * s),
        ).pack(fill="x")
        links = tk.Frame(card, bg=card["bg"])
        links.pack(fill="x", pady=(round(10 * s), 0))
        for text, url in (
            ("pupontech/retype", "https://github.com/pupontech/retype"),
            ("uriva/retype (upstream)", "https://github.com/uriva/retype"),
        ):
            link = self._label(links, text, "link", fg="accent", cursor="hand2")
            link.pack(side="left", padx=(0, round(16 * s)))
            link.bind("<Button-1>", lambda _e, u=url: webbrowser.open(u))

    # -- correction lists -------------------------------------------------

    def _fill(self, box: Any, events: list[dict], limit: int, compact: bool, empty: str) -> None:
        for child in box.winfo_children():
            child.destroy()
        s, p = self.s, self.p
        if not events:
            self._label(box, empty, "caption", fg="text_secondary", anchor="w", justify="left",
                        wraplength=round(620 * s)).pack(fill="x", pady=(round(10 * s), round(12 * s)))
            return
        for index, event in enumerate(events[:limit]):
            if index:
                self._sep(box)
            row = tk.Frame(box, bg=box["bg"])
            row.pack(fill="x", pady=round(10 * s))
            self._label(row, str(event.get("time") or ""), "corr_time", fg="text_secondary", width=8, anchor="w").pack(side="left")
            kind = str(event.get("kind") or "typo")
            bg, fg = kind_colors(kind, p)
            tk.Label(row, text=kind_label(kind), font=self.f["pill"], bg=bg, fg=fg,
                     padx=round(9 * s), pady=round(2 * s)).pack(side="left", padx=(round(4 * s), round(10 * s)))
            self._label(row, clip(event.get("from_text")), "corr_old", fg="text_secondary").pack(side="left")
            self._label(row, "\u2192", "corr_new", fg="accent").pack(side="left", padx=round(6 * s))
            self._label(row, clip(event.get("to_text")), "corr_new").pack(side="left")
            if not compact:
                self._label(row, clip(event.get("reason"), 34), "corr_reason", fg="text_secondary", anchor="e").pack(side="right")

    def _render_events(self, events: list[dict]) -> None:
        self._fill(
            self._recent_box, events, 5, True,
            "No corrections yet. Type \u201cteh \u201d or a wrong-layout word like \u201cakuo \u201d in any "
            "text field \u2014 each fix appears here the moment it happens.",
        )
        self._fill(
            self._history_box, events, 50, False,
            "No corrections in this session yet. Try typing \u201cteh \u201d or \u201cakuo \u201d in any text field.",
        )
        self._clear_btn.set_enabled(bool(events))

    # -- status -----------------------------------------------------------

    def _counters(self, total: int, session: int, typos: int, layout: int) -> None:
        for label in self._total_labels:
            label.configure(text=format_count(total))
        for key, value in (("total", total), ("session", session), ("typos", typos), ("layout", layout)):
            self._stats[key].configure(text=format_count(value))
        self._overview_caption.configure(
            text=f"Words fixed since you installed Retype \u00b7 {format_count(session)} this session."
        )

    def _online_visuals(self, online: bool, enabled: bool, layout: str) -> None:
        active = online and enabled
        self._set_dot(self._side_dot, active)
        self._set_dot(self._ov_dot, active)
        self._ov_status.configure(text="Active" if active else ("Paused" if online else "Offline"))
        if not online:
            self._side_status.configure(text="Service offline")
            self._side_note.configure(text="")
        else:
            suffix = f" \u00b7 {layout}" if layout else ""
            self._side_status.configure(text=f"{'Active' if enabled else 'Paused'}{suffix}")
            self._side_note.configure(text="100% local \u00b7 nothing uploads")

    def _sync_controls(self, status: dict) -> None:
        self._syncing = True
        try:
            toast = bool(status.get("correction_toast", self.config.correction_toast))
            self.config.correction_toast = toast
            for bucket, value in (
                (self._enabled_switches, bool(status.get("enabled", True))),
                (self._typo_switches, bool(status.get("minor_typo_correction", True))),
                (self._toast_switches, toast),
            ):
                for sw in bucket:
                    sw.set(value)
            ids = [hk for hk, _label in TOGGLE_HOTKEY_OPTIONS]
            for key, menu in self._hotkey_menus.items():
                hk = str(status.get(key) or "double_rshift")
                if hk in ids:
                    menu.set_index(ids.index(hk))
            hk_label = toggle_hotkey_label(str(status.get("toggle_hotkey") or "double_rshift"))
            self._status_caption.configure(
                text=f"Pause or resume automatic corrections. {hk_label} also toggles it."
                if status.get("toggle_hotkey") != "none" else "Pause or resume automatic corrections."
            )
        finally:
            self._syncing = False

    def _apply_status(self, status: Optional[dict]) -> None:
        now = time.monotonic()
        if status is None:
            saved = UsageState.load()
            self._counters(saved.correction_count, 0, saved.typo_count, saved.layout_count)
            self._online_visuals(False, False, "")
            if self._events_sig != "offline":
                self._events_sig = "offline"
                self._render_events([])
            self.status = None
            return
        self.status = status
        self._ever_online = True
        self._last_online = now
        events = [e for e in (status.get("recent_switches") or []) if isinstance(e, dict)]
        fresh = self.tracker.new_events(status)
        total = int(status.get("correction_count", status.get("switch_count", 0)) or 0)
        self._counters(
            total, int(status.get("switch_count", 0) or 0),
            int(status.get("typo_count", 0) or 0), int(status.get("layout_count", 0) or 0),
        )
        self._online_visuals(True, bool(status.get("enabled", True)), str(status.get("current_layout") or ""))
        self._sync_controls(status)
        sig = tuple(int(e.get("seq") or 0) for e in events)
        if sig != self._events_sig:
            self._events_sig = sig
            self._render_events(events)
        if fresh and self.config.correction_toast and self.toast is not None:
            self.toast.show(fresh[-1], total)

    # -- control callbacks ------------------------------------------------

    def _save(self, attr: str, value: Any) -> None:
        try:
            cfg = Config.load()
            setattr(cfg, attr, value)
            cfg.save()
        except Exception:
            pass

    def _command(self, command: str, attr: str, value: Any) -> None:
        if self.status is None:
            self._save(attr, value)
        self.worker.send(command)

    def _on_enabled(self, active: bool) -> None:
        if not self._syncing:
            for sw in self._enabled_switches:
                sw.set(active)
            self._command("resume" if active else "pause", "enabled", active)

    def _on_typos(self, active: bool) -> None:
        if not self._syncing:
            for sw in self._typo_switches:
                sw.set(active)
            self._command(f"typos {'on' if active else 'off'}", "minor_typo_correction", active)

    def _on_toast(self, active: bool) -> None:
        if not self._syncing:
            for sw in self._toast_switches:
                sw.set(active)
            self.config.correction_toast = bool(active)
            if not active and self.toast is not None:
                self.toast.hide()
            self._command(f"correction_toast {'on' if active else 'off'}", "correction_toast", active)

    def _on_hotkey(self, command: str, attr: str, index: int) -> None:
        if self._syncing or not (0 <= index < len(TOGGLE_HOTKEY_OPTIONS)):
            return
        hotkey = TOGGLE_HOTKEY_OPTIONS[index][0]
        self._hotkey_menus[attr].set_index(index)
        self._command(f"{command} {hotkey}", attr, hotkey)

    def _on_clear(self) -> None:
        self._events_sig = None
        self.worker.send("clear_recent")

    def _on_preview(self) -> None:
        total = int((self.status or {}).get("correction_count", 0) or 0)
        if self.toast is not None:
            self.toast.show({"kind": "typo", "from_text": "teh", "to_text": "the", "reason": "typo:swap"}, total)


def run_tk_ui(hidden: bool = False) -> int:
    if tk is None:
        print("Retype UI needs Tkinter, which this Python build does not include.", file=sys.stderr)
        return 1
    instance = SingleInstance()
    if not instance.acquire():
        if not hidden:
            instance.signal_existing()
        return 0
    if sys.platform == "win32":
        _Win32.set_dpi_aware()
        try:
            # Own taskbar identity, so the window gets Retype's icon instead of Python's.
            import ctypes

            ctypes.WinDLL("shell32").SetCurrentProcessExplicitAppUserModelID("me.uriv.retype.Ui")
        except Exception:
            pass
    root = tk.Tk(className="Retype")
    ui = RetypeTkUi(root, hidden=hidden, instance=instance)
    ui.start()
    root.mainloop()
    return 0
