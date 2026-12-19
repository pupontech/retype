"""GTK4 implementation of Retype's dashboard and live correction card.

Visual language mirrors Cotabby's warm charcoal/paper theme: sidebar navigation,
serif page titles, rounded cards, pill switches, orange accent, and a floating
correction card at the bottom of the screen when a word is fixed.
"""

from __future__ import annotations

import html
import os
import signal
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
gi.require_version("Pango", "1.0")
from gi.repository import Gdk, Gio, GLib, Gtk, Pango

try:
    gi.require_version("Gtk4LayerShell", "1.0")
    from gi.repository import Gtk4LayerShell
except (ValueError, ImportError):
    Gtk4LayerShell = None

from . import __version__
from .config import TOGGLE_HOTKEY_OPTIONS, Config, UsageState, toggle_hotkey_label
from .ipc import send_ipc
from .paths import bundle_root
from .ui_theme import build_css, format_count, kind_css_class, kind_label

APP_ID = "me.uriv.retype.Ui"
POLL_MS = 350
TOAST_MS = 2800

NAV_ITEMS = [
    ("overview", "Overview", "go-home-symbolic"),
    ("corrections", "Corrections", "view-list-symbolic"),
    ("settings", "Settings", "preferences-system-symbolic"),
    ("about", "About", "dialog-information-symbolic"),
]


# ---------------------------------------------------------------------------
# Widget helpers
# ---------------------------------------------------------------------------

def _esc(text: object) -> str:
    return html.escape(str(text), quote=False)


def _box(
    orientation: Gtk.Orientation = Gtk.Orientation.VERTICAL,
    spacing: int = 0,
    css_class: Optional[str] = None,
) -> Gtk.Box:
    box = Gtk.Box(orientation=orientation, spacing=spacing)
    if css_class:
        for cls in css_class.split():
            box.add_css_class(cls)
    return box


def _label(
    text: str = "",
    css_class: Optional[str] = None,
    *,
    xalign: float = 0.0,
    wrap: bool = False,
    hexpand: bool = False,
    halign: Optional[Gtk.Align] = None,
    valign: Gtk.Align = Gtk.Align.CENTER,
) -> Gtk.Label:
    label = Gtk.Label(label=text)
    label.set_xalign(xalign)
    if wrap:
        label.set_wrap(True)
    label.set_hexpand(hexpand)
    label.set_halign(halign if halign is not None else (Gtk.Align.FILL if hexpand else Gtk.Align.START))
    label.set_valign(valign)
    if css_class:
        for cls in css_class.split():
            label.add_css_class(cls)
    return label


def _dot() -> Gtk.Box:
    dot = Gtk.Box()
    dot.add_css_class("status-dot")
    dot.set_size_request(9, 9)
    dot.set_valign(Gtk.Align.CENTER)
    return dot


def _sep() -> Gtk.Separator:
    sep = Gtk.Separator(orientation=Gtk.Orientation.HORIZONTAL)
    sep.add_css_class("row-sep")
    return sep


def _logo_path(size: int = 128) -> Optional[str]:
    name = f"retype-{size}.png"
    fallback = "retype-128.png"
    for filename in (name, fallback):
        candidates = [
            Path(__file__).resolve().parent / "assets" / filename,
            bundle_root() / "retype" / "assets" / filename,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    return None


def _logo(size: int) -> Optional[Gtk.Widget]:
    path = _logo_path(size)
    if not path:
        return None
    picture = Gtk.Picture.new_for_filename(path)
    picture.set_size_request(size, size)
    picture.set_can_shrink(True)
    picture.set_content_fit(Gtk.ContentFit.CONTAIN)
    picture.set_halign(Gtk.Align.CENTER)
    picture.set_valign(Gtk.Align.CENTER)
    return picture


def _clear_box(box: Gtk.Box) -> None:
    child = box.get_first_child()
    while child is not None:
        next_child = child.get_next_sibling()
        box.remove(child)
        child = next_child


class ToggleSwitch(Gtk.Button):
    """Cotabby-style pill switch that never depends on the system GTK theme."""

    def __init__(self, active: bool, on_change: Optional[Callable[[bool], None]] = None) -> None:
        super().__init__()
        self.add_css_class("toggle")
        self.set_valign(Gtk.Align.CENTER)
        self.set_halign(Gtk.Align.END)
        self.set_cursor_from_name("pointer")
        self._active = bool(active)
        self._on_change = on_change

        track = _box(css_class="toggle-track")
        track.set_valign(Gtk.Align.CENTER)
        track.set_halign(Gtk.Align.CENTER)
        self._knob = _box(css_class="toggle-knob")
        self._knob.set_valign(Gtk.Align.CENTER)
        track.append(self._knob)
        self.set_child(track)
        self._apply()
        self.connect("clicked", self._clicked)

    def _apply(self) -> None:
        self._knob.set_halign(Gtk.Align.END if self._active else Gtk.Align.START)
        if self._active:
            self.add_css_class("on")
        else:
            self.remove_css_class("on")

    def get_active(self) -> bool:
        return self._active

    def set_active(self, active: bool) -> None:
        active = bool(active)
        if active != self._active:
            self._active = active
            self._apply()

    def _clicked(self, _button: Gtk.Button) -> None:
        self._active = not self._active
        self._apply()
        if self._on_change is not None:
            self._on_change(self._active)


class CorrectionCard(Gtk.Box):
    """Cotabby-style card showing one correction (old -> new) and the running total."""

    def __init__(self) -> None:
        super().__init__(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        self.add_css_class("toast-card")
        logo = _logo(34)
        if logo is not None:
            self.append(logo)

        text_col = _box(Gtk.Orientation.VERTICAL, 2)
        text_col.set_valign(Gtk.Align.CENTER)
        top_row = _box(Gtk.Orientation.HORIZONTAL, 8)
        self._kicker = _label("CORRECTED", "toast-kicker")
        self._pill = _label("Typo", "pill kind-typo")
        top_row.append(self._kicker)
        top_row.append(self._pill)
        text_col.append(top_row)

        change_row = _box(Gtk.Orientation.HORIZONTAL, 8)
        self._from = _label("", "toast-from")
        self._from.set_use_markup(True)
        self._arrow = _label("→", "toast-arrow")
        self._to = _label("", "toast-to")
        change_row.append(self._from)
        change_row.append(self._arrow)
        change_row.append(self._to)
        text_col.append(change_row)
        self.append(text_col)

        count_col = _box(Gtk.Orientation.VERTICAL, 0)
        count_col.set_valign(Gtk.Align.CENTER)
        count_col.set_margin_start(10)
        self._count = _label("0", "toast-count", xalign=1.0, halign=Gtk.Align.END)
        caption = _label("FIXED", "toast-count-caption", xalign=1.0, halign=Gtk.Align.END)
        count_col.append(self._count)
        count_col.append(caption)
        self.append(count_col)

    def update(self, event: dict, total: int) -> None:
        kind = str(event.get("kind") or "typo")
        self._pill.set_css_classes(["pill", kind_css_class(kind)])
        self._pill.set_label(kind_label(kind))
        old = str(event.get("from_text") or "")
        new = str(event.get("to_text") or "")
        self._from.set_markup(f"<s>{_esc(old)}</s>")
        self._to.set_label(new)
        self._count.set_label(format_count(total))


class ToastOverlay:
    """Shows each correction on screen.

    On compositors with wlr-layer-shell (Hyprland, sway, KDE, ...) this is a
    bottom-center floating card. GNOME Wayland does not implement layer-shell,
    so there we hand off to a transient desktop notification instead of opening
    a regular window that would steal keyboard focus while typing.
    """

    def __init__(self) -> None:
        self._card = CorrectionCard()
        self._window: Optional[Gtk.Window] = None
        self._timer_id = 0
        self._notif_id = 0
        self._layer_shell = False
        display = Gdk.Display.get_default()
        on_wayland = display is not None and type(display).__name__ == "WaylandDisplay"
        if on_wayland and Gtk4LayerShell is not None and Gtk4LayerShell.is_supported():
            try:
                window = Gtk.Window()
                window.add_css_class("toast-window")
                window.set_title("Retype correction")
                window.set_decorated(False)
                window.set_resizable(False)
                Gtk4LayerShell.init_for_window(window)
                Gtk4LayerShell.set_namespace(window, "retype-correction-toast")
                Gtk4LayerShell.set_layer(window, Gtk4LayerShell.Layer.OVERLAY)
                Gtk4LayerShell.set_anchor(window, Gtk4LayerShell.Edge.BOTTOM, True)
                Gtk4LayerShell.set_margin(window, Gtk4LayerShell.Edge.BOTTOM, 72)
                Gtk4LayerShell.set_keyboard_mode(window, Gtk4LayerShell.KeyboardMode.NONE)
                Gtk4LayerShell.set_exclusive_zone(window, -1)
                window.set_child(self._card)
                self._window = window
                self._layer_shell = True
            except Exception:
                self._window = None
                self._layer_shell = False

    def show(self, event: dict, total: int) -> None:
        self._card.update(event, total)
        if self._layer_shell and self._window is not None:
            self._window.present()
            if self._timer_id:
                GLib.source_remove(self._timer_id)
            self._timer_id = GLib.timeout_add(TOAST_MS, self._hide)
            return
        self._notify_desktop(event, total)

    def hide_now(self) -> None:
        if self._timer_id:
            GLib.source_remove(self._timer_id)
            self._timer_id = 0
        if self._window is not None:
            self._window.set_visible(False)

    def _hide(self) -> bool:
        self._timer_id = 0
        if self._window is not None:
            self._window.set_visible(False)
        return False

    def _notify_desktop(self, event: dict, total: int) -> None:
        try:
            bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            if bus is None:
                return
            old = str(event.get("from_text") or "")
            new = str(event.get("to_text") or "")
            kind = kind_label(str(event.get("kind") or "typo"))
            summary = f"Corrected {old} → {new}"
            body = f"{kind} · {format_count(total)} corrections so far"
            hints = {
                "transient": GLib.Variant("b", True),
                "desktop-entry": GLib.Variant("s", "retype"),
            }
            params = GLib.Variant(
                "(susssasa{sv}i)",
                (
                    "Retype",
                    int(self._notif_id),
                    "retype",
                    summary,
                    body,
                    [],
                    hints,
                    TOAST_MS,
                ),
            )
            res = bus.call_sync(
                "org.freedesktop.Notifications",
                "/org/freedesktop/Notifications",
                "org.freedesktop.Notifications",
                "Notify",
                params,
                GLib.VariantType.new("(u)"),
                Gio.DBusCallFlags.NONE,
                600,
                None,
            )
            self._notif_id = int(res.unpack()[0])
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------------------------

class RetypeUi:
    def __init__(self, app: Gtk.Application, persistent: bool = False) -> None:
        self.app = app
        self.persistent = persistent
        self.config = Config.load()
        self._provider = Gtk.CssProvider()
        self._settings: Optional[Gio.Settings] = None
        self._window: Optional[Gtk.ApplicationWindow] = None
        self._toast: Optional[ToastOverlay] = None
        self._stack: Optional[Gtk.Stack] = None
        self._nav_buttons: dict[str, Gtk.Button] = {}
        self._poll_id = 0
        self._last_pid: Optional[Any] = None
        self._last_seq = 0
        self._last_events_sig: Any = None
        self._status: Optional[dict] = None
        self._online = False
        self._syncing = False

        self._enabled_switches: list[ToggleSwitch] = []
        self._typo_switches: list[ToggleSwitch] = []
        self._toast_switches: list[ToggleSwitch] = []
        self._hotkey_dropdown: Optional[Gtk.DropDown] = None
        self._report_dropdown: Optional[Gtk.DropDown] = None
        self._clear_button: Optional[Gtk.Button] = None

        self._side_dot: Optional[Gtk.Box] = None
        self._side_status: Optional[Gtk.Label] = None
        self._side_count: Optional[Gtk.Label] = None
        self._ov_dot: Optional[Gtk.Box] = None
        self._ov_status: Optional[Gtk.Label] = None
        self._total_labels: list[Gtk.Label] = []
        self._session_labels: list[Gtk.Label] = []
        self._stat_total: Optional[Gtk.Label] = None
        self._stat_session: Optional[Gtk.Label] = None
        self._stat_typos: Optional[Gtk.Label] = None
        self._stat_layout: Optional[Gtk.Label] = None
        self._overview_caption: Optional[Gtk.Label] = None
        self._recent_box: Optional[Gtk.Box] = None
        self._history_box: Optional[Gtk.Box] = None
        self._history_caption: Optional[Gtk.Label] = None
        self._banner_revealer: Optional[Gtk.Revealer] = None
        self._banner_card: Optional[CorrectionCard] = None
        self._banner_timer = 0

    # -- setup ------------------------------------------------------------

    def build(self) -> None:
        self._provider.load_from_string(build_css(self._detect_dark()))
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.add_provider_for_display(
                display, self._provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
            )
        self._watch_theme()

        window = Gtk.ApplicationWindow(application=self.app)
        window.set_title("Retype")
        window.add_css_class("main-window")
        window.set_default_size(980, 700)
        window.set_size_request(800, 560)
        window.connect("close-request", self._on_close_request)
        self._window = window

        root = _box(Gtk.Orientation.HORIZONTAL, 0)
        root.append(self._build_sidebar())

        stack = Gtk.Stack()
        stack.set_hexpand(True)
        stack.set_vexpand(True)
        self._stack = stack
        builders = {
            "overview": self._build_overview_page,
            "corrections": self._build_corrections_page,
            "settings": self._build_settings_page,
            "about": self._build_about_page,
        }
        for key, _title, _icon in NAV_ITEMS:
            stack.add_named(builders[key](), key)

        content = Gtk.Overlay()
        content.set_hexpand(True)
        content.set_vexpand(True)
        content.set_child(stack)
        revealer = Gtk.Revealer()
        revealer.set_transition_type(Gtk.RevealerTransitionType.SLIDE_DOWN)
        revealer.set_transition_duration(160)
        revealer.set_halign(Gtk.Align.CENTER)
        revealer.set_valign(Gtk.Align.START)
        revealer.set_margin_top(14)
        revealer.set_can_target(False)
        self._banner_card = CorrectionCard()
        revealer.set_child(self._banner_card)
        content.add_overlay(revealer)
        self._banner_revealer = revealer
        root.append(content)
        window.set_child(root)

        self._toast = ToastOverlay()
        self._show_page("overview")
        self._apply_status(None)
        self._poll_id = GLib.timeout_add(POLL_MS, self._tick)
        self._refresh_status()

    def _detect_dark(self) -> bool:
        override = os.environ.get("RETYPE_UI_THEME", "").strip().lower()
        if override in ("dark", "light"):
            return override == "dark"
        try:
            settings = Gio.Settings.new("org.gnome.desktop.interface")
            scheme = settings.get_string("color-scheme")
            if scheme == "prefer-dark":
                return True
            if scheme == "prefer-light":
                return False
            theme = settings.get_string("gtk-theme") or ""
            if "dark" in theme.lower():
                return True
            if theme:
                return False
        except Exception:
            pass
        try:
            gtk_settings = Gtk.Settings.get_default()
            if gtk_settings is not None:
                return bool(gtk_settings.get_property("gtk-application-prefer-dark-theme"))
        except Exception:
            pass
        return True

    def _watch_theme(self) -> None:
        try:
            settings = Gio.Settings.new("org.gnome.desktop.interface")
            self._settings = settings
            settings.connect("changed::color-scheme", self._on_theme_changed)
            settings.connect("changed::gtk-theme", self._on_theme_changed)
        except Exception:
            self._settings = None

    def _on_theme_changed(self, *_args: Any) -> None:
        self._provider.load_from_string(build_css(self._detect_dark()))

    def _on_close_request(self, _window: Gtk.Window) -> bool:
        if self.persistent:
            self._window.set_visible(False)
            return True
        return False

    def show(self) -> None:
        if self._window is not None:
            self._window.present()

    # -- sidebar ----------------------------------------------------------

    def _build_sidebar(self) -> Gtk.Box:
        side = _box(css_class="sidebar")
        side.set_size_request(218, -1)

        brand = _box(Gtk.Orientation.HORIZONTAL, 10, "sidebar-brand")
        logo = _logo(30)
        if logo is not None:
            brand.append(logo)
        brand_text = _box(Gtk.Orientation.VERTICAL, 0)
        brand_text.append(_label("Retype", "brand-title"))
        brand_text.append(_label(f"Version {__version__}", "tiny"))
        brand.append(brand_text)
        side.append(brand)

        for key, title, icon_name in NAV_ITEMS:
            button = Gtk.Button()
            button.add_css_class("nav-item")
            button.set_cursor_from_name("pointer")
            row = _box(Gtk.Orientation.HORIZONTAL, 10)
            icon = Gtk.Image.new_from_icon_name(icon_name)
            icon.set_pixel_size(16)
            icon.add_css_class("nav-icon")
            row.append(icon)
            row.append(_label(title, "nav-label", hexpand=True))
            button.set_child(row)
            button.connect("clicked", lambda _b, k=key: self._show_page(k))
            side.append(button)
            self._nav_buttons[key] = button

        spacer = Gtk.Box()
        spacer.set_vexpand(True)
        side.append(spacer)

        footer = _box(Gtk.Orientation.VERTICAL, 3, "sidebar-status")
        row = _box(Gtk.Orientation.HORIZONTAL, 8)
        self._side_dot = _dot()
        self._side_status = _label("Connecting…", "row-label")
        row.append(self._side_dot)
        row.append(self._side_status)
        footer.append(row)
        self._side_count = _label("", "tiny")
        footer.append(self._side_count)
        side.append(footer)
        return side

    def _show_page(self, key: str) -> None:
        if self._stack is not None:
            self._stack.set_visible_child_name(key)
        for nav_key, button in self._nav_buttons.items():
            if nav_key == key:
                button.add_css_class("selected")
            else:
                button.remove_css_class("selected")

    # -- page builders ----------------------------------------------------

    def _new_page(self) -> tuple[Gtk.ScrolledWindow, Gtk.Box]:
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.set_hexpand(True)
        scroller.set_vexpand(True)
        page = _box()
        page.set_margin_top(26)
        page.set_margin_bottom(28)
        page.set_margin_start(28)
        page.set_margin_end(28)
        scroller.set_child(page)
        return scroller, page

    def _section_header(self, title: str, *buttons: Gtk.Button) -> Gtk.Box:
        header = _box(Gtk.Orientation.HORIZONTAL, 8)
        header.set_margin_top(20)
        header.set_margin_bottom(8)
        header.append(_label(title, "section-title", hexpand=True))
        for button in buttons:
            header.append(button)
        return header

    def _button(self, text: str, on_click: Callable[[], None], accent: bool = False) -> Gtk.Button:
        button = Gtk.Button(label=text)
        button.add_css_class("btn")
        if accent:
            button.add_css_class("accent")
        button.set_valign(Gtk.Align.CENTER)
        button.set_cursor_from_name("pointer")
        button.connect("clicked", lambda _b: on_click())
        return button

    def _setting_row(
        self, title: str, caption: str, control: Optional[Gtk.Widget]
    ) -> tuple[Gtk.Box, Optional[Gtk.Label]]:
        row = _box(Gtk.Orientation.HORIZONTAL, 16, "row")
        text_col = _box(Gtk.Orientation.VERTICAL, 2)
        text_col.set_hexpand(True)
        text_col.set_valign(Gtk.Align.CENTER)
        text_col.append(_label(title, "row-label"))
        caption_label = None
        if caption:
            caption_label = _label(caption, "caption", wrap=True)
            text_col.append(caption_label)
        row.append(text_col)
        if control is not None:
            control.set_valign(Gtk.Align.CENTER)
            row.append(control)
        return row, caption_label

    def _make_switch(self, active: bool, on_change: Callable[[bool], None], bucket: list[ToggleSwitch]) -> ToggleSwitch:
        switch = ToggleSwitch(active, on_change)
        bucket.append(switch)
        return switch

    def _build_overview_page(self) -> Gtk.ScrolledWindow:
        scroller, page = self._new_page()
        page.append(_label("Overview", "page-title"))
        page.set_spacing(0)

        gap = Gtk.Box()
        gap.set_size_request(-1, 14)
        page.append(gap)

        hero = _box(Gtk.Orientation.HORIZONTAL, 14, "card hero")
        logo = _logo(52)
        if logo is not None:
            hero.append(logo)
        hero_text = _box(Gtk.Orientation.VERTICAL, 3)
        hero_text.set_hexpand(True)
        title_row = _box(Gtk.Orientation.HORIZONTAL, 8)
        title_row.append(_label("Retype", "hero-title"))
        version_label = _label(f"Version {__version__}", "caption")
        version_label.set_valign(Gtk.Align.BASELINE)
        title_row.append(version_label)
        hero_text.append(title_row)
        hero_text.append(
            _label(
                "Fixes typos and wrong-layout words as you type — 100% on your computer.",
                "caption",
                wrap=True,
            )
        )
        hero.append(hero_text)
        hero.append(_label("Local only", "pill local"))
        page.append(hero)

        page.append(self._section_header("Status"))
        card = _box(css_class="card")

        status_control = _box(Gtk.Orientation.HORIZONTAL, 10)
        self._ov_dot = _dot()
        self._ov_status = _label("Active", "row-label")
        status_control.append(self._ov_dot)
        status_control.append(self._ov_status)
        status_control.append(
            self._make_switch(True, self._on_enabled_toggled, self._enabled_switches)
        )
        row, _ = self._setting_row(
            "Retype",
            "Pause or resume automatic corrections. Double-tap Right Shift also toggles it.",
            status_control,
        )
        card.append(row)
        card.append(_sep())

        total_col = _box(Gtk.Orientation.VERTICAL, 0)
        total_label = _label("0", "stat-number-inline", xalign=1.0, halign=Gtk.Align.END)
        self._total_labels.append(total_label)
        total_col.append(total_label)
        row, caption = self._setting_row(
            "Corrections",
            "Words fixed since you installed Retype.",
            total_col,
        )
        self._overview_caption = caption
        card.append(row)
        card.append(_sep())

        row, _ = self._setting_row(
            "Typo fixes",
            "Fixes small spelling slips like “teh” → “the” without switching layout.",
            self._make_switch(True, self._on_typos_toggled, self._typo_switches),
        )
        card.append(row)
        card.append(_sep())

        row, _ = self._setting_row(
            "Correction popups",
            "Show a card at the bottom of the screen whenever a word is fixed.",
            self._make_switch(True, self._on_toast_toggled, self._toast_switches),
        )
        card.append(row)
        page.append(card)

        preview_btn = self._button("Preview popup", self._on_preview)
        view_all_btn = self._button("View all", lambda: self._show_page("corrections"))
        page.append(self._section_header("Recent corrections", preview_btn, view_all_btn))
        recent_card = _box(css_class="card tight")
        self._recent_box = _box()
        recent_card.append(self._recent_box)
        page.append(recent_card)
        return scroller

    def _stat_card(self, caption: str) -> tuple[Gtk.Box, Gtk.Label]:
        card = _box(Gtk.Orientation.VERTICAL, 2, "card plain")
        card.set_hexpand(True)
        value = _label("0", "stat-number")
        card.append(value)
        card.append(_label(caption, "caption"))
        return card, value

    def _build_corrections_page(self) -> Gtk.ScrolledWindow:
        scroller, page = self._new_page()
        page.append(_label("Corrections", "page-title"))
        gap = Gtk.Box()
        gap.set_size_request(-1, 14)
        page.append(gap)

        stats = _box(Gtk.Orientation.HORIZONTAL, 12)
        card_total, self._stat_total = self._stat_card("All-time fixes")
        card_session, self._stat_session = self._stat_card("This session")
        card_typos, self._stat_typos = self._stat_card("Typos fixed")
        card_layout, self._stat_layout = self._stat_card("Layout switches")
        for card in (card_total, card_session, card_typos, card_layout):
            stats.append(card)
        page.append(stats)

        self._clear_button = self._button("Clear recent", self._on_clear_recent)
        page.append(self._section_header("Recent corrections", self._clear_button))
        self._history_caption = _label(
            "Recent words stay in memory only and disappear when Retype restarts. "
            "Only the numeric counters are saved to disk.",
            "caption",
            wrap=True,
        )
        self._history_caption.set_margin_bottom(8)
        page.append(self._history_caption)

        history_card = _box(css_class="card tight")
        self._history_box = _box()
        history_card.append(self._history_box)
        page.append(history_card)
        return scroller

    def _build_hotkey_dropdown(self, on_select: Callable[[int], None]) -> Gtk.DropDown:
        labels = [label for _id, label in TOGGLE_HOTKEY_OPTIONS]
        dropdown = Gtk.DropDown.new_from_strings(labels)
        dropdown.set_valign(Gtk.Align.CENTER)
        dropdown.set_size_request(200, -1)
        dropdown.connect(
            "notify::selected",
            lambda dd, _pspec: on_select(int(dd.get_selected())),
        )
        return dropdown

    def _build_settings_page(self) -> Gtk.ScrolledWindow:
        scroller, page = self._new_page()
        page.append(_label("Settings", "page-title"))

        page.append(self._section_header("Corrections"))
        card = _box(css_class="card")
        row, _ = self._setting_row(
            "Automatic correction",
            "Apply layout switches and fixes while you type.",
            self._make_switch(True, self._on_enabled_toggled, self._enabled_switches),
        )
        card.append(row)
        card.append(_sep())
        row, _ = self._setting_row(
            "Minor typo fixes",
            "Fix small spelling slips in the current layout.",
            self._make_switch(True, self._on_typos_toggled, self._typo_switches),
        )
        card.append(row)
        card.append(_sep())
        row, _ = self._setting_row(
            "Correction popups",
            "Show the floating correction card at the bottom of the screen.",
            self._make_switch(True, self._on_toast_toggled, self._toast_switches),
        )
        card.append(row)
        page.append(card)

        page.append(self._section_header("Keyboard"))
        card = _box(css_class="card")
        self._hotkey_dropdown = self._build_hotkey_dropdown(
            lambda index: self._on_hotkey_selected("hotkey", "toggle_hotkey", index)
        )
        row, _ = self._setting_row(
            "Toggle key",
            "Double-tap this key to pause or resume Retype.",
            self._hotkey_dropdown,
        )
        card.append(row)
        card.append(_sep())
        self._report_dropdown = self._build_hotkey_dropdown(
            lambda index: self._on_hotkey_selected("report_hotkey", "report_hotkey", index)
        )
        row, _ = self._setting_row(
            "Report key",
            "Double-tap this key to save a local issue report.",
            self._report_dropdown,
        )
        card.append(row)
        page.append(card)

        page.append(self._section_header("Privacy"))
        card = _box(css_class="card plain")
        card.append(
            _label(
                "Keystrokes never leave your computer. The words in Recent corrections are kept "
                "in memory only; only the counters in ~/.config/retype/state.json are written to disk.",
                "caption",
                wrap=True,
            )
        )
        page.append(card)
        return scroller

    def _build_about_page(self) -> Gtk.ScrolledWindow:
        scroller, page = self._new_page()
        page.append(_label("About", "page-title"))
        gap = Gtk.Box()
        gap.set_size_request(-1, 14)
        page.append(gap)

        hero = _box(Gtk.Orientation.HORIZONTAL, 14, "card hero")
        logo = _logo(52)
        if logo is not None:
            hero.append(logo)
        text_col = _box(Gtk.Orientation.VERTICAL, 3)
        text_col.set_hexpand(True)
        text_col.append(_label("Retype", "hero-title"))
        text_col.append(_label(f"Version {__version__}", "caption"))
        text_col.append(
            _label(
                "Automatic keyboard layout switching and local typo correction, with a "
                "Cotabby-inspired dashboard and Fedora packaging.",
                "caption",
                wrap=True,
            )
        )
        hero.append(text_col)
        page.append(hero)

        page.append(self._section_header("Project"))
        card = _box(Gtk.Orientation.VERTICAL, 10, "card plain")
        card.append(
            _label(
                "A fork of uriva/retype. The interface follows the warm charcoal / warm paper "
                "palette, serif headings, soft cards and pill switches of our Cotabby app.",
                "caption",
                wrap=True,
            )
        )
        links = _box(Gtk.Orientation.HORIZONTAL, 16)
        fork_link = Gtk.LinkButton(
            uri="https://github.com/pupontech/retype", label="pupontech/retype"
        )
        fork_link.add_css_class("link-button")
        upstream_link = Gtk.LinkButton(
            uri="https://github.com/uriva/retype", label="uriva/retype (upstream)"
        )
        upstream_link.add_css_class("link-button")
        links.append(fork_link)
        links.append(upstream_link)
        card.append(links)
        page.append(card)
        return scroller

    # -- correction rows --------------------------------------------------

    def _correction_row(self, event: dict, compact: bool = False) -> Gtk.Box:
        row = _box(Gtk.Orientation.HORIZONTAL, 10, "row")
        time_label = _label(str(event.get("time") or ""), "corr-time")
        time_label.set_size_request(64, -1)
        row.append(time_label)
        kind = str(event.get("kind") or "typo")
        row.append(_label(kind_label(kind), f"pill {kind_css_class(kind)}"))

        words = _box(Gtk.Orientation.HORIZONTAL, 6)
        words.set_hexpand(True)
        old = _label("", "corr-old")
        old.set_use_markup(True)
        old.set_markup(f"<s>{_esc(event.get('from_text') or '')}</s>")
        old.set_ellipsize(Pango.EllipsizeMode.END)
        arrow = _label("→", "corr-arrow")
        new = _label(str(event.get("to_text") or ""), "corr-new")
        new.set_ellipsize(Pango.EllipsizeMode.END)
        words.append(old)
        words.append(arrow)
        words.append(new)
        row.append(words)

        if not compact:
            reason = _label(
                str(event.get("reason") or ""),
                "corr-reason",
                xalign=1.0,
                halign=Gtk.Align.END,
            )
            reason.set_ellipsize(Pango.EllipsizeMode.END)
            reason.set_size_request(180, -1)
            row.append(reason)
        return row

    def _fill_correction_list(
        self, box: Optional[Gtk.Box], events: list[dict], *, limit: int, compact: bool, empty_text: str
    ) -> None:
        if box is None:
            return
        _clear_box(box)
        if not events:
            box.append(_label(empty_text, "empty-state", wrap=True))
            return
        for index, event in enumerate(events[:limit]):
            if index:
                box.append(_sep())
            box.append(self._correction_row(event, compact=compact))

    # -- polling & state --------------------------------------------------

    def _tick(self) -> bool:
        self._refresh_status()
        return True

    def _refresh_status(self) -> None:
        status = send_ipc("status", timeout=0.6)
        self._apply_status(status)

    def _save_config_value(self, attr: str, value: Any) -> None:
        try:
            cfg = Config.load()
            setattr(cfg, attr, value)
            cfg.save()
        except Exception:
            pass

    def _set_online_visuals(self, online: bool, enabled: bool, layout: str) -> None:
        if self._side_dot is not None:
            if online and enabled:
                self._side_dot.remove_css_class("off")
            else:
                self._side_dot.add_css_class("off")
        if self._ov_dot is not None:
            if online and enabled:
                self._ov_dot.remove_css_class("off")
            else:
                self._ov_dot.add_css_class("off")
        if self._ov_status is not None:
            self._ov_status.set_label("Active" if online and enabled else ("Paused" if online else "Offline"))
        if self._side_status is not None:
            if not online:
                self._side_status.set_label("Service offline")
            else:
                suffix = f" · {layout}" if layout else ""
                self._side_status.set_label(f"{'Active' if enabled else 'Paused'}{suffix}")
        if self._side_count is not None:
            self._side_count.set_label("" if not online else "100% local · nothing uploads")

    def _update_counters(self, total: int, session: int, typos: int, layout: int) -> None:
        for label in self._total_labels:
            label.set_label(format_count(total))
        for label in self._session_labels:
            label.set_label(format_count(session))
        if self._stat_total is not None:
            self._stat_total.set_label(format_count(total))
        if self._stat_session is not None:
            self._stat_session.set_label(format_count(session))
        if self._stat_typos is not None:
            self._stat_typos.set_label(format_count(typos))
        if self._stat_layout is not None:
            self._stat_layout.set_label(format_count(layout))
        if self._overview_caption is not None:
            self._overview_caption.set_label(
                f"Words fixed since you installed Retype · {format_count(session)} this session."
            )

    def _sync_controls(self, status: Optional[dict]) -> None:
        self._syncing = True
        try:
            if status is None:
                return
            enabled = bool(status.get("enabled", True))
            typos = bool(status.get("minor_typo_correction", True))
            toast = bool(status.get("correction_toast", self.config.correction_toast))
            self.config.correction_toast = toast
            for switch in self._enabled_switches:
                switch.set_active(enabled)
            for switch in self._typo_switches:
                switch.set_active(typos)
            for switch in self._toast_switches:
                switch.set_active(toast)

            ids = [hk_id for hk_id, _label_text in TOGGLE_HOTKEY_OPTIONS]
            for dropdown, key in (
                (self._hotkey_dropdown, "toggle_hotkey"),
                (self._report_dropdown, "report_hotkey"),
            ):
                if dropdown is None:
                    continue
                hotkey = str(status.get(key) or "double_rshift")
                if hotkey in ids:
                    index = ids.index(hotkey)
                    if dropdown.get_selected() != index:
                        dropdown.set_selected(index)
        finally:
            self._syncing = False

    def _apply_status(self, status: Optional[dict]) -> None:
        if status is None:
            self._online = False
            saved = UsageState.load()
            self._update_counters(saved.correction_count, 0, saved.typo_count, saved.layout_count)
            self._set_online_visuals(False, False, "")
            if self._last_events_sig != "offline":
                self._last_events_sig = "offline"
                self._render_events([])
            self._status = None
            return

        self._status = status
        self._online = True
        pid = status.get("pid")
        events = [e for e in (status.get("recent_switches") or []) if isinstance(e, dict)]
        max_seq = max((int(e.get("seq") or 0) for e in events), default=0)
        new_events: list[dict] = []
        if self._last_pid != pid:
            self._last_pid = pid
            self._last_seq = max_seq
        else:
            new_events = sorted(
                (e for e in events if int(e.get("seq") or 0) > self._last_seq),
                key=lambda e: int(e.get("seq") or 0),
            )
            if new_events:
                self._last_seq = max(int(e.get("seq") or 0) for e in new_events)

        total = int(status.get("correction_count", status.get("switch_count", 0)) or 0)
        session = int(status.get("switch_count", 0) or 0)
        typos = int(status.get("typo_count", 0) or 0)
        layout_count = int(status.get("layout_count", 0) or 0)
        self._update_counters(total, session, typos, layout_count)

        enabled = bool(status.get("enabled", True))
        self._set_online_visuals(True, enabled, str(status.get("current_layout") or ""))
        self._sync_controls(status)

        signature = tuple(int(e.get("seq") or 0) for e in events)
        if signature != self._last_events_sig:
            self._last_events_sig = signature
            self._render_events(events)

        if new_events and self.config.correction_toast:
            latest = max(new_events, key=lambda e: int(e.get("seq") or 0))
            self._show_banner(latest, total)
            if self._toast is not None:
                self._toast.show(latest, total)

    def _show_banner(self, event: dict, total: int) -> None:
        if self._banner_card is None or self._banner_revealer is None:
            return
        self._banner_card.update(event, total)
        self._banner_revealer.set_reveal_child(True)
        if self._banner_timer:
            GLib.source_remove(self._banner_timer)
        self._banner_timer = GLib.timeout_add(2600, self._hide_banner)

    def _hide_banner(self) -> bool:
        self._banner_timer = 0
        if self._banner_revealer is not None:
            self._banner_revealer.set_reveal_child(False)
        return False

    def _render_events(self, events: list[dict]) -> None:
        self._fill_correction_list(
            self._recent_box,
            events,
            limit=5,
            compact=True,
            empty_text=(
                "No corrections yet. Type “teh ” or a wrong-layout word like “akuo ” in any "
                "text field — each fix appears here the moment it happens."
            ),
        )
        self._fill_correction_list(
            self._history_box,
            events,
            limit=50,
            compact=False,
            empty_text=(
                "No corrections in this session yet. Try typing “teh ” or “akuo ” in any text field."
            ),
        )
        if self._clear_button is not None:
            self._clear_button.set_sensitive(bool(events))

    # -- control callbacks ------------------------------------------------

    def _on_enabled_toggled(self, active: bool) -> None:
        if self._syncing:
            return
        status = send_ipc("resume" if active else "pause", timeout=0.8)
        if status is None:
            self._save_config_value("enabled", active)
        self._refresh_status()

    def _on_typos_toggled(self, active: bool) -> None:
        if self._syncing:
            return
        status = send_ipc(f"typos {'on' if active else 'off'}", timeout=0.8)
        if status is None:
            self._save_config_value("minor_typo_correction", active)
        self._refresh_status()

    def _on_toast_toggled(self, active: bool) -> None:
        if self._syncing:
            return
        self.config.correction_toast = bool(active)
        status = send_ipc(f"correction_toast {'on' if active else 'off'}", timeout=0.8)
        if status is None:
            self._save_config_value("correction_toast", active)
        if not active and self._toast is not None:
            self._toast.hide_now()
        self._refresh_status()

    def _on_hotkey_selected(self, command: str, config_attr: str, index: int) -> None:
        if self._syncing or not (0 <= index < len(TOGGLE_HOTKEY_OPTIONS)):
            return
        hotkey_id = TOGGLE_HOTKEY_OPTIONS[index][0]
        status = send_ipc(f"{command} {hotkey_id}", timeout=0.8)
        if status is None:
            self._save_config_value(config_attr, hotkey_id)
        self._refresh_status()

    def _on_clear_recent(self) -> None:
        send_ipc("clear_recent", timeout=0.8)
        self._last_events_sig = None
        self._refresh_status()

    def _on_preview(self) -> None:
        total = 0
        if self._status is not None:
            total = int(self._status.get("correction_count", 0) or 0)
        sample = {
            "kind": "typo",
            "from_text": "teh",
            "to_text": "the",
            "reason": "typo:swap",
        }
        self._show_banner(sample, total)
        if self._toast is not None:
            self._toast.show(sample, total)


class RetypeApplication(Gtk.Application):
    def __init__(self, hidden: bool) -> None:
        super().__init__(application_id=APP_ID, flags=Gio.ApplicationFlags.DEFAULT_FLAGS)
        self._hidden = hidden
        self._ui: Optional[RetypeUi] = None
        self.connect("activate", self._on_activate)

    def _on_activate(self, _app: Gtk.Application) -> None:
        if self._ui is None:
            self._ui = RetypeUi(self, persistent=self._hidden)
            self._ui.build()
            if self._hidden:
                self.hold()
                for sig in (signal.SIGTERM, signal.SIGINT):
                    try:
                        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, sig, self._on_signal)
                    except Exception:
                        pass
                return
            self._ui.show()
        else:
            self._ui.show()

    def _on_signal(self) -> bool:
        self.quit()
        return False


def run_gtk_ui(hidden: bool = False) -> int:
    app = RetypeApplication(hidden=hidden)
    return int(app.run([sys.argv[0]]))
