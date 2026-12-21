"""Tests for correction counts/events, the UI helpers and theme, and tray entry points."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from retype import ui
from retype.config import Config, UsageState
from retype.daemon import RetypeDaemon
from retype.ipc import send_ipc
from retype.tray import (
    LinuxStatusNotifierTray,
    TrayController,
    _ID_OPEN_DASHBOARD,
    _render_icon_rgba,
    tray_last_fix_label,
    tray_status_label,
    tray_tooltip_text,
)
from retype.ui_theme import (
    DARK_PALETTE,
    LIGHT_PALETTE,
    build_css,
    format_count,
    kind_css_class,
    kind_label,
    palette,
)


class _FakeLayoutManager:
    def __init__(self) -> None:
        self.current = "us"
        self.sources = ["us", "il"]

    def get_current_layout(self) -> str:
        return self.current

    def get_sources(self) -> list[str]:
        return list(self.sources)

    def switch_to(self, layout: str, *_args, **_kwargs) -> bool:
        self.current = layout
        return True

    def preferred_switch_method(self) -> str:
        return "fake"


class _FakeMonitor:
    is_passthrough = True
    keyboards: list = []
    pointers: list = []
    permission_errors: list = []

    def poll(self, timeout: float = 0.0):
        return [], False

    def close(self) -> None:
        pass


class _FakeVirtualKeyboard:
    def close(self) -> None:
        pass


def _make_daemon(tmpdir: str) -> RetypeDaemon:
    return RetypeDaemon(
        Config(),
        layout_mgr=_FakeLayoutManager(),
        monitor=_FakeMonitor(),
        vkbd=_FakeVirtualKeyboard(),
        usage_state_path=Path(tmpdir) / "state.json",
    )


class TestUsageStateCounts(unittest.TestCase):
    def test_round_trip_and_backward_compatible_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "state.json"
            state = UsageState(
                correction_count=42,
                report_hint_shown=True,
                typo_count=30,
                layout_count=12,
            )
            state.save(path)
            loaded = UsageState.load(path)
            self.assertEqual(loaded, state)

            # Older state files only stored the total and hint flag.
            path.write_text('{"correction_count": 7, "report_hint_shown": false}', encoding="utf-8")
            legacy = UsageState.load(path)
            self.assertEqual(legacy.correction_count, 7)
            self.assertEqual(legacy.typo_count, 0)
            self.assertEqual(legacy.layout_count, 0)
            self.assertFalse(legacy.report_hint_shown)


class TestCorrectionFeed(unittest.TestCase):
    def test_record_correction_tracks_total_categories_and_feed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            daemon = _make_daemon(tmpdir)
            daemon._record_correction("typo", "us", "us", "teh", "the", "typo:swap")
            daemon._record_correction("layout", "us", "il", "akuo", "שלום", "layout")
            daemon._record_correction("shortcut", "il", "us", "shortcut+א", "shortcut+a", "shortcut")
            daemon._record_correction("spacing", "us", "us", "  ", " ", "typo:double-space")

            self.assertEqual(daemon._usage_state.correction_count, 4)
            self.assertEqual(daemon._usage_state.typo_count, 2)
            self.assertEqual(daemon._usage_state.layout_count, 2)
            self.assertEqual(daemon._switch_count, 4)

            feed = list(daemon._recent_switches)
            self.assertEqual([e["seq"] for e in feed], [4, 3, 2, 1])
            newest = feed[0]
            self.assertEqual(newest["kind"], "spacing")
            self.assertEqual(newest["from_text"], "  ")
            self.assertEqual(newest["to_text"], " ")
            self.assertIn("timestamp", newest)

            status = daemon._dispatch_ipc("status")
            self.assertEqual(status["correction_count"], 4)
            self.assertEqual(status["typo_count"], 2)
            self.assertEqual(status["layout_count"], 2)
            self.assertEqual(len(status["recent_switches"]), 4)
            self.assertTrue(status["correction_toast"])

            cleared = daemon._dispatch_ipc("clear_recent")
            self.assertEqual(cleared["recent_switches"], [])
            self.assertEqual(cleared["correction_count"], 4)

            daemon._dispatch_ipc("correction_toast", "off")
            self.assertFalse(daemon.config.correction_toast)
            self.assertFalse(daemon._dispatch_ipc("status")["correction_toast"])
            daemon._dispatch_ipc("correction_toast", "on")
            self.assertTrue(daemon.config.correction_toast)

            daemon._flush_usage_state()
            persisted = UsageState.load(Path(tmpdir) / "state.json")
            self.assertEqual(persisted.correction_count, 4)
            self.assertEqual(persisted.typo_count, 2)
            self.assertEqual(persisted.layout_count, 2)

    def test_count_keeps_growing_past_report_hint_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            daemon = _make_daemon(tmpdir)
            daemon._notify = lambda *a, **k: None
            for _ in range(60):
                daemon._record_correction_count()
            self.assertEqual(daemon._usage_state.correction_count, 60)
            self.assertEqual(daemon._usage_state.typo_count, 60)
            self.assertTrue(daemon._usage_state.report_hint_shown)
            daemon._flush_usage_state()
            self.assertEqual(UsageState.load(Path(tmpdir) / "state.json").correction_count, 60)


class TestUiThemeAndHelpers(unittest.TestCase):
    def test_palettes_match_cotabby_tokens(self) -> None:
        self.assertEqual(DARK_PALETTE["window_bg"], "#252220")
        self.assertEqual(DARK_PALETTE["sidebar_bg"], "#1E1B19")
        self.assertEqual(DARK_PALETTE["card_bg"], "#2F2B28")
        self.assertEqual(DARK_PALETTE["card_border"], "#3A3532")
        self.assertEqual(DARK_PALETTE["text_primary"], "#EFE9E1")
        self.assertEqual(DARK_PALETTE["text_secondary"], "#A89F95")
        self.assertEqual(DARK_PALETTE["accent"], "#DD6528")
        self.assertEqual(LIGHT_PALETTE["window_bg"], "#FAF7F2")
        self.assertEqual(palette(True), DARK_PALETTE)
        self.assertEqual(palette(False), LIGHT_PALETTE)

    def test_build_css_uses_palette_and_kind_styles(self) -> None:
        dark_css = build_css(True)
        self.assertIn("#DD6528", dark_css)
        self.assertIn("#252220", dark_css)
        self.assertIn("button.nav-item.selected", dark_css)
        self.assertIn(".toast-card", dark_css)
        self.assertIn(".pill.kind-typo", dark_css)
        light_css = build_css(False)
        self.assertIn("#C9561C", light_css)
        self.assertIn("#FAF7F2", light_css)

    def test_labels_classes_and_format_count(self) -> None:
        self.assertEqual(kind_label("typo"), "Typo")
        self.assertEqual(kind_label("layout"), "Layout")
        self.assertEqual(kind_label("shortcut"), "Shortcut")
        self.assertEqual(kind_label("unknown"), "Unknown")
        self.assertEqual(kind_css_class("punctuation"), "kind-punctuation")
        self.assertEqual(kind_css_class("nope"), "kind-typo")
        self.assertEqual(format_count(1234567), "1,234,567")
        self.assertEqual(format_count("12"), "12")
        self.assertEqual(format_count(None), "0")
        self.assertEqual(format_count(-5), "0")

    def test_ui_argv_for_source_and_frozen(self) -> None:
        with mock.patch.object(ui, "is_frozen", return_value=False):
            argv = ui.ui_argv()
            self.assertEqual(argv[-3:], ["-m", "retype", "ui"])
            self.assertIn("--hidden", ui.ui_argv(hidden=True))
        with mock.patch.object(ui, "is_frozen", return_value=True):
            argv = ui.ui_argv(hidden=True)
            self.assertEqual(argv[1:], ["ui", "--hidden"])

    def test_run_ui_without_display_is_clean_error(self) -> None:
        # Linux needs a Wayland/X11 session for the GTK UI.
        with mock.patch.object(ui.sys, "platform", "linux"), mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(ui.run_ui(), 1)

    def test_run_ui_uses_tkinter_on_windows_and_macos(self) -> None:
        for platform in ("win32", "darwin"):
            with mock.patch.object(ui.sys, "platform", platform), mock.patch(
                "retype.ui_tk.run_tk_ui", return_value=0
            ) as run_tk:
                self.assertEqual(ui.run_ui(hidden=True), 0)
                run_tk.assert_called_once_with(hidden=True)

    def test_fast_ui_entry_only_handles_plain_ui_commands(self) -> None:
        with mock.patch.object(ui, "run_ui", return_value=0) as run:
            self.assertEqual(ui.fast_ui_entry(["ui"]), 0)
            run.assert_called_with(hidden=False)
            self.assertEqual(ui.fast_ui_entry(["ui", "--hidden"]), 0)
            run.assert_called_with(hidden=True)
            run.reset_mock()
            self.assertIsNone(ui.fast_ui_entry([]))
            self.assertIsNone(ui.fast_ui_entry(["status"]))
            self.assertIsNone(ui.fast_ui_entry(["ui", "--help"]))
            run.assert_not_called()

    def test_send_ipc_returns_none_when_socket_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                mock.patch("retype.ipc.uses_named_pipe", return_value=False),
                mock.patch("retype.ipc.control_socket_path", return_value=Path(tmpdir) / "missing.sock"),
            ):
                self.assertIsNone(send_ipc("status", timeout=0.1))


class TestTrayDashboardEntry(unittest.TestCase):
    def test_open_dashboard_callback_is_optional_and_wired(self) -> None:
        opened: list[bool] = []
        ctrl = TrayController(
            lambda: {"enabled": True},
            lambda _v: None,
            lambda _v: None,
            lambda _h: None,
            lambda: None,
            open_dashboard=lambda: opened.append(True),
        )
        self.assertIsNotNone(ctrl.open_dashboard)
        tray = LinuxStatusNotifierTray(ctrl)
        tray._handle_menu_click(_ID_OPEN_DASHBOARD)
        self.assertEqual(opened, [True])

        plain = TrayController(
            lambda: {"enabled": True},
            lambda _v: None,
            lambda _v: None,
            lambda _h: None,
            lambda: None,
        )
        self.assertIsNone(plain.open_dashboard)


class TestLiveTray(unittest.TestCase):
    def test_status_and_last_fix_labels(self) -> None:
        state = {
            "enabled": True,
            "layout": "us",
            "correction_count": 1284,
            "last_correction": {
                "kind": "typo",
                "from_text": "teh",
                "to_text": "the",
                "time": "14:32:08",
            },
        }
        self.assertEqual(tray_status_label(state), "retype — Active (us) · 1,284 fixed")
        self.assertEqual(tray_last_fix_label(state), "Last fix: teh → the · Typo · 14:32:08")
        title, desc = tray_tooltip_text(state)
        self.assertEqual(title, "retype")
        self.assertEqual(desc, "Active · us · 1,284 fixed\nLast fix: teh → the · Typo · 14:32:08")

        paused = {"enabled": False, "layout": "il", "correction_count": 0}
        self.assertEqual(tray_status_label(paused), "retype — Paused (il) · 0 fixed")
        self.assertEqual(tray_last_fix_label(paused), "No corrections yet this session")
        self.assertEqual(tray_tooltip_text(paused), ("retype", "Paused · il · 0 fixed"))

        long_state = {
            "enabled": True,
            "layout": "us",
            "correction_count": 2,
            "last_correction": {
                "kind": "layout",
                "from_text": "thisisaverylongmissspelledword",
                "to_text": "short",
                "time": "09:00:00",
            },
        }
        label = tray_last_fix_label(long_state)
        self.assertIn("…", label)
        self.assertIn("Layout", label)

    def test_badge_icon_adds_orange_dot_only_when_requested(self) -> None:
        plain = _render_icon_rgba(True, 24)
        badge = _render_icon_rgba(True, 24, badge=True)
        self.assertEqual(len(plain), 24 * 24 * 4)
        self.assertEqual(len(badge), 24 * 24 * 4)
        self.assertNotEqual(bytes(plain), bytes(badge))
        orange = 0
        for i in range(0, len(badge), 4):
            r, g, b, a = badge[i], badge[i + 1], badge[i + 2], badge[i + 3]
            if a > 100 and r > 170 and 60 < g < 150 and b < 90:
                orange += 1
        self.assertGreater(orange, 0)
        # Paused icon still renders with its slash and no orange dot.
        paused = _render_icon_rgba(False, 24)
        self.assertNotEqual(bytes(paused), bytes(plain))

    def test_record_correction_flashes_tray_and_sets_last_time(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            daemon = _make_daemon(tmpdir)

            class _FakeTray:
                def __init__(self) -> None:
                    self.refreshes = 0

                def refresh(self) -> None:
                    self.refreshes += 1

            tray = _FakeTray()
            daemon._tray = tray
            daemon._record_correction("typo", "us", "us", "teh", "the", "typo:swap")
            self.assertEqual(tray.refreshes, 1)
            self.assertGreater(daemon._last_correction_at, 0.0)
            last = daemon._recent_switches[0]
            self.assertEqual(last["from_text"], "teh")
            self.assertEqual(last["kind"], "typo")


class TestFedoraPackaging(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = Path(__file__).resolve().parent.parent

    def test_rpm_spec_defines_native_installer(self) -> None:
        spec = (self.repo / "packaging" / "fedora" / "retype.spec").read_text(encoding="utf-8")
        self.assertIn("Name:           retype", spec)
        self.assertIn("Version:        %{retype_version}", spec)
        self.assertIn("/opt/retype", spec)
        self.assertIn("ln -s /opt/retype/retype", spec)
        self.assertIn("70-retype.rules", spec)
        self.assertIn("%{_userunitdir}/retype.service", spec)
        self.assertIn("%{_userunitdir}/retype-ui.service", spec)
        self.assertIn("%post", spec)
        self.assertIn("%preun", spec)
        self.assertIn("%postun", spec)
        self.assertIn("systemctl --global enable retype.service retype-ui.service", spec)
        self.assertIn("Requires:       gtk4-layer-shell", spec)
        self.assertIn("Requires:       gtk4", spec)

    def test_rpm_spec_enables_gnome_appindicator(self) -> None:
        spec = (self.repo / "packaging" / "fedora" / "retype.spec").read_text(encoding="utf-8")
        self.assertIn("Requires:       gnome-shell-extension-appindicator", spec)
        self.assertIn("gsettings set org.gnome.shell enabled-extensions", spec)

    def test_rpm_build_script_stages_units_and_runs_rpmbuild(self) -> None:
        script = (self.repo / "packaging" / "build_linux_rpm.sh").read_text(encoding="utf-8")
        self.assertIn("rpmbuild -bb", script)
        self.assertIn("packaging/fedora/retype.spec", script)
        self.assertIn("ExecStart=/usr/bin/retype run", script)
        self.assertIn("ExecStart=/usr/bin/retype ui --hidden", script)
        self.assertIn("Exec=/usr/bin/retype ui", script)
        self.assertIn("retype-bundle.tar.gz", script)
        self.assertIn("grep -q \"שלום\"", script)

    def test_pyinstaller_spec_bundles_ui_and_gtk4(self) -> None:
        spec = (self.repo / "packaging" / "retype.spec").read_text(encoding="utf-8")
        self.assertIn('"retype.ui_gtk"', spec)
        self.assertIn('"gi.repository.Gtk"', spec)
        self.assertIn('"Gtk": "4.0"', spec)
        self.assertIn("Gtk4LayerShell", spec)
        self.assertIn('"retype/assets"', spec)
        self.assertTrue((self.repo / "retype" / "assets" / "retype-30.png").is_file())
        self.assertTrue((self.repo / "retype" / "assets" / "retype-52.png").is_file())

    def test_installers_include_ui_helper_service(self) -> None:
        install_sh = (self.repo / "install.sh").read_text(encoding="utf-8")
        self.assertIn("retype-ui.service", install_sh)
        self.assertIn("retype ui --hidden", install_sh)
        deb_script = (self.repo / "packaging" / "build_linux_deb.sh").read_text(encoding="utf-8")
        self.assertIn("retype-ui.service", deb_script)
        self.assertIn("Exec=/usr/bin/retype ui", deb_script)


if __name__ == "__main__":
    unittest.main()
