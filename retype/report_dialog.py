"""Cross-platform Issue Reporting settings dialog for the retype tray."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from typing import Any, Dict, Optional, Tuple

log = logging.getLogger(__name__)


def report_hotkey_display_label(report_hotkey: str) -> str:
    """Human-readable label for the manual report hotkey (defaults to Right Ctrl x 2)."""
    from .config import toggle_hotkey_label

    hk = str(report_hotkey or "double_rctrl")
    if hk == "none":
        return toggle_hotkey_label("double_rctrl")
    return toggle_hotkey_label(hk)


def apply_report_settings_choice(
    ctrl: Any,
    state: Dict[str, Any],
    manual_enabled: bool,
    auto_enabled: bool,
) -> None:
    """Apply the user's dialog selection to TrayController callbacks."""
    if getattr(ctrl, "set_report_hotkey", None) is not None:
        current_hk = str(state.get("report_hotkey", "double_rctrl") or "double_rctrl")
        if manual_enabled:
            if current_hk == "none":
                ctrl.set_report_hotkey("double_rctrl")
        else:
            if current_hk != "none":
                ctrl.set_report_hotkey("none")
    if getattr(ctrl, "set_auto_report_on_edit", None) is not None:
        ctrl.set_auto_report_on_edit(bool(auto_enabled))


def _show_gtk4_dialog(
    manual_enabled: bool,
    auto_enabled: bool,
    hotkey_label: str,
) -> Optional[Tuple[bool, bool]]:
    import gi

    gi.require_version("Gtk", "4.0")
    from gi.repository import Gdk, GLib, Gtk

    result: Optional[Tuple[bool, bool]] = None
    loop = GLib.MainLoop()

    win = Gtk.Window(title="retype — Issue Reporting")
    win.set_default_size(440, -1)
    win.set_resizable(False)

    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
    box.set_margin_top(18)
    box.set_margin_bottom(18)
    box.set_margin_start(18)
    box.set_margin_end(18)
    win.set_child(box)

    intro = Gtk.Label(
        label="Choose how retype captures missed switches or wrong fixes.\n"
        "Snippets are sanitized and PII-checked locally before upload."
    )
    intro.set_wrap(True)
    intro.set_xalign(0.0)
    box.append(intro)

    chk_manual = Gtk.CheckButton(
        label=f"Manual reporting ({hotkey_label})"
    )
    chk_manual.set_active(bool(manual_enabled))
    box.append(chk_manual)

    manual_hint = Gtk.Label(
        label="Press the report key twice to capture the last ~20s of typing."
    )
    manual_hint.set_wrap(True)
    manual_hint.set_xalign(0.0)
    manual_hint.set_margin_start(24)
    manual_hint.add_css_class("dim-label")
    box.append(manual_hint)

    chk_auto = Gtk.CheckButton(
        label="Automatic reporting (arrow-key edits)"
    )
    chk_auto.set_active(bool(auto_enabled))
    box.append(chk_auto)

    auto_hint = Gtk.Label(
        label="Automatically capture a report when you arrow back and edit a fix."
    )
    auto_hint.set_wrap(True)
    auto_hint.set_xalign(0.0)
    auto_hint.set_margin_start(24)
    auto_hint.add_css_class("dim-label")
    box.append(auto_hint)

    btn_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
    btn_box.set_halign(Gtk.Align.END)
    btn_box.set_margin_top(8)
    box.append(btn_box)

    btn_cancel = Gtk.Button(label="Cancel")
    btn_save = Gtk.Button(label="Save")
    btn_save.add_css_class("suggested-action")
    btn_box.append(btn_cancel)
    btn_box.append(btn_save)

    def on_cancel(*_args: Any) -> None:
        win.close()

    def on_save(*_args: Any) -> None:
        nonlocal result
        result = (bool(chk_manual.get_active()), bool(chk_auto.get_active()))
        win.close()

    def on_close_request(*_args: Any) -> bool:
        if loop.is_running():
            loop.quit()
        return False

    def on_key_pressed(_ctrl: Any, keyval: int, _keycode: int, _state: Any) -> bool:
        if keyval == Gdk.KEY_Escape:
            on_cancel()
            return True
        if keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter):
            on_save()
            return True
        return False

    btn_cancel.connect("clicked", on_cancel)
    btn_save.connect("clicked", on_save)
    win.connect("close-request", on_close_request)
    key_ctrl = Gtk.EventControllerKey()
    key_ctrl.connect("key-pressed", on_key_pressed)
    win.add_controller(key_ctrl)

    win.present()
    loop.run()
    return result


def _show_gtk3_dialog(
    manual_enabled: bool,
    auto_enabled: bool,
    hotkey_label: str,
) -> Optional[Tuple[bool, bool]]:
    import gi

    gi.require_version("Gtk", "3.0")
    from gi.repository import Gtk

    dialog = Gtk.Dialog(title="retype — Issue Reporting")
    dialog.set_default_size(440, -1)
    dialog.set_resizable(False)
    dialog.add_button("Cancel", Gtk.ResponseType.CANCEL)
    dialog.add_button("Save", Gtk.ResponseType.OK)
    dialog.set_default_response(Gtk.ResponseType.OK)

    area = dialog.get_content_area()
    area.set_spacing(10)
    area.set_margin_top(14)
    area.set_margin_bottom(14)
    area.set_margin_start(16)
    area.set_margin_end(16)

    intro = Gtk.Label(
        label="Choose how retype captures missed switches or wrong fixes.\n"
        "Snippets are sanitized and PII-checked locally before upload."
    )
    intro.set_line_wrap(True)
    intro.set_xalign(0.0)
    area.add(intro)

    chk_manual = Gtk.CheckButton.new_with_label(f"Manual reporting ({hotkey_label})")
    chk_manual.set_active(bool(manual_enabled))
    area.add(chk_manual)

    chk_auto = Gtk.CheckButton.new_with_label("Automatic reporting (arrow-key edits)")
    chk_auto.set_active(bool(auto_enabled))
    area.add(chk_auto)

    dialog.show_all()
    resp = dialog.run()
    result: Optional[Tuple[bool, bool]] = None
    if resp == Gtk.ResponseType.OK:
        result = (bool(chk_manual.get_active()), bool(chk_auto.get_active()))
    dialog.destroy()
    return result


def show_gtk_report_dialog(
    manual_enabled: bool,
    auto_enabled: bool,
    hotkey_label: str,
) -> Optional[Tuple[bool, bool]]:
    """Show a native GTK 4 or GTK 3 Issue Reporting dialog. Must run on a clean GTK process."""
    for fn in (_show_gtk4_dialog, _show_gtk3_dialog):
        try:
            return fn(manual_enabled, auto_enabled, hotkey_label)
        except Exception as exc:
            log.debug("GTK dialog backend failed (%s): %s", fn.__name__, exc)
    return None


def _show_zenity_dialog(
    manual_enabled: bool,
    auto_enabled: bool,
    hotkey_label: str,
) -> Optional[Tuple[bool, bool]]:
    zenity = shutil.which("zenity")
    if not zenity:
        return None
    cmd = [
        zenity,
        "--list",
        "--checklist",
        "--title=retype — Issue Reporting",
        "--text=Choose how retype captures missed switches or wrong fixes:",
        "--width=500",
        "--height=260",
        "--column=Enabled",
        "--column=Mode",
        "--column=Description",
        "TRUE" if manual_enabled else "FALSE",
        "manual",
        f"Manual reporting ({hotkey_label})",
        "TRUE" if auto_enabled else "FALSE",
        "auto",
        "Automatic reporting (arrow-key edits)",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    selected = {part.strip() for part in proc.stdout.strip().split("|") if part.strip()}
    return ("manual" in selected, "auto" in selected)


def show_linux_report_dialog(
    manual_enabled: bool,
    auto_enabled: bool,
    hotkey_label: str,
) -> Optional[Tuple[bool, bool]]:
    """Open the Linux Issue Reporting dialog in a helper subprocess (non-blocking for tray)."""
    if not getattr(sys, "frozen", False):
        cmd = [
            sys.executable,
            "-m",
            "retype.report_dialog",
            "--hotkey-label",
            hotkey_label,
        ]
        if manual_enabled:
            cmd.append("--manual")
        if auto_enabled:
            cmd.append("--auto")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout.strip())
                return (bool(data.get("manual")), bool(data.get("auto")))
            if proc.returncode == 1:
                return None
        except Exception as exc:
            log.debug("Subprocess GTK report dialog failed: %s", exc)
    return _show_zenity_dialog(manual_enabled, auto_enabled, hotkey_label)


def show_macos_report_dialog(
    manual_enabled: bool,
    auto_enabled: bool,
    hotkey_label: str,
) -> Optional[Tuple[bool, bool]]:
    """Open a native macOS NSAlert with two checkboxes for Issue Reporting."""
    import ctypes
    import ctypes.util

    class _NSPoint(ctypes.Structure):
        _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

    class _NSSize(ctypes.Structure):
        _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]

    class _NSRect(ctypes.Structure):
        _fields_ = [("origin", _NSPoint), ("size", _NSSize)]

    appkit_path = ctypes.util.find_library("AppKit")
    objc_path = ctypes.util.find_library("objc")
    if not appkit_path or not objc_path:
        return None
    ctypes.CDLL(appkit_path)
    objc = ctypes.CDLL(objc_path)
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc_msgSend = objc.objc_msgSend

    def sel(name: bytes) -> int:
        return objc.sel_registerName(name)

    def msg(obj, name: bytes, *args, restype=ctypes.c_void_p, argtypes=()):
        objc_msgSend.restype = restype
        objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p, *argtypes]
        return objc_msgSend(obj, sel(name), *args)

    NSString = objc.objc_getClass(b"NSString")

    def nsstr(s: str) -> int:
        return msg(NSString, b"stringWithUTF8String:", s.encode("utf-8"), argtypes=(ctypes.c_char_p,))

    NSAlert = objc.objc_getClass(b"NSAlert")
    NSView = objc.objc_getClass(b"NSView")
    NSButton = objc.objc_getClass(b"NSButton")

    alert = msg(msg(NSAlert, b"alloc"), b"init")
    msg(alert, b"setMessageText:", nsstr("Issue Reporting"), restype=None, argtypes=(ctypes.c_void_p,))
    msg(
        alert,
        b"setInformativeText:",
        nsstr("Choose how retype captures missed switches or wrong fixes (PII-checked locally)."),
        restype=None,
        argtypes=(ctypes.c_void_p,),
    )
    msg(alert, b"addButtonWithTitle:", nsstr("Save"), restype=None, argtypes=(ctypes.c_void_p,))
    msg(alert, b"addButtonWithTitle:", nsstr("Cancel"), restype=None, argtypes=(ctypes.c_void_p,))

    view = msg(
        msg(NSView, b"alloc"),
        b"initWithFrame:",
        _NSRect(_NSPoint(0, 0), _NSSize(340, 56)),
        argtypes=(_NSRect,),
    )

    def make_checkbox(title: str, y: float, checked: bool) -> int:
        btn = msg(
            msg(NSButton, b"alloc"),
            b"initWithFrame:",
            _NSRect(_NSPoint(0, y), _NSSize(340, 22)),
            argtypes=(_NSRect,),
        )
        msg(btn, b"setButtonType:", 3, restype=None, argtypes=(ctypes.c_ulong,))  # NSSwitchButton
        msg(btn, b"setTitle:", nsstr(title), restype=None, argtypes=(ctypes.c_void_p,))
        msg(btn, b"setState:", 1 if checked else 0, restype=None, argtypes=(ctypes.c_long,))
        msg(view, b"addSubview:", btn, restype=None, argtypes=(ctypes.c_void_p,))
        return btn

    chk_manual = make_checkbox(f"Manual reporting ({hotkey_label})", 30, manual_enabled)
    chk_auto = make_checkbox("Automatic reporting (arrow-key edits)", 4, auto_enabled)
    msg(alert, b"setAccessoryView:", view, restype=None, argtypes=(ctypes.c_void_p,))

    # NSAlertFirstButtonReturn == 1000
    resp = msg(alert, b"runModal", restype=ctypes.c_long)
    if resp != 1000:
        return None
    m_state = msg(chk_manual, b"state", restype=ctypes.c_long)
    a_state = msg(chk_auto, b"state", restype=ctypes.c_long)
    return (bool(m_state), bool(a_state))


def show_windows_report_dialog(
    manual_enabled: bool,
    auto_enabled: bool,
    hotkey_label: str,
) -> Optional[Tuple[bool, bool]]:
    """Open a native Windows dialog with two checkboxes via PowerShell WinForms."""
    safe_hk = hotkey_label.replace("'", "''")
    m_val = "$true" if manual_enabled else "$false"
    a_val = "$true" if auto_enabled else "$false"
    ps_script = f"""
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$form = New-Object System.Windows.Forms.Form
$form.Text = 'retype - Issue Reporting'
$form.Size = New-Object System.Drawing.Size(420, 210)
$form.StartPosition = 'CenterScreen'
$form.FormBorderStyle = 'FixedDialog'
$form.MaximizeBox = $false
$form.MinimizeBox = $false
$form.TopMost = $true

$lbl = New-Object System.Windows.Forms.Label
$lbl.Text = 'Choose how retype captures missed switches or wrong fixes (PII-checked locally):'
$lbl.Location = New-Object System.Drawing.Point(16, 14)
$lbl.Size = New-Object System.Drawing.Size(376, 36)
$form.Controls.Add($lbl)

$chkM = New-Object System.Windows.Forms.CheckBox
$chkM.Text = 'Manual reporting ({safe_hk})'
$chkM.Location = New-Object System.Drawing.Point(18, 56)
$chkM.Size = New-Object System.Drawing.Size(370, 24)
$chkM.Checked = {m_val}
$form.Controls.Add($chkM)

$chkA = New-Object System.Windows.Forms.CheckBox
$chkA.Text = 'Automatic reporting (arrow-key edits)'
$chkA.Location = New-Object System.Drawing.Point(18, 86)
$chkA.Size = New-Object System.Drawing.Size(370, 24)
$chkA.Checked = {a_val}
$form.Controls.Add($chkA)

$ok = New-Object System.Windows.Forms.Button
$ok.Text = 'Save'
$ok.DialogResult = [System.Windows.Forms.DialogResult]::OK
$ok.Location = New-Object System.Drawing.Point(224, 126)
$form.AcceptButton = $ok
$form.Controls.Add($ok)

$cancel = New-Object System.Windows.Forms.Button
$cancel.Text = 'Cancel'
$cancel.DialogResult = [System.Windows.Forms.DialogResult]::Cancel
$cancel.Location = New-Object System.Drawing.Point(308, 126)
$form.CancelButton = $cancel
$form.Controls.Add($cancel)

if ($form.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{
    Write-Output ('{{"manual":' + ($chkM.Checked.ToString().ToLower()) + ',"auto":' + ($chkA.Checked.ToString().ToLower()) + '}}')
}} else {{
    exit 1
}}
"""
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-STA", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=False,
        creationflags=creationflags,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    data = json.loads(proc.stdout.strip())
    return (bool(data.get("manual")), bool(data.get("auto")))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Show retype Issue Reporting dialog")
    parser.add_argument("--manual", action="store_true", help="Initial manual reporting state")
    parser.add_argument("--auto", action="store_true", help="Initial automatic reporting state")
    parser.add_argument("--hotkey-label", default="Right Ctrl × 2", help="Display label for manual hotkey")
    args = parser.parse_args(argv)

    res = show_gtk_report_dialog(args.manual, args.auto, args.hotkey_label)
    if res is None:
        return 1
    print(json.dumps({"manual": bool(res[0]), "auto": bool(res[1])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
