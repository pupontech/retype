# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller spec for Retype (macOS .app, Windows .exe, Linux binary).

Trims wordfreq language packs down to English + Hebrew only (~4.8 MB instead of ~60 MB)
and on Linux excludes host GLib/GIO/IBus shared libraries so PyGObject binds cleanly
to the desktop's native dconf/IBus stack without ABI clashes.
"""

import os
import sys
from pathlib import Path

import langcodes
import wordfreq

REPO_ROOT = Path(SPECPATH).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
from retype import __version__ as PACKAGE_VERSION

APP_VERSION = os.environ.get("RETYPE_VERSION", PACKAGE_VERSION).lstrip("v") or PACKAGE_VERSION
ICON_DIR = Path(os.environ.get("RETYPE_ICON_DIR", str(REPO_ROOT / "build" / "icons")))

is_mac = sys.platform == "darwin"
is_win = sys.platform == "win32"
is_linux = sys.platform.startswith("linux")

# 1. Data files: neural models + ONLY English/Hebrew wordfreq packs + langcodes registry
datas = []
models_dir = REPO_ROOT / "models"
for npz in sorted(models_dir.glob("*.npz")):
    datas.append((str(npz), "models"))

wf_data_dir = Path(wordfreq.__file__).resolve().parent / "data"
for fname in (
    "large_en.msgpack.gz",
    "small_en.msgpack.gz",
    "large_he.msgpack.gz",
    "small_he.msgpack.gz",
):
    fpath = wf_data_dir / fname
    if fpath.is_file():
        datas.append((str(fpath), "wordfreq/data"))

lc_data_dir = Path(langcodes.__file__).resolve().parent / "data"
registry = lc_data_dir / "language-subtag-registry.txt"
if registry.is_file():
    datas.append((str(registry), "langcodes/data"))

# UI logo assets (small pre-scaled PNGs rendered by packaging/make_icons.py)
assets_dir = REPO_ROOT / "retype" / "assets"
for png in sorted(assets_dir.glob("*.png")):
    datas.append((str(png), "retype/assets"))

# Gtk4LayerShell has no built-in PyInstaller hook; bundle its typelib + library
# explicitly (optional: Linux only, and only when installed on the build host).
binaries = []
if is_linux:
    try:
        from PyInstaller.utils.hooks.gi import GiModuleInfo

        layer_info = GiModuleInfo("Gtk4LayerShell", "1.0")
        if layer_info.available:
            layer_bins, layer_datas, _layer_imports = layer_info.collect_typelib_data()
            binaries.extend(layer_bins)
            datas.extend(layer_datas)
    except Exception:
        pass

# 2. Hidden imports (platform-specific modules loaded dynamically via platform_factory/tray)
hiddenimports = [
    "retype.cli",
    "retype.app",
    "retype.daemon",
    "retype.detector",
    "retype.input_io",
    "retype.neural_lm",
    "retype.autostart",
    "retype.paths",
    "retype.tray",
    "retype.platform_factory",
    "retype.ui",
    "retype.ui_theme",
    "retype.ipc",
]
if is_mac:
    hiddenimports.extend(["retype.platform_mac", "retype.ui_tk"])
elif is_win:
    hiddenimports.extend(["retype.platform_win", "retype.ui_tk"])
elif is_linux:
    hiddenimports.extend([
        "retype.gnome_layout",
        "retype.ui_gtk",
        "gi",
        "gi.repository.GLib",
        "gi.repository.Gio",
        "gi.repository.IBus",
        "gi.repository.Gtk",
        "gi.repository.Gdk",
        "gi.repository.Pango",
    ])

# 3. Excludes to keep bundles lean and fast to start
excludes = [
    "torch",
    "matplotlib",
    "scipy",
    "PIL",
    "unittest",
    "pytest",
    "IPython",
    "pydoc",
    "lib2to3",
]
if is_linux:
    excludes.append("tkinter")  # Linux uses the GTK4 UI; Tk is only bundled for ui_tk
if not is_linux:
    excludes.extend(["gi", "retype.gnome_layout"])
if not is_mac:
    excludes.append("retype.platform_mac")
if not is_win:
    excludes.append("retype.platform_win")

a = Analysis(
    [str(REPO_ROOT / "packaging" / "entry.py")],
    pathex=[str(REPO_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig=(
        {
            "gi": {
                "module-versions": {"Gtk": "4.0", "Gdk": "4.0"},
                "icons": [],
                "themes": [],
            }
        }
        if is_linux
        else {}
    ),
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

# On Linux, let the host OS provide GLib/GIO/GObject/IBus/girepository shared libraries
# so Gio.Settings loads the system's libdconfsettings.so without ABI mismatches.
if is_linux:
    _HOST_LIB_PREFIXES = (
        "libglib-2.0.so",
        "libgio-2.0.so",
        "libgobject-2.0.so",
        "libgmodule-2.0.so",
        "libgthread-2.0.so",
        "libgirepository-",
        "libibus-1.0.so",
        "libmount.so",
        "libblkid.so",
        "libselinux.so",
        "libpcre2-",
    )
    a.binaries = [
        b for b in a.binaries
        if not os.path.basename(b[0]).startswith(_HOST_LIB_PREFIXES)
    ]

pyz = PYZ(a.pure)

icon_path = None
if is_mac and (ICON_DIR / "retype.icns").is_file():
    icon_path = str(ICON_DIR / "retype.icns")
elif is_win and (ICON_DIR / "retype.ico").is_file():
    icon_path = str(ICON_DIR / "retype.ico")

exe_name = "Retype" if (is_mac or is_win) else "retype"

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=exe_name,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=is_linux,
    disable_windowed_traceback=True,
    argv_emulation=False,
    icon=icon_path,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=exe_name,
)

if is_mac:
    app = BUNDLE(
        coll,
        name="Retype.app",
        icon=icon_path,
        bundle_identifier="me.uriv.retype",
        info_plist={
            "CFBundleName": "Retype",
            "CFBundleDisplayName": "Retype",
            "CFBundleIdentifier": "me.uriv.retype",
            "CFBundleShortVersionString": APP_VERSION,
            "CFBundleVersion": APP_VERSION,
            "LSUIElement": True,
            "LSMinimumSystemVersion": "13.0",
            "NSHighResolutionCapable": True,
            "NSAccessibilityUsageDescription": (
                "Retype needs Accessibility permission to detect wrong-layout typing "
                "locally on your Mac and replace it automatically. Keystrokes never leave your computer."
            ),
        },
    )
