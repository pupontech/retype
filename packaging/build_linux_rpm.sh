#!/usr/bin/env bash
set -euo pipefail

# Build the standalone Linux Retype bundle and a native Fedora .rpm installer.
# Requires: python3 + numpy/wordfreq + PyInstaller (or PYTHON_BIN/PYINSTALLER_BIN),
# rpm-build, gtk4 + gtk4-layer-shell typelibs on the build host.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PYINSTALLER_BIN="${PYINSTALLER_BIN:-pyinstaller}"

VERSION="${RETYPE_VERSION:-$("$PYTHON_BIN" -c 'import retype; print(retype.__version__)')}"
VERSION="${VERSION#v}"
ARCH="$(uname -m)"
if [ "$ARCH" != "x86_64" ]; then
    echo "Error: the Fedora RPM build currently targets x86_64 (got $ARCH)." >&2
    exit 1
fi

export RETYPE_VERSION="$VERSION"
export RETYPE_ICON_DIR="$REPO_ROOT/build/icons"

if ! command -v rpmbuild >/dev/null 2>&1; then
    echo "Error: rpmbuild not found. Install it with: sudo dnf install rpm-build" >&2
    exit 1
fi

echo "==> Generating Retype icons..."
"$PYTHON_BIN" packaging/make_icons.py "$RETYPE_ICON_DIR"

echo "==> Building standalone Linux bundle via PyInstaller ($VERSION, x86_64)..."
rm -rf build/retype dist/retype
"$PYINSTALLER_BIN" --noconfirm --clean packaging/retype.spec

BIN_PATH="dist/retype/retype"
echo "==> Smoke-testing bundled Linux binary..."
"$BIN_PATH" --version
"$BIN_PATH" test "akuo gkho" | grep -q "שלום"
"$BIN_PATH" test "יקךךם" | grep -q "hello"
"$BIN_PATH" ui --help >/dev/null

# ------------------------------------------------------------------
# Stage the RPM payload (bundle + service units, udev rule, desktop entry, icons)
# ------------------------------------------------------------------
STAGE="build/rpm-stage"
rm -rf "$STAGE"
mkdir -p "$STAGE/icons"
cp -a dist/retype/. "$STAGE/"
cp LICENSE "$STAGE/LICENSE"
for size in 128 256 512; do
    cp "$RETYPE_ICON_DIR/retype-${size}.png" "$STAGE/icons/retype-${size}.png"
done

cat > "$STAGE/70-retype.rules" <<'EOF'
# Allow the active local desktop user to read keyboards/mice and create virtual uinput devices for retype
KERNEL=="uinput", SUBSYSTEM=="misc", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_MOUSE}=="1", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_TOUCHPAD}=="1", MODE="0660", TAG+="uaccess"
EOF

cat > "$STAGE/retype.service" <<'EOF'
[Unit]
Description=Retype automatic Hebrew/English keyboard layout switcher
After=graphical-session.target
PartOf=graphical-session.target

[Service]
Type=simple
ExecStart=/usr/bin/retype run
Restart=on-failure
RestartSec=2

[Install]
WantedBy=graphical-session.target
EOF

cat > "$STAGE/retype-ui.service" <<'EOF'
[Unit]
Description=Retype correction dashboard and popup helper
After=graphical-session.target
PartOf=graphical-session.target

[Service]
Type=simple
ExecStart=/usr/bin/retype ui --hidden
Restart=on-failure
RestartSec=2

[Install]
WantedBy=graphical-session.target
EOF

cat > "$STAGE/retype.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Retype
Comment=Fix typos and wrong-layout words, and see every correction
Exec=/usr/bin/retype ui
Icon=retype
Terminal=false
Categories=Utility;
StartupNotify=true
EOF

# ------------------------------------------------------------------
# Build the RPM
# ------------------------------------------------------------------
RPM_TOP="$REPO_ROOT/build/rpmbuild"
rm -rf "$RPM_TOP"
mkdir -p "$RPM_TOP"/{BUILD,RPMS,SOURCES,SPECS,SRPMS,BUILDROOT,tmp}
tar -C "$STAGE" -czf "$RPM_TOP/SOURCES/retype-bundle.tar.gz" .

echo "==> Building Fedora RPM ($VERSION)..."
rpmbuild -bb \
    --define "_topdir $RPM_TOP" \
    --define "_tmppath $RPM_TOP/tmp" \
    --define "retype_version $VERSION" \
    "$REPO_ROOT/packaging/fedora/retype.spec"

RPM_PATH="$(find "$RPM_TOP/RPMS" -name 'retype-*.rpm' -print -quit)"
if [ -z "$RPM_PATH" ] || [ ! -f "$RPM_PATH" ]; then
    echo "Error: rpmbuild did not produce an RPM." >&2
    exit 1
fi
cp "$RPM_PATH" "$REPO_ROOT/dist/"

echo "==> Done!"
ls -lh "$REPO_ROOT/dist"/retype-"${VERSION}"-*.rpm
