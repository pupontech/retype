#!/usr/bin/env bash
set -euo pipefail

# Build standalone Linux Retype bundle, Debian/Ubuntu .deb package (no-terminal
# install via Software Center / apt), and portable .tar.gz for other distros.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PYINSTALLER_BIN="${PYINSTALLER_BIN:-pyinstaller}"

VERSION="${RETYPE_VERSION:-$("$PYTHON_BIN" -c 'import retype; print(retype.__version__)')}"
VERSION="${VERSION#v}"
ARCH="$(dpkg --print-architecture 2>/dev/null || uname -m)"
case "$ARCH" in
  x86_64|amd64) DEB_ARCH="amd64"; TAR_ARCH="x86_64" ;;
  aarch64|arm64) DEB_ARCH="arm64"; TAR_ARCH="arm64" ;;
  *) DEB_ARCH="$ARCH"; TAR_ARCH="$ARCH" ;;
esac

export RETYPE_VERSION="$VERSION"
export RETYPE_ICON_DIR="$REPO_ROOT/build/icons"

echo "==> Generating Retype icons..."
"$PYTHON_BIN" packaging/make_icons.py "$RETYPE_ICON_DIR"

echo "==> Building standalone Linux bundle via PyInstaller ($VERSION, $DEB_ARCH)..."
rm -rf build/retype dist/retype
"$PYINSTALLER_BIN" --noconfirm --clean packaging/retype.spec

BIN_PATH="dist/retype/retype"
echo "==> Smoke-testing bundled Linux binary..."
"$BIN_PATH" --version
"$BIN_PATH" test "akuo gkho" | grep -q "שלום"
"$BIN_PATH" test "יקךךם" | grep -q "hello"

# ------------------------------------------------------------------
# 1. Build Debian / Ubuntu .deb package
# ------------------------------------------------------------------
PKG_ROOT="build/deb-pkg"
rm -rf "$PKG_ROOT"
mkdir -p \
  "$PKG_ROOT/DEBIAN" \
  "$PKG_ROOT/opt/retype" \
  "$PKG_ROOT/usr/bin" \
  "$PKG_ROOT/usr/lib/udev/rules.d" \
  "$PKG_ROOT/usr/lib/systemd/user" \
  "$PKG_ROOT/usr/share/applications" \
  "$PKG_ROOT/usr/share/icons/hicolor/128x128/apps" \
  "$PKG_ROOT/usr/share/icons/hicolor/256x256/apps" \
  "$PKG_ROOT/usr/share/icons/hicolor/512x512/apps"

cp -a dist/retype/. "$PKG_ROOT/opt/retype/"
ln -s /opt/retype/retype "$PKG_ROOT/usr/bin/retype"

cp "$RETYPE_ICON_DIR/retype-128.png" "$PKG_ROOT/usr/share/icons/hicolor/128x128/apps/retype.png"
cp "$RETYPE_ICON_DIR/retype-256.png" "$PKG_ROOT/usr/share/icons/hicolor/256x256/apps/retype.png"
cp "$RETYPE_ICON_DIR/retype-512.png" "$PKG_ROOT/usr/share/icons/hicolor/512x512/apps/retype.png"

cat > "$PKG_ROOT/usr/lib/udev/rules.d/70-retype.rules" <<'EOF'
# Allow the active local desktop user to read keyboards/mice and create virtual uinput devices for retype
KERNEL=="uinput", SUBSYSTEM=="misc", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_MOUSE}=="1", MODE="0660", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_TOUCHPAD}=="1", MODE="0660", TAG+="uaccess"
EOF

cat > "$PKG_ROOT/usr/lib/systemd/user/retype.service" <<'EOF'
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

cat > "$PKG_ROOT/usr/lib/systemd/user/retype-ui.service" <<'EOF'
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

cat > "$PKG_ROOT/usr/share/applications/retype.desktop" <<'EOF'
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

INSTALLED_KB="$(du -sk "$PKG_ROOT/opt" "$PKG_ROOT/usr" | awk '{sum += $1} END {print sum}')"

cat > "$PKG_ROOT/DEBIAN/control" <<EOF
Package: retype
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: ${INSTALLED_KB}
Depends: libc6, libgirepository-1.0-1 | libgirepository-2.0-0, gir1.2-ibus-1.0, gir1.2-glib-2.0, gir1.2-gtk-4.0, adwaita-icon-theme
Recommends: gnome-shell-extension-appindicator
Maintainer: Uri Valevski <uri@uriv.me>
Homepage: https://retype.uriv.me
Description: Automatic Hebrew and English keyboard layout switcher
 Retype runs 100% locally on your computer and automatically fixes text
 typed in the wrong keyboard layout (Hebrew/English) without sending
 keystrokes anywhere.
EOF

cat > "$PKG_ROOT/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e

if [ "$1" = "configure" ]; then
    # Activate udev permissions immediately (no reboot or logout needed)
    if command -v udevadm >/dev/null 2>&1; then
        udevadm control --reload-rules >/dev/null 2>&1 || true
        udevadm trigger --subsystem-match=input --action=change >/dev/null 2>&1 || true
        udevadm trigger --subsystem-match=misc --sysname-match=uinput --action=change >/dev/null 2>&1 || true
    fi

    # Enable user service for desktop sessions
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --global enable retype.service retype-ui.service >/dev/null 2>&1 || true

        # Start immediately for the invoking desktop user if a session bus is active
        TARGET_USER="${SUDO_USER:-}"
        if [ -z "$TARGET_USER" ] && command -v loginctl >/dev/null 2>&1; then
            TARGET_USER="$(loginctl list-sessions --no-legend 2>/dev/null | awk 'NR==1 {print $3}')"
        fi
        if [ -n "$TARGET_USER" ] && [ "$TARGET_USER" != "root" ]; then
            TARGET_UID="$(id -u "$TARGET_USER" 2>/dev/null || true)"
            if [ -n "$TARGET_UID" ] && [ -d "/run/user/$TARGET_UID" ]; then
                su -s /bin/sh "$TARGET_USER" -c \
                    "XDG_RUNTIME_DIR=/run/user/$TARGET_UID DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$TARGET_UID/bus systemctl --user daemon-reload && XDG_RUNTIME_DIR=/run/user/$TARGET_UID DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$TARGET_UID/bus systemctl --user restart retype.service retype-ui.service" \
                    >/dev/null 2>&1 || true
            fi
        fi
    fi

    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -q /usr/share/icons/hicolor >/dev/null 2>&1 || true
    fi
fi
exit 0
EOF
chmod 0755 "$PKG_ROOT/DEBIAN/postinst"

cat > "$PKG_ROOT/DEBIAN/prerm" <<'EOF'
#!/bin/sh
set -e

if [ "$1" = "remove" ] || [ "$1" = "upgrade" ]; then
    if command -v systemctl >/dev/null 2>&1; then
        TARGET_USER="${SUDO_USER:-}"
        if [ -n "$TARGET_USER" ] && [ "$TARGET_USER" != "root" ]; then
            TARGET_UID="$(id -u "$TARGET_USER" 2>/dev/null || true)"
            if [ -n "$TARGET_UID" ] && [ -d "/run/user/$TARGET_UID" ]; then
                su -s /bin/sh "$TARGET_USER" -c \
                    "XDG_RUNTIME_DIR=/run/user/$TARGET_UID DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$TARGET_UID/bus systemctl --user stop retype.service retype-ui.service" \
                    >/dev/null 2>&1 || true
            fi
        fi
    fi
fi
exit 0
EOF
chmod 0755 "$PKG_ROOT/DEBIAN/prerm"

cat > "$PKG_ROOT/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e

if [ "$1" = "remove" ] || [ "$1" = "purge" ]; then
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --global disable retype.service retype-ui.service >/dev/null 2>&1 || true
    fi
    if command -v udevadm >/dev/null 2>&1; then
        udevadm control --reload-rules >/dev/null 2>&1 || true
    fi
fi
exit 0
EOF
chmod 0755 "$PKG_ROOT/DEBIAN/postrm"

DEB_PATH="dist/retype_${VERSION}_${DEB_ARCH}.deb"
rm -f "$DEB_PATH"
echo "==> Building $DEB_PATH..."
if command -v fakeroot >/dev/null 2>&1; then
  fakeroot dpkg-deb --build --root-owner-group "$PKG_ROOT" "$DEB_PATH"
else
  dpkg-deb --build --root-owner-group "$PKG_ROOT" "$DEB_PATH"
fi

# ------------------------------------------------------------------
# 2. Build portable .tar.gz for Fedora / Arch / non-Debian Linux
# ------------------------------------------------------------------
TAR_STAGE="build/tar-stage/retype-${VERSION}"
rm -rf "build/tar-stage"
mkdir -p "$TAR_STAGE"
cp -a dist/retype/. "$TAR_STAGE/"
cp "$PKG_ROOT/usr/lib/udev/rules.d/70-retype.rules" "$TAR_STAGE/70-retype.rules"
cp "$PKG_ROOT/usr/lib/systemd/user/retype.service" "$TAR_STAGE/retype.service"
cp "$PKG_ROOT/usr/lib/systemd/user/retype-ui.service" "$TAR_STAGE/retype-ui.service"

TAR_PATH="dist/retype-${VERSION}-linux-${TAR_ARCH}.tar.gz"
rm -f "$TAR_PATH"
echo "==> Building $TAR_PATH..."
tar -C "build/tar-stage" -czf "$TAR_PATH" "retype-${VERSION}"

ls -lh "$DEB_PATH" "$TAR_PATH"
echo "==> Done!"
