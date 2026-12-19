#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${HOME}/.local/bin"
VENV_DIR="${PROJECT_DIR}/.runtime-venv"
OS="$(uname -s)"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 not found." >&2
  if [[ "${OS}" == "Darwin" ]]; then
    echo "Install Python 3 via Homebrew (brew install python3) or https://python.org" >&2
  fi
  exit 1
fi

echo "==> Setting up Python runtime environment (${VENV_DIR})"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  if [[ "${OS}" == "Linux" ]]; then
    # Linux needs --system-site-packages so PyGObject (gi / IBus) is available
    if command -v uv >/dev/null 2>&1; then
      uv venv "${VENV_DIR}" --python "$(command -v python3)" --system-site-packages
      uv pip install --python "${VENV_DIR}/bin/python" numpy wordfreq
    else
      python3 -m venv --system-site-packages "${VENV_DIR}"
      "${VENV_DIR}/bin/pip" install --quiet numpy wordfreq
    fi
  else
    # macOS / other Unix: clean isolated venv (no system site-packages needed)
    if command -v uv >/dev/null 2>&1; then
      uv venv "${VENV_DIR}"
      uv pip install --python "${VENV_DIR}/bin/python" numpy wordfreq
    else
      python3 -m venv "${VENV_DIR}"
      "${VENV_DIR}/bin/pip" install --quiet numpy wordfreq
    fi
  fi
fi

echo "==> Installing retype CLI to ${BIN_DIR}/retype"
mkdir -p "${BIN_DIR}"
cat > "${BIN_DIR}/retype" <<EOF
#!/usr/bin/env bash
export PYTHONPATH="${PROJECT_DIR}\${PYTHONPATH:+:\$PYTHONPATH}"
exec "${VENV_DIR}/bin/python" -m retype "\$@"
EOF
chmod +x "${BIN_DIR}/retype"

if [[ "${OS}" == "Linux" ]]; then
  SYSTEMD_DIR="${HOME}/.config/systemd/user"
  UDEV_RULE="/etc/udev/rules.d/70-retype.rules"

  # Migrate cleanly from older autoswitch installation if present
  if systemctl --user is-enabled autoswitch.service >/dev/null 2>&1 || systemctl --user is-active autoswitch.service >/dev/null 2>&1; then
    echo "==> Stopping legacy autoswitch.service"
    systemctl --user disable --now autoswitch.service 2>/dev/null || true
  fi
  rm -f "${SYSTEMD_DIR}/autoswitch.service"

  echo "==> Installing systemd user services to ${SYSTEMD_DIR}/"
  mkdir -p "${SYSTEMD_DIR}"
  cat > "${SYSTEMD_DIR}/retype.service" <<EOF
[Unit]
Description=Automatic keyboard layout switcher & local typing correction (retype)
After=graphical-session.target
PartOf=graphical-session.target

[Service]
Type=simple
ExecStart=${BIN_DIR}/retype run
Restart=on-failure
RestartSec=2

[Install]
WantedBy=graphical-session.target
EOF
  cat > "${SYSTEMD_DIR}/retype-ui.service" <<EOF
[Unit]
Description=Retype correction dashboard and popup helper
After=graphical-session.target
PartOf=graphical-session.target

[Service]
Type=simple
ExecStart=${BIN_DIR}/retype ui --hidden
Restart=on-failure
RestartSec=2

[Install]
WantedBy=graphical-session.target
EOF

  echo "==> Granting local user input/uinput access via udev (${UDEV_RULE})"
  echo "    (Needs sudo once so retype can read keyboards without running as root.)"
  sudo tee "${UDEV_RULE}" > /dev/null <<'EOF'
# Allow the active desktop session user to read keyboards/mice and use uinput for retype
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_MOUSE}=="1", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_TOUCHPAD}=="1", TAG+="uaccess"
SUBSYSTEM=="misc", KERNEL=="uinput", TAG+="uaccess"
EOF

  sudo udevadm control --reload-rules
  sudo udevadm trigger --subsystem-match=input --action=change
  sudo udevadm trigger --subsystem-match=misc --sysname-match=uinput --action=change

  echo "==> Enabling and starting retype.service and retype-ui.service"
  systemctl --user daemon-reload
  systemctl --user enable --now retype.service retype-ui.service

  # GNOME displays StatusNotifier tray icons through the AppIndicator extension.
  if [[ -d /usr/share/gnome-shell/extensions/appindicatorsupport@rgcjonas.gmail.com ]]; then
    if command -v gsettings >/dev/null 2>&1 && [[ -f /usr/share/glib-2.0/schemas/org.gnome.shell.gschema.xml ]]; then
      CUR_EXT="$(gsettings get org.gnome.shell enabled-extensions 2>/dev/null || true)"
      case "$CUR_EXT" in
        *appindicatorsupport@rgcjonas.gmail.com*) ;;
        ""|"[]"|"@as []") gsettings set org.gnome.shell enabled-extensions "['appindicatorsupport@rgcjonas.gmail.com']" >/dev/null 2>&1 || true ;;
        *) gsettings set org.gnome.shell enabled-extensions "${CUR_EXT%]}, 'appindicatorsupport@rgcjonas.gmail.com']" >/dev/null 2>&1 || true ;;
      esac
    fi
    if command -v gnome-extensions >/dev/null 2>&1; then
      gnome-extensions enable appindicatorsupport@rgcjonas.gmail.com >/dev/null 2>&1 || true
    fi
    echo "    GNOME top-bar tray: AppIndicator extension enabled (log out/in once if it was just installed)."
  elif [[ "${XDG_CURRENT_DESKTOP:-}" == *GNOME* ]]; then
    echo "    Tip: install 'gnome-shell-extension-appindicator' to show Retype in the GNOME top bar."
  fi
  sleep 0.6
  "${BIN_DIR}/retype" status || true
  echo ""
  echo "Dashboard & correction popups: run 'retype ui' (or open Retype from your app grid)."
elif [[ "${OS}" == "Darwin" ]]; then
  # macOS does not include ~/.local/bin in PATH by default; symlink into Homebrew bin if writable
  LINKED_PATH=""
  if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
    for candidate in /opt/homebrew/bin /usr/local/bin; do
      if [[ -d "${candidate}" && -w "${candidate}" && ":${PATH}:" == *":${candidate}:"* ]]; then
        ln -sf "${BIN_DIR}/retype" "${candidate}/retype"
        LINKED_PATH="${candidate}/retype"
        echo "==> Linked ${LINKED_PATH} -> ${BIN_DIR}/retype"
        break
      fi
    done
  fi

  echo ""
  echo "Installed! On macOS:"
  echo "  1. Grant Accessibility permission to your terminal (System Settings -> Privacy & Security -> Accessibility)."
  if [[ -n "${LINKED_PATH}" || ":${PATH}:" == *":${BIN_DIR}:"* ]]; then
    echo "  2. Run: retype run"
  else
    echo "  2. Run: ${BIN_DIR}/retype run"
    echo "     (Or add to ~/.zshrc: export PATH=\"\$HOME/.local/bin:\$PATH\")"
  fi
else
  echo "Installed CLI at ${BIN_DIR}/retype. Run: ${BIN_DIR}/retype run"
fi

echo ""
echo "Try typing a typo like 'teh ' or 'definately ' — or 'akuo ' / 'יקךךם ' if you also use Hebrew."
echo "Double-tap Right Shift anytime to toggle retype on or off."
