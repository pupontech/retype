#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${HOME}/.local/bin"
OS="$(uname -s)"

export PATH="${HOME}/.cargo/bin:${PATH}"
if ! command -v cargo >/dev/null 2>&1; then
  echo "Error: cargo (Rust toolchain) not found. Install from https://rustup.rs" >&2
  exit 1
fi

echo "==> Building retype (Rust release binary)"
cargo build --release --manifest-path "${PROJECT_DIR}/Cargo.toml"

echo "==> Installing retype CLI to ${BIN_DIR}/retype"
mkdir -p "${BIN_DIR}"
ln -sf "${PROJECT_DIR}/target/release/retype" "${BIN_DIR}/retype"

if [[ "${OS}" == "Linux" ]]; then
  SYSTEMD_DIR="${HOME}/.config/systemd/user"
  UDEV_RULE="/etc/udev/rules.d/70-retype.rules"

  mkdir -p "${SYSTEMD_DIR}"
  cat > "${SYSTEMD_DIR}/retype.service" <<EOF
[Unit]
Description=Automatic keyboard layout switcher & local typing correction (retype)
After=graphical-session.target
PartOf=graphical-session.target

[Service]
Type=simple
Environment=RETYPE_MODELS_DIR=${PROJECT_DIR}/models
MemorySwapMax=0
ExecStart=${BIN_DIR}/retype run
Restart=on-failure
RestartSec=2

[Install]
WantedBy=graphical-session.target
EOF

  if [[ ! -f "${UDEV_RULE}" && ! -w /dev/uinput ]]; then
    echo "==> Granting local user input/uinput access via udev (${UDEV_RULE})"
    sudo tee "${UDEV_RULE}" > /dev/null <<'EOF'
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_MOUSE}=="1", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_TOUCHPAD}=="1", TAG+="uaccess"
SUBSYSTEM=="misc", KERNEL=="uinput", TAG+="uaccess"
EOF
    sudo udevadm control --reload-rules
    sudo udevadm trigger --subsystem-match=input --action=change
    sudo udevadm trigger --subsystem-match=misc --sysname-match=uinput --action=change
  fi

  systemctl --user daemon-reload
  systemctl --user enable --now retype.service
  systemctl --user restart retype.service
  sleep 0.5
  "${BIN_DIR}/retype" status || true
elif [[ "${OS}" == "Darwin" ]]; then
  if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
    for candidate in /opt/homebrew/bin /usr/local/bin; do
      if [[ -d "${candidate}" && -w "${candidate}" && ":${PATH}:" == *":${candidate}:"* ]]; then
        ln -sf "${BIN_DIR}/retype" "${candidate}/retype"
        echo "==> Linked ${candidate}/retype -> ${BIN_DIR}/retype"
        break
      fi
    done
  fi
  echo "Installed! Run: retype run"
else
  echo "Installed CLI at ${BIN_DIR}/retype. Run: retype run"
fi
