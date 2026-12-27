#!/usr/bin/env sh
# Retype Linux installer (x86_64)
# Usage:
#   curl -fsSL https://retype.uriv.me/install.sh | sh
#   curl -fsSL https://retype.uriv.me/install.sh | sh -s -- --uninstall [--purge]
set -eu

REPO="uriva/retype"
SITE_URL="https://retype.uriv.me"
INSTALL_DIR="${RETYPE_INSTALL_DIR:-${HOME}/.local/share/retype}"
BIN_DIR="${RETYPE_BIN_DIR:-${HOME}/.local/bin}"
SYSTEMD_DIR="${HOME}/.config/systemd/user"
SERVICE_FILE="${SYSTEMD_DIR}/retype.service"
UDEV_RULE="/etc/udev/rules.d/70-retype.rules"

ACTION="install"
PURGE=0
NO_SERVICE=0
VERSION="${RETYPE_VERSION:-}"

usage() {
  cat <<'EOF'
Retype Linux installer

Usage:
  install.sh [options]

Options:
  --version <ver>   Install a specific version (e.g. 0.3.14)
  --no-service      Install binary and models only (skip udev & systemd)
  --uninstall       Uninstall retype, systemd service, and udev rule
  --purge           With --uninstall, also delete ~/.config/retype
  -h, --help        Show this help
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --uninstall)
      ACTION="uninstall"
      shift
      ;;
    --purge)
      PURGE=1
      shift
      ;;
    --no-service)
      NO_SERVICE=1
      shift
      ;;
    --version)
      if [ "$#" -lt 2 ]; then
        echo "Error: --version requires a value" >&2
        exit 1
      fi
      VERSION="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

run_as_root() {
  if [ "$(id -u)" -eq 0 ]; then
    "$@"
  elif command -v sudo >/dev/null 2>&1; then
    sudo "$@"
  else
    return 127
  fi
}

do_uninstall() {
  if [ "${NO_SERVICE}" -eq 0 ]; then
    if command -v systemctl >/dev/null 2>&1; then
      echo "==> Stopping and disabling retype.service"
      systemctl --user disable --now retype.service 2>/dev/null || true
      rm -f "${SERVICE_FILE}"
      systemctl --user daemon-reload 2>/dev/null || true
    else
      rm -f "${SERVICE_FILE}"
    fi

    if [ -f "${UDEV_RULE}" ]; then
      echo "==> Removing udev rule (${UDEV_RULE})"
      if run_as_root rm -f "${UDEV_RULE}"; then
        run_as_root udevadm control --reload-rules || true
        run_as_root udevadm trigger --subsystem-match=input --action=change || true
        run_as_root udevadm trigger --subsystem-match=misc --sysname-match=uinput --action=change || true
      else
        echo "Warning: could not remove ${UDEV_RULE} (run: sudo rm -f ${UDEV_RULE})" >&2
      fi
    fi
  fi

  echo "==> Removing binary, models, and runtime socket"
  rm -f "${BIN_DIR}/retype"
  rm -rf "${INSTALL_DIR}"
  rm -f "${XDG_RUNTIME_DIR:-/tmp/retype-$(id -u)}/retype.sock"

  if [ "${PURGE}" -eq 1 ]; then
    echo "==> Purging ${HOME}/.config/retype"
    rm -rf "${HOME}/.config/retype"
    echo "retype completely removed."
  else
    echo "retype uninstalled. (Pass --purge to also remove ~/.config/retype.)"
  fi
}

if [ "${ACTION}" = "uninstall" ]; then
  do_uninstall
  exit 0
fi

OS="$(uname -s)"
if [ "${OS}" != "Linux" ]; then
  echo "Error: this installer is for Linux (detected: ${OS})." >&2
  echo "Download for macOS or Windows at ${SITE_URL}" >&2
  exit 1
fi

RAW_ARCH="$(uname -m)"
case "${RAW_ARCH}" in
  x86_64|amd64)
    ARCH="x86_64"
    ;;
  *)
    echo "Error: prebuilt Linux binaries are currently available for x86_64 only (detected: ${RAW_ARCH})." >&2
    echo "You can build from source with Rust/Cargo:" >&2
    echo "  git clone https://github.com/${REPO}.git && cd retype && ./install.sh" >&2
    exit 1
    ;;
esac

for cmd in curl tar; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "Error: '${cmd}' is required to install retype." >&2
    exit 1
  fi
done

resolve_latest_version() {
  effective_url="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest" 2>/dev/null || true)"
  tag="${effective_url##*/}"
  ver="${tag#v}"
  if printf '%s' "${ver}" | grep -Eq '^[0-9]+(\.[0-9]+){1,3}$'; then
    printf '%s' "${ver}"
    return 0
  fi

  manifest="$(curl -fsSL "${SITE_URL}/version.json" 2>/dev/null || true)"
  ver="$(printf '%s' "${manifest}" | sed -n 's/.*"version"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  ver="${ver#v}"
  if printf '%s' "${ver}" | grep -Eq '^[0-9]+(\.[0-9]+){1,3}$'; then
    printf '%s' "${ver}"
    return 0
  fi

  return 1
}

if [ -n "${VERSION}" ]; then
  VERSION="${VERSION#v}"
  if ! printf '%s' "${VERSION}" | grep -Eq '^[0-9]+(\.[0-9]+){1,3}$'; then
    echo "Error: invalid version '${VERSION}'." >&2
    exit 1
  fi
else
  echo "==> Checking latest retype release"
  if ! VERSION="$(resolve_latest_version)"; then
    echo "Error: could not determine latest release version." >&2
    echo "Download manually from https://github.com/${REPO}/releases/latest" >&2
    exit 1
  fi
fi

TAG="v${VERSION}"
ARCHIVE="retype-${VERSION}-linux-${ARCH}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT INT TERM

echo "==> Downloading retype ${TAG} (linux-${ARCH})"
curl -fL --progress-bar "${BASE_URL}/${ARCHIVE}" -o "${TMP_DIR}/${ARCHIVE}"

if command -v sha256sum >/dev/null 2>&1; then
  if curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt" 2>/dev/null; then
    EXPECTED_SHA="$(awk -v f="${ARCHIVE}" '$2 == f { print $1; exit }' "${TMP_DIR}/SHA256SUMS.txt")"
    if [ -n "${EXPECTED_SHA}" ]; then
      ACTUAL_SHA="$(sha256sum "${TMP_DIR}/${ARCHIVE}" | awk '{ print $1 }')"
      if [ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]; then
        echo "Error: SHA-256 checksum mismatch for ${ARCHIVE}." >&2
        echo "  expected: ${EXPECTED_SHA}" >&2
        echo "  actual:   ${ACTUAL_SHA}" >&2
        exit 1
      fi
      echo "==> Verified SHA-256 checksum"
    fi
  fi
fi

echo "==> Installing to ${INSTALL_DIR}"
mkdir -p "${TMP_DIR}/extract" "${INSTALL_DIR}" "${BIN_DIR}"
tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "${TMP_DIR}/extract"

SRC_DIR="${TMP_DIR}/extract/retype-${VERSION}-linux-${ARCH}"
if [ ! -f "${SRC_DIR}/retype" ] || [ ! -d "${SRC_DIR}/models" ]; then
  echo "Error: unexpected archive layout in ${ARCHIVE}." >&2
  exit 1
fi

cp "${SRC_DIR}/retype" "${INSTALL_DIR}/retype.new"
chmod 755 "${INSTALL_DIR}/retype.new"
mv -f "${INSTALL_DIR}/retype.new" "${INSTALL_DIR}/retype"

rm -rf "${INSTALL_DIR}/models.new" "${INSTALL_DIR}/models.old"
cp -R "${SRC_DIR}/models" "${INSTALL_DIR}/models.new"
if [ -d "${INSTALL_DIR}/models" ]; then
  mv "${INSTALL_DIR}/models" "${INSTALL_DIR}/models.old"
fi
mv "${INSTALL_DIR}/models.new" "${INSTALL_DIR}/models"
rm -rf "${INSTALL_DIR}/models.old"

ln -sf "${INSTALL_DIR}/retype" "${BIN_DIR}/retype"

if [ "${NO_SERVICE}" -eq 0 ]; then
  if [ ! -f "${UDEV_RULE}" ] && [ ! -w /dev/uinput ]; then
    echo "==> Granting local user input/uinput access via udev (${UDEV_RULE})"
    if run_as_root tee "${UDEV_RULE}" >/dev/null <<'EOF'
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_KEYBOARD}=="1", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_MOUSE}=="1", TAG+="uaccess"
SUBSYSTEM=="input", KERNEL=="event*", ENV{ID_INPUT_TOUCHPAD}=="1", TAG+="uaccess"
SUBSYSTEM=="misc", KERNEL=="uinput", TAG+="uaccess"
EOF
    then
      run_as_root udevadm control --reload-rules || true
      run_as_root udevadm trigger --subsystem-match=input --action=change || true
      run_as_root udevadm trigger --subsystem-match=misc --sysname-match=uinput --action=change || true
    else
      echo "Warning: could not install ${UDEV_RULE}. Add it manually with sudo so retype can access /dev/uinput." >&2
    fi
  fi

  mkdir -p "${SYSTEMD_DIR}"
  cat > "${SERVICE_FILE}" <<EOF
[Unit]
Description=Automatic keyboard layout switcher & local typing correction (retype)
After=graphical-session.target
PartOf=graphical-session.target

[Service]
Type=simple
Environment=RETYPE_MODELS_DIR=${INSTALL_DIR}/models
MemorySwapMax=0
ExecStart=${BIN_DIR}/retype run
Restart=on-failure
RestartSec=2

[Install]
WantedBy=graphical-session.target
EOF

  if command -v systemctl >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1; then
    echo "==> Enabling and starting retype.service"
    systemctl --user daemon-reload
    systemctl --user enable --now retype.service
    systemctl --user restart retype.service
    sleep 0.5
    "${BIN_DIR}/retype" status || true
  else
    echo "==> Installed retype ${TAG} to ${BIN_DIR}/retype (systemd user session not active)."
    echo "    Start manually with: ${BIN_DIR}/retype run"
  fi
else
  echo "==> Installed retype ${TAG} to ${BIN_DIR}/retype"
fi

case ":${PATH}:" in
  *":${BIN_DIR}:"*)
    ;;
  *)
    echo ""
    echo "Note: ${BIN_DIR} is not in your PATH yet. Open a new terminal or add:"
    echo "  export PATH=\"${BIN_DIR}:\$PATH\""
    ;;
esac

echo ""
echo "retype ${TAG} is ready!"
