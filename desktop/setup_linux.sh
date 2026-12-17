#!/usr/bin/env bash
set -euo pipefail

# Sightline installer for Linux (X11 & Wayland)
# Usage:
#   ./desktop/setup_linux.sh           # Standard CPU ONNX Runtime (fast XNNPACK/OpenMP)
#   ./desktop/setup_linux.sh --cuda    # NVIDIA CUDA GPU ONNX Runtime
#   ./desktop/setup_linux.sh --no-desktop-entry

USE_CUDA=0
INSTALL_DESKTOP_ENTRY=1

for arg in "$@"; do
  case "$arg" in
    --cuda) USE_CUDA=1 ;;
    --no-desktop-entry) INSTALL_DESKTOP_ENTRY=0 ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

DESKTOP_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$DESKTOP_DIR/.venv"

PYTHON_BIN=""
for cand in python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"; then
      PYTHON_BIN="$cand"
      break
    fi
  fi
done

if [[ -z "$PYTHON_BIN" ]]; then
  echo "Error: Python 3.10+ is required. Install python3 and python3-venv via your package manager." >&2
  exit 1
fi

echo "==> Using $("$PYTHON_BIN" --version) ($PYTHON_BIN)"

# Inherit system site-packages when python3-gi (AT-SPI2 accessibility) is installed system-wide.
VENV_ARGS=()
if "$PYTHON_BIN" -c "import gi" >/dev/null 2>&1; then
  echo "==> Detected system PyGObject (gi) — enabling --system-site-packages for Linux AT-SPI2 UI snapping"
  VENV_ARGS+=(--system-site-packages)
fi

if [[ ! -d "$VENV_DIR" ]]; then
  echo "==> Creating virtual environment at $VENV_DIR..."
  "$PYTHON_BIN" -m venv "${VENV_ARGS[@]}" "$VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"
VENV_PIP="$VENV_DIR/bin/pip"

echo "==> Upgrading pip..."
"$VENV_PY" -m pip install --upgrade pip

echo "==> Installing Sightline Linux dependencies..."
"$VENV_PIP" install -r "$DESKTOP_DIR/requirements-linux.txt"

if [[ "$USE_CUDA" -eq 1 ]]; then
  echo "==> Switching ONNX Runtime to NVIDIA CUDA GPU (onnxruntime-gpu)..."
  "$VENV_PIP" uninstall -y onnxruntime || true
  "$VENV_PIP" install "onnxruntime-gpu>=1.18.0"
fi

echo "==> Installing sightline-desktop package..."
"$VENV_PIP" install --no-deps -e "$DESKTOP_DIR"

echo "==> Downloading & verifying Sightline ONNX gaze ensemble + MediaPipe FaceLandmarker..."
"$VENV_PY" -m sightline_desktop --download-models

ASSETS_DIR="$DESKTOP_DIR/assets"
QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}" "$VENV_PY" -m sightline_desktop --export-icons "$ASSETS_DIR" || true

if [[ "$INSTALL_DESKTOP_ENTRY" -eq 1 ]]; then
  ICON_DIR="$HOME/.local/share/icons/hicolor/256x256/apps"
  APPS_DIR="$HOME/.local/share/applications"
  mkdir -p "$ICON_DIR" "$APPS_DIR"
  if [[ -f "$ASSETS_DIR/sightline.png" ]]; then
    cp "$ASSETS_DIR/sightline.png" "$ICON_DIR/sightline.png"
  fi
  cat > "$APPS_DIR/sightline.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Sightline
Comment=Webcam eye tracker with ONNX neural ensemble & Bayesian screen-content fusion
Exec=$DESKTOP_DIR/run_linux.sh
Icon=sightline
Terminal=false
Categories=Utility;Accessibility;
StartupNotify=true
DESKTOP
  echo "==> Installed desktop launcher: $APPS_DIR/sightline.desktop"
fi

if ! "$VENV_PY" -c "import gi; gi.require_version('Atspi', '2.0'); from gi.repository import Atspi" >/dev/null 2>&1; then
  echo ""
  echo "Note: Optional Linux AT-SPI2 UI snapping bindings were not found."
  echo "To enable native UI element snapping (buttons, links, tabs), install:"
  echo "  Ubuntu/Debian: sudo apt install python3-gi gir1.2-atspi-2.0"
  echo "  Fedora:        sudo dnf install python3-gobject at-spi2-core"
  echo "  Arch Linux:    sudo pacman -S python-gobject at-spi2-core"
fi

echo ""
echo "Sightline for Linux is ready!"
echo "Launch via your application menu ('Sightline') or run: ./desktop/run_linux.sh"
