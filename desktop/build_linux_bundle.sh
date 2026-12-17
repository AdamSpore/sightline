#!/usr/bin/env bash
set -euo pipefail

DESKTOP_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="$DESKTOP_DIR/.venv/bin/python"
VENV_PIP="$DESKTOP_DIR/.venv/bin/pip"

if [[ ! -x "$VENV_PY" ]]; then
  "$DESKTOP_DIR/setup_linux.sh" --no-desktop-entry
fi

echo "==> Installing PyInstaller..."
"$VENV_PIP" install "pyinstaller>=6.6.0"

MODELS_DIR="$DESKTOP_DIR/models"
echo "==> Ensuring verified models are staged in $MODELS_DIR..."
"$VENV_PY" -m sightline_desktop --download-models --models-dir "$MODELS_DIR"

ASSETS_DIR="$DESKTOP_DIR/assets"
QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}" "$VENV_PY" -m sightline_desktop --export-icons "$ASSETS_DIR" || true

cd "$DESKTOP_DIR"
echo "==> Building standalone Linux bundle via PyInstaller..."
"$VENV_PY" -m PyInstaller --noconfirm --clean sightline.spec

echo "Built standalone Linux bundle -> $DESKTOP_DIR/dist/Sightline/Sightline"
