#!/usr/bin/env bash
set -euo pipefail

DESKTOP_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_PY="$DESKTOP_DIR/.venv/bin/python"

if [[ ! -x "$VENV_PY" ]]; then
  echo "Sightline is not set up yet. Running setup_linux.sh first..."
  "$DESKTOP_DIR/setup_linux.sh"
fi

exec "$VENV_PY" -m sightline_desktop "$@"
