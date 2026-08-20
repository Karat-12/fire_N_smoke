#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="$ROOT_DIR/.venv"

log() {
  echo "[prepare] $*"
}

fail() {
  echo "[prepare] ERROR: $*" >&2
  exit 1
}

trap 'fail "Preparation failed."' ERR

log "Starting dataset preparation workflow"
log "Project root: $ROOT_DIR"

if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
  log "Using Python: $PYTHON_BIN"
else
  fail "Python3 is not available in PATH."
fi

if [ -d "$VENV_DIR" ]; then
  if [ -f "$VENV_DIR/bin/activate" ]; then
    log "Activating virtual environment: $VENV_DIR"
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
  else
    log "Virtual environment directory exists but activation script was not found; continuing with system Python."
  fi
fi

REQUIRED_PACKAGES=(
  "yaml"
  "numpy"
  "PIL"
  "torch"
)

for package in "${REQUIRED_PACKAGES[@]}"; do
  if ! python3 -c "import importlib.util; import sys; sys.exit(0 if importlib.util.find_spec('$package') else 1)" >/dev/null 2>&1; then
    fail "Required Python package '$package' is not installed."
  fi
done

SCRIPTS=(
  "$SCRIPT_DIR/check_dataset.py"
  "$SCRIPT_DIR/merge_dataset.py"
  "$SCRIPT_DIR/prepare_dataset.py"
  "$SCRIPT_DIR/validate_dataset.py"
  "$SCRIPT_DIR/verify_merged_dataset.py"
)

for script in "${SCRIPTS[@]}"; do
  if [ ! -f "$script" ]; then
    fail "Required script not found: $script"
  fi
done

for script in "${SCRIPTS[@]}"; do
  log "Running $(basename "$script")"
  python3 "$script"
  log "Completed $(basename "$script")"
  echo
 done

log "Dataset preparation completed successfully"
