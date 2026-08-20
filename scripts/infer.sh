#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
INFER_SCRIPT="$ROOT_DIR/src/infer.py"
VENV_DIR="$ROOT_DIR/.venv"

log() {
  echo "[infer] $*"
}

fail() {
  echo "[infer] ERROR: $*" >&2
  exit 1
}

trap 'fail "Inference failed."' ERR

log "Starting inference workflow"
log "Project root: $ROOT_DIR"

if command -v python3 >/dev/null 2>&1; then
  log "Using Python: $(command -v python3)"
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

if [ ! -f "$INFER_SCRIPT" ]; then
  fail "Inference script not found: $INFER_SCRIPT"
fi

if [ $# -eq 0 ]; then
  log "No command-line arguments were provided; running inference with defaults if supported by src/infer.py"
fi

log "Executing inference"
python3 "$INFER_SCRIPT" "$@"

log "Inference completed successfully"
