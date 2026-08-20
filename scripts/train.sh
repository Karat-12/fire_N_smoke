#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TRAIN_SCRIPT="$SCRIPT_DIR/train.py"
VENV_DIR="$ROOT_DIR/.venv"

log() {
  echo "[train] $*"
}

fail() {
  echo "[train] ERROR: $*" >&2
  exit 1
}

trap 'fail "Training failed."' ERR

log "Starting YOLO11 training workflow"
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
    log "Virtual environment directory exists but activation script not found; continuing with system Python."
  fi
fi

if [ ! -f "$TRAIN_SCRIPT" ]; then
  fail "Training script not found: $TRAIN_SCRIPT"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  log "GPU information:"
  nvidia-smi || true
else
  log "nvidia-smi not available; skipping GPU information output."
fi

log "Training started at $(date '+%Y-%m-%d %H:%M:%S %Z')"

python3 "$TRAIN_SCRIPT"

log "Training finished at $(date '+%Y-%m-%d %H:%M:%S %Z')"
