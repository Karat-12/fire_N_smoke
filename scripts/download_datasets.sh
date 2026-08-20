#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RAW_DIR="$ROOT_DIR/dataset/raw"
PROCESSED_DIR="$ROOT_DIR/dataset/processed"
DOWNLOAD_DIR="$ROOT_DIR/dataset/downloads"

log() {
  echo "[download_datasets] $*"
}

fail() {
  echo "[download_datasets] ERROR: $*" >&2
  exit 1
}

trap 'echo "[download_datasets] ERROR: An unexpected error occurred while processing datasets." >&2; exit 1' ERR

require_tool() {
  local tool="$1"
  if ! command -v "$tool" >/dev/null 2>&1; then
    fail "Required tool '$tool' is not installed or not available in PATH."
  fi
}

ensure_directory() {
  local dir_path="$1"
  mkdir -p "$dir_path"
}

download_file() {
  local url="$1"
  local destination="$2"
  local temp_file="$destination.part"

  if command -v wget >/dev/null 2>&1; then
    wget -O "$temp_file" "$url"
  elif command -v curl >/dev/null 2>&1; then
    curl -L -o "$temp_file" "$url"
  else
    fail "Neither wget nor curl is available to download datasets."
  fi

  mv "$temp_file" "$destination"
}

extract_archive() {
  local archive_path="$1"
  local target_dir="$2"
  local archive_type="$3"

  log "Extracting archive: $(basename "$archive_path")"
  case "$archive_type" in
    zip)
      unzip -q "$archive_path" -d "$target_dir"
      ;;
    tar.gz)
      tar -xzf "$archive_path" -C "$target_dir"
      ;;
    *)
      fail "Unsupported archive type '$archive_type'."
      ;;
  esac

  if [ ! -d "$target_dir" ] || [ -z "$(find "$target_dir" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]; then
    fail "Extraction failed or produced no contents for '$target_dir'."
  fi
}

count_files() {
  local dir_path="$1"
  find "$dir_path" -type f 2>/dev/null | wc -l | tr -d ' '
}

main() {
  log "Starting dataset download preparation"
  log "Workspace root: $ROOT_DIR"

  require_tool wget
  require_tool curl
  require_tool unzip
  require_tool tar
  require_tool python3

  ensure_directory "$RAW_DIR"
  ensure_directory "$PROCESSED_DIR"
  ensure_directory "$DOWNLOAD_DIR"

  local datasets=(
    "fire_smoke_caloocan|https://example.com/replace-with-fire-smoke-caloocan-url.zip|zip"
    "fire_smoke_o4uhv|https://example.com/replace-with-fire-smoke-o4uhv-url.tar.gz|tar.gz"
    "fire_smoke_using_yolo|https://example.com/replace-with-fire-smoke-using-yolo-url.zip|zip"
  )

  local dataset_name=""
  local dataset_url=""
  local archive_type=""
  local archive_name=""
  local archive_path=""
  local target_dir=""

  for dataset_spec in "${datasets[@]}"; do
    IFS='|' read -r dataset_name dataset_url archive_type <<< "$dataset_spec"
    target_dir="$RAW_DIR/$dataset_name"
    archive_name="$(basename "$dataset_url")"
    archive_path="$DOWNLOAD_DIR/$archive_name"

    if [ -d "$target_dir" ] && [ -n "$(find "$target_dir" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]; then
      log "Skipping dataset '$dataset_name' because it already exists at $target_dir"
      continue
    fi

    log "Preparing dataset '$dataset_name'"
    if [ -f "$archive_path" ]; then
      log "Using existing archive: $archive_path"
    else
      log "Downloading $dataset_url"
      download_file "$dataset_url" "$archive_path"
    fi

    if [ ! -f "$archive_path" ]; then
      fail "Download did not produce archive '$archive_path'."
    fi

    ensure_directory "$target_dir"
    extract_archive "$archive_path" "$target_dir" "$archive_type"
    log "Dataset '$dataset_name' extracted successfully"
  done

  log "Dataset preparation complete"
  echo
  log "Final dataset summary:"
  for dataset_dir in "$RAW_DIR"/*; do
    if [ -d "$dataset_dir" ]; then
      local dataset_label="$(basename "$dataset_dir")"
      local file_count
      file_count="$(count_files "$dataset_dir")"
      echo "  - $dataset_label: $file_count files"
    fi
  done
}

main "$@"
