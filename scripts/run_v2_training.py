#!/usr/bin/env python3
"""Run the complete V2 hazard-feature extraction and classifier-training pipeline."""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXTRACT_SCRIPT = PROJECT_ROOT / "scripts" / "extract_hazard_features.py"
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "train_hazard.py"
DATASET_ROOT = PROJECT_ROOT / "dataset" / "merged"
NEGATIVE_DIR = PROJECT_ROOT / "dataset" / "negatives"
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
REQUIRED_NEGATIVE_CATEGORIES = {"cigarette", "dust", "gas_stove", "steam", "welding"}
REQUIRED_MODULES = {"torch": "torch", "ultralytics": "ultralytics", "opencv-python": "cv2", "numpy": "numpy", "PyYAML": "yaml", "scikit-learn": "sklearn"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run V2 extraction followed by hazard-classifier training.")
    parser.add_argument("--batch-size", type=int, default=16, help="YOLO inference batch size (default: 16).")
    parser.add_argument("--progress-every", type=int, default=500, help="Print extraction progress every N source images (default: 500).")
    parser.add_argument("--dry-run", action="store_true", help="Validate configuration and print commands without extracting or training.")
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def check_environment() -> None:
    require(sys.version_info >= (3, 10), f"Python 3.10 or newer is required; found {sys.version.split()[0]}.")
    missing = [package for package, module in REQUIRED_MODULES.items() if importlib.util.find_spec(module) is None]
    require(not missing, "Required Python packages are missing: " + ", ".join(missing))
    import torch
    if torch.cuda.is_available():
        print(f"Detected device: CUDA GPU — {torch.cuda.get_device_name(0)}")
    else:
        print("Detected device: CPU (CUDA/GPU unavailable; extraction will use CPU).")


def check_inputs() -> list[Path]:
    require(EXTRACT_SCRIPT.is_file(), f"Extraction script not found: {EXTRACT_SCRIPT}")
    require(TRAIN_SCRIPT.is_file(), f"Training script not found: {TRAIN_SCRIPT}")
    require(DATASET_ROOT.is_dir(), f"Merged dataset directory not found: {DATASET_ROOT}")
    require(MODEL_PATH.is_file(), f"YOLO model not found: {MODEL_PATH}")
    require(NEGATIVE_DIR.is_dir(), f"Negative archive directory not found: {NEGATIVE_DIR}")
    archives = sorted(NEGATIVE_DIR.glob("*.zip"))
    require(archives, f"No negative ZIP archives found in: {NEGATIVE_DIR}")
    categories = set()
    for archive in archives:
        require(zipfile.is_zipfile(archive), f"Negative archive is not a readable ZIP file: {archive}")
        category = archive.stem.lower().replace(" ", "_").replace("-", "_")
        categories.add("welding" if category.startswith("welding") else category)
    missing = sorted(REQUIRED_NEGATIVE_CATEGORIES - categories)
    require(not missing, "Required negative ZIP categories are missing: " + ", ".join(missing) + ". Expected cigarette, dust, gas_stove, steam, and welding archives in " + str(NEGATIVE_DIR))
    return archives


def display_command(command: Sequence[str]) -> str:
    return shlex.join([str(part) for part in command])


def run_stage(name: str, command: list[str]) -> None:
    command_text = display_command(command)
    print(f"Running: {command_text}")
    try:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    except subprocess.CalledProcessError as error:
        print(f"ERROR: {name} failed with exit code {error.returncode}.", file=sys.stderr)
        print(f"Command: {command_text}", file=sys.stderr)
        raise SystemExit(error.returncode) from error
    except OSError as error:
        print(f"ERROR: {name} could not be started: {error}", file=sys.stderr)
        print(f"Command: {command_text}", file=sys.stderr)
        raise SystemExit(1) from error


def main() -> int:
    args = parse_args()
    try:
        require(args.batch_size > 0, "--batch-size must be greater than zero.")
        require(args.progress_every > 0, "--progress-every must be greater than zero.")
        print("[1/3] Environment and dataset checks")
        check_environment()
        archives = check_inputs()
    except RuntimeError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        print("Command: preflight checks (no subprocess started)", file=sys.stderr)
        return 1

    extraction_command = [sys.executable, "scripts/extract_hazard_features.py", "--model", "models/best.pt", "--negative-source", "dataset/negatives", "--output", "outputs/hazard_dataset", "--batch-size", str(args.batch_size), "--progress-every", str(args.progress_every)]
    training_command = [sys.executable, "scripts/train_hazard.py", "--feature-file", "outputs/hazard_dataset/hazard_features.csv", "--output-dir", "outputs/hazard_model"]
    print(f"Negative ZIPs: {len(archives)} | Batch size: {args.batch_size} | Progress interval: {args.progress_every}")
    if args.dry_run:
        print("DRY RUN: no extraction or training was started.")
        print("[2/3] Hazard feature extraction")
        print(f"Would run: {display_command(extraction_command)}")
        print("[3/3] Hazard classifier training")
        print(f"Would run: {display_command(training_command)}")
        print("DONE")
        return 0
    print("[2/3] Hazard feature extraction")
    run_stage("Hazard feature extraction", extraction_command)
    print("[3/3] Hazard classifier training")
    run_stage("Hazard classifier training", training_command)
    print("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
