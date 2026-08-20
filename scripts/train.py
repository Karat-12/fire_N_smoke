import argparse
import json
import logging
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import torch
import ultralytics
import yaml
from ultralytics import YOLO


def setup_logger() -> logging.Logger:
    """Create and configure the application logger."""
    logger = logging.getLogger("fire_smoke_train")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train the Fire & Smoke YOLO model with Ultralytics."
    )
    parser.add_argument(
        "--config",
        default="config/train.yaml",
        help="Path to the training configuration YAML.",
    )
    parser.add_argument("--epochs", type=int, help="Override number of epochs.")
    parser.add_argument("--batch", type=int, help="Override batch size.")
    parser.add_argument("--imgsz", type=int, help="Override image size.")
    parser.add_argument(
        "--device",
        default="auto",
        help="Device to use for training (auto, cuda, cpu, cuda:0, etc.).",
    )
    parser.add_argument("--workers", type=int, help="Override number of data loader workers.")
    parser.add_argument("--model", help="YOLO model name or weights path.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the last checkpoint.",
    )
    parser.add_argument("--save-dir", help="Override output save directory.")
    parser.add_argument("--run-name", help="Override the training run name.")
    return parser.parse_args()


def load_yaml(path: Path, logger: logging.Logger) -> Dict[str, Any]:
    """Load YAML content from a path and ensure it is a dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML format in {path}. Expected a mapping.")

    logger.info("Loaded YAML configuration: %s", path)
    return data


def resolve_path(value: Union[str, Path, None], base_path: Path, name: str) -> Path:
    """Resolve a path value relative to a base path."""
    if not value:
        raise ValueError(f"Missing required configuration entry: {name}")
    path = Path(value)
    return path if path.is_absolute() else base_path.joinpath(path).resolve()


def resolve_device(requested_device: str, logger: logging.Logger) -> str:
    """Resolve the device string and fallback to CPU if CUDA is unavailable."""
    normalized = requested_device.strip().lower() if requested_device else "auto"
    if normalized == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if normalized.startswith("cuda"):
        if torch.cuda.is_available():
            return normalized
        logger.warning(
            "CUDA was requested (%s) but is not available. Falling back to CPU.",
            requested_device,
        )
        return "cpu"

    return normalized


def validate_dataset_yaml(dataset_yaml: Dict[str, Any], dataset_path: Path, logger: logging.Logger) -> None:
    """Validate dataset YAML structure and the referenced image folders."""
    required_keys = {"nc", "names"}
    if not required_keys.issubset(dataset_yaml):
        missing = required_keys.difference(dataset_yaml)
        raise ValueError(f"Missing required keys in {dataset_path}: {sorted(missing)}")

    names = dataset_yaml["names"]
    if not isinstance(names, Sequence) or isinstance(names, str):
        raise ValueError(f"Dataset names must be a sequence in {dataset_path}.")

    num_classes = dataset_yaml["nc"]
    if not isinstance(num_classes, int):
        raise ValueError(f"Dataset nc must be an integer in {dataset_path}.")
    if num_classes != len(names):
        raise ValueError(
            f"Class count mismatch in {dataset_path}: nc={num_classes} but names has {len(names)} entries."
        )

    image_keys = ["train", "val", "valid", "test"]
    dataset_dir = dataset_path.parent
    resolved_images = {}
    for key in ("train", "val", "valid", "test"):
        if key in dataset_yaml:
            resolved_images[key] = resolve_path(dataset_yaml[key], dataset_dir, key)

    if "train" not in resolved_images:
        raise ValueError(f"Dataset YAML {dataset_path} must contain a 'train' folder path.")
    if "test" not in resolved_images:
        raise ValueError(f"Dataset YAML {dataset_path} must contain a 'test' folder path.")
    if "val" not in resolved_images and "valid" not in resolved_images:
        raise ValueError(f"Dataset YAML {dataset_path} must contain a 'val' or 'valid' folder path.")

    validation_key = "val" if "val" in resolved_images else "valid"
    required_folders = {
        "train": resolved_images["train"],
        "valid": resolved_images[validation_key],
        "test": resolved_images["test"],
    }

    for label, folder in required_folders.items():
        if not folder.exists() or not folder.is_dir():
            raise FileNotFoundError(
                f"Dataset {label} image folder not found: {folder}. "
                f"Check paths in {dataset_path}."
            )
        logger.info("Validated %s folder: %s", label, folder)

    dataset_yaml["train_images"] = str(required_folders["train"])
    dataset_yaml["valid_images"] = str(required_folders["valid"])
    dataset_yaml["test_images"] = str(required_folders["test"])


def get_training_summary_object(result: Any) -> Dict[str, Optional[float]]:
    """Extract training metrics from the Ultralytics result object."""
    summary: Dict[str, Optional[float]] = {
        "best_map50": None,
        "best_map50_95": None,
        "precision": None,
        "recall": None,
    }

    if result is None:
        return summary

    metrics = None
    if hasattr(result, "metrics"):
        metrics = getattr(result, "metrics")
    elif isinstance(result, dict):
        metrics = result.get("metrics")

    if isinstance(metrics, dict):
        summary["best_map50"] = metrics.get("map50") or metrics.get("mAP@0.5")
        summary["best_map50_95"] = metrics.get("map50_95") or metrics.get("mAP@0.5:0.95")
        summary["precision"] = metrics.get("precision") or metrics.get("P")
        summary["recall"] = metrics.get("recall") or metrics.get("R")
        return summary

    if isinstance(metrics, (list, tuple)) and metrics:
        try:
            summary["best_map50"] = float(metrics[2])
            summary["best_map50_95"] = float(metrics[3])
            summary["precision"] = float(metrics[0])
            summary["recall"] = float(metrics[1])
        except (TypeError, ValueError, IndexError):
            pass
        return summary

    for key in ("map50", "map50_95", "precision", "recall", "P", "R"):
        value = getattr(result, key, None)
        if value is not None:
            normalized_key = "best_map50" if key in {"map50", "P"} and key == "map50" else None
    return summary


def find_checkpoint_path(run_dir: Path, file_name: str) -> Optional[Path]:
    """Find a checkpoint file in the run weights folder."""
    candidate = run_dir / "weights" / file_name
    if candidate.exists():
        return candidate
    return None


def load_training_result(raw_result: Any) -> Any:
    """Normalize the result returned by the Ultralytics train method."""
    if raw_result is None:
        return None
    if isinstance(raw_result, (list, tuple)) and raw_result:
        return raw_result[0]
    return raw_result


def set_random_seed(seed: int = 42) -> None:
    """Set a deterministic random seed for reproducible training setup."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_training_artifacts(run_dir: Path, logger: logging.Logger) -> None:
    """Verify that expected training artifacts are present."""
    expected_patterns = [
        "events.out.tfevents.*",
        "confusion_matrix.png",
        "pr_curve.png",
        "f1_curve.png",
        "results.csv",
        "results.png",
    ]

    found_expected = []
    for pattern in expected_patterns:
        if pattern.endswith("*"):
            matched = list(run_dir.rglob(pattern))
            found_expected.extend(matched)
        else:
            matched = list(run_dir.rglob(pattern))
            found_expected.extend(matched)

    if not found_expected:
        logger.warning("No expected training artifacts were found in %s", run_dir)
        return

    logger.info("Verified training artifacts in %s", run_dir)
    for file_path in found_expected:
        logger.info("Artifact present: %s", file_path)


def ensure_directory(path: Path) -> None:
    """Ensure a directory exists, creating it if necessary."""
    path.mkdir(parents=True, exist_ok=True)


def format_duration(seconds: float) -> str:
    """Format seconds as a human-readable duration."""
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}h {minutes:d}m {seconds:d}s"


def write_json_summary(path: Path, payload: Dict[str, Any], logger: logging.Logger) -> None:
    """Write a JSON summary file."""
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    logger.info("Saved training summary JSON to %s", path)


def main() -> int:
    logger = setup_logger()
    repo_root = Path(__file__).resolve().parents[1]

    try:
        args = parse_args()
        train_config_path = resolve_path(args.config, repo_root, "train config")
        train_config = load_yaml(train_config_path, logger)

        dataset_yaml_path = resolve_path(train_config.get("data"), repo_root, "data")
        dataset_config = load_yaml(dataset_yaml_path, logger)
        validate_dataset_yaml(dataset_config, dataset_yaml_path, logger)

        model_name = args.model or train_config.get("model", "yolo11n.pt")
        epochs = args.epochs if args.epochs is not None else int(train_config.get("epochs", 100))
        batch_size = args.batch if args.batch is not None else int(train_config.get("batch", 8))
        imgsz = args.imgsz if args.imgsz is not None else int(train_config.get("imgsz", 640))
        workers = args.workers if args.workers is not None else int(train_config.get("workers", 4))
        patience = int(train_config.get("patience", 20))
        cache = train_config.get("cache", True)
        amp = bool(train_config.get("amp", True))
        save_dir = resolve_path(args.save_dir or train_config.get("save_dir", "outputs/runs"), repo_root, "save_dir")
        run_name = args.run_name or train_config.get("run_name", "yolo11n")
        resume = args.resume or bool(train_config.get("resume", False))

        device = resolve_device(args.device, logger)
        cuda_available = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else "N/A"

        set_random_seed(42)
        ensure_directory(save_dir)

        logger.info("Python version: %s", sys.version.split()[0])
        logger.info("PyTorch version: %s", torch.__version__)
        logger.info("Ultralytics version: %s", ultralytics.__version__)
        logger.info("CUDA available: %s", cuda_available)
        logger.info("GPU name: %s", gpu_name)
        logger.info("Dataset YAML: %s", dataset_yaml_path)
        logger.info("Train images: %s", dataset_config["train_images"])
        logger.info("Valid images: %s", dataset_config["valid_images"])
        logger.info("Test images: %s", dataset_config["test_images"])
        logger.info("Number of classes: %s", dataset_config["nc"])
        logger.info("Class names: %s", dataset_config["names"])
        logger.info("Output project directory: %s", save_dir.resolve())
        logger.info("Model: %s", model_name)
        logger.info("Epochs: %s", epochs)
        logger.info("Batch size: %s", batch_size)
        logger.info("Image size: %s", imgsz)
        logger.info("Device: %s", device)
        logger.info("Workers: %s", workers)
        logger.info("Patience: %s", patience)
        logger.info("Cache: %s", cache)
        logger.info("AMP: %s", amp)
        logger.info("Resume: %s", resume)

        model = YOLO(model_name)
        start_time = time.time()
        raw_result = model.train(
            data=str(dataset_yaml_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch_size,
            device=device,
            workers=workers,
            patience=patience,
            cache=cache,
            amp=amp,
            project=str(save_dir),
            name=run_name,
            save=True,
            plots=True,
            val=True,
            verbose=True,
            deterministic=False,
            exist_ok=True,
            resume=resume,
        )
        elapsed_seconds = time.time() - start_time

        result = load_training_result(raw_result)
        metrics = get_training_summary_object(result)

        run_dir = save_dir / run_name
        best_checkpoint = find_checkpoint_path(run_dir, "best.pt")
        last_checkpoint = find_checkpoint_path(run_dir, "last.pt")

        if best_checkpoint is None:
            raise FileNotFoundError(f"Expected best checkpoint not found in {run_dir / 'weights'}")

        models_dir = repo_root / "models"
        ensure_directory(models_dir)

        best_model_copy = models_dir / "best.pt"
        last_model_copy = models_dir / "last.pt"

        shutil.copy2(best_checkpoint, best_model_copy)
        logger.info("Copied best checkpoint to %s", best_model_copy)

        if last_checkpoint is not None:
            shutil.copy2(last_checkpoint, last_model_copy)
            logger.info("Copied last checkpoint to %s", last_model_copy)
        else:
            logger.warning("Last checkpoint not found, skipping copy to models/last.pt")

        onnx_export_path = models_dir / "best.onnx"
        model = YOLO(str(best_model_copy))
        model.export(format="onnx", imgsz=imgsz, device=device, file=str(onnx_export_path))
        logger.info("Exported best model to ONNX: %s", onnx_export_path)

        validate_training_artifacts(run_dir, logger)

        summary_path = repo_root / "outputs" / "metrics" / "training_summary.json"
        summary_payload = {
            "python_version": sys.version.split()[0],
            "pytorch_version": torch.__version__,
            "ultralytics_version": ultralytics.__version__,
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
            "dataset_yaml": str(dataset_yaml_path),
            "train_images": dataset_config["train_images"],
            "valid_images": dataset_config["valid_images"],
            "test_images": dataset_config["test_images"],
            "nc": dataset_config["nc"],
            "names": dataset_config["names"],
            "model": model_name,
            "epochs": epochs,
            "batch_size": batch_size,
            "imgsz": imgsz,
            "device": device,
            "workers": workers,
            "patience": patience,
            "cache": cache,
            "amp": amp,
            "resume": resume,
            "project_directory": str(save_dir.resolve()),
            "run_directory": str(run_dir.resolve()),
            "best_checkpoint": str(best_checkpoint) if best_checkpoint else None,
            "last_checkpoint": str(last_checkpoint) if last_checkpoint else None,
            "training_time_seconds": round(elapsed_seconds, 2),
            "training_time": format_duration(elapsed_seconds),
            "best_map50": metrics["best_map50"],
            "best_map50_95": metrics["best_map50_95"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
        }
        write_json_summary(summary_path, summary_payload, logger)

        logger.info("Training completed in %s", format_duration(elapsed_seconds))
        logger.info("Best checkpoint: %s", best_checkpoint or "Not found")
        logger.info("Last checkpoint: %s", last_checkpoint or "Not found")
        logger.info("Best mAP50: %s", metrics["best_map50"])
        logger.info("Best mAP50-95: %s", metrics["best_map50_95"])
        logger.info("Precision: %s", metrics["precision"])
        logger.info("Recall: %s", metrics["recall"])
        return 0

    except FileNotFoundError as exc:
        logger.error("File error: %s", exc)
    except ValueError as exc:
        logger.error("Configuration error: %s", exc)
    except Exception as exc:
        logger.exception("Unexpected error: %s", exc)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
