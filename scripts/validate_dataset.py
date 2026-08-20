import argparse
import json
import logging
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image, UnidentifiedImageError
from rich.console import Console
from rich.table import Table

SUPPORTED_IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_EXTENSION = ".txt"
DEFAULT_DATASET_PATH = "dataset/merged"
DEFAULT_LOG_PATH = "outputs/logs/validate_dataset.log"
DEFAULT_METRICS_PATH = "outputs/metrics/validation_summary.json"


@dataclass(frozen=True)
class ValidateDatasetConfig:
    dataset_root: Path
    verbose: bool


@dataclass
class SplitValidation:
    split: str
    image_files: List[Path] = field(default_factory=list)
    label_files: List[Path] = field(default_factory=list)
    orphan_images: List[Path] = field(default_factory=list)
    orphan_labels: List[Path] = field(default_factory=list)
    positive_images: int = 0
    negative_images: int = 0
    fire_objects: int = 0
    smoke_objects: int = 0
    empty_labels: int = 0
    malformed_labels: int = 0
    unreadable_images: int = 0
    annotation_errors: List[str] = field(default_factory=list)


@dataclass
class ValidationSummary:
    train_images: int
    valid_images: int
    test_images: int
    fire_objects: int
    smoke_objects: int
    negative_images: int
    empty_labels: int
    malformed_labels: int
    unreadable_images: int
    missing_labels: int
    missing_images: int
    duplicate_filenames: int
    overall_status: str
    issues: List[Dict[str, str]]


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for dataset validation."""
    parser = argparse.ArgumentParser(
        description="Fast dataset validator for YOLO merged dataset."
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_PATH,
        help="Path to the merged dataset root directory.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging output.",
    )
    return parser.parse_args()


def configure_logger(log_path: Path, verbose: bool) -> logging.Logger:
    """Configure logger to output to console and file."""
    logger = logging.getLogger("validate_dataset")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def resolve_path(path_value: str, root: Path) -> Path:
    """Resolve a path string relative to the project root."""
    path = Path(path_value)
    return path if path.is_absolute() else root.joinpath(path).resolve()


def is_image_file(path: Path) -> bool:
    """Determine whether a path points to a supported image file."""
    return path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def list_files(directory: Path, extension: str) -> List[Path]:
    """List files in a directory matching the given extension."""
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == extension)


def list_image_files(directory: Path) -> List[Path]:
    """List supported image files in a directory."""
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir() if is_image_file(path))


def load_yaml_config(config_path: Path) -> Dict[str, Any]:
    """Load a YAML file into a dictionary."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required for dataset YAML validation. "
            "Install it with `pip install PyYAML`."
        ) from exc

    if not config_path.exists():
        raise FileNotFoundError(f"Dataset YAML configuration not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError(f"Dataset YAML at {config_path} must contain a mapping.")
    return raw


def validate_yaml_compatibility(dataset_root: Path, root: Path, logger: logging.Logger) -> None:
    """Validate that config/dataset.yaml is compatible with the merged dataset tree."""
    config_path = root / "config" / "dataset.yaml"
    yaml_config = load_yaml_config(config_path)
    logger.debug("Loaded YAML dataset configuration from %s", config_path)

    required_keys = {"train", "test", "nc", "names"}
    if not required_keys.issubset(yaml_config):
        missing = required_keys.difference(yaml_config.keys())
        raise ValueError(f"Dataset YAML is missing required keys: {sorted(missing)}")

    valid_key = "val" if "val" in yaml_config else "valid"
    if valid_key not in yaml_config:
        raise ValueError("Dataset YAML must contain either 'val' or 'valid'.")

    train_path = resolve_path(str(yaml_config["train"]), root)
    valid_path = resolve_path(str(yaml_config[valid_key]), root)
    test_path = resolve_path(str(yaml_config["test"]), root)

    expected_train = dataset_root / "train" / "images"
    expected_valid = dataset_root / "valid" / "images"
    expected_test = dataset_root / "test" / "images"

    if not expected_train.exists() or not expected_valid.exists() or not expected_test.exists():
        raise FileNotFoundError("Merged dataset split image folders are missing.")

    if train_path.resolve() != expected_train.resolve():
        raise ValueError(
            f"Dataset YAML 'train' path {train_path} does not match {expected_train}"
        )
    if valid_path.resolve() != expected_valid.resolve():
        raise ValueError(
            f"Dataset YAML '{valid_key}' path {valid_path} does not match {expected_valid}"
        )
    if test_path.resolve() != expected_test.resolve():
        raise ValueError(
            f"Dataset YAML 'test' path {test_path} does not match {expected_test}"
        )

    nc = yaml_config["nc"]
    names = yaml_config["names"]
    if not isinstance(nc, int) or nc <= 0:
        raise ValueError("Dataset YAML 'nc' must be a positive integer.")
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("Dataset YAML 'names' must be a list of strings.")
    if len(names) != nc:
        raise ValueError("Dataset YAML 'nc' value must equal the number of names.")

    logger.info("Dataset YAML is compatible with merged dataset structure.")


def validate_directory_structure(dataset_root: Path, logger: logging.Logger) -> Dict[str, Dict[str, Path]]:
    """Validate standard split directories and return their image/label paths."""
    splits: Dict[str, Dict[str, Path]] = {}
    for split in ("train", "valid", "test"):
        split_root = dataset_root / split
        images_dir = split_root / "images"
        labels_dir = split_root / "labels"
        if not split_root.exists() or not split_root.is_dir():
            raise FileNotFoundError(f"Missing split directory: {split_root}")
        if not images_dir.exists() or not images_dir.is_dir():
            raise FileNotFoundError(f"Missing images directory for split '{split}': {images_dir}")
        if not labels_dir.exists() or not labels_dir.is_dir():
            raise FileNotFoundError(f"Missing labels directory for split '{split}': {labels_dir}")
        logger.debug("Validated split structure for %s", split)
        splits[split] = {"images": images_dir, "labels": labels_dir}
    return splits


def validate_label_line(
    line: str,
    label_path: Path,
    line_number: int,
    num_classes: int,
) -> Tuple[Optional[int], Optional[int], Optional[str]]:
    """Validate a single YOLO label line and return counts or error."""
    parts = line.split()
    if len(parts) != 5:
        return None, None, f"{label_path}: line {line_number} must contain 5 values"

    try:
        class_id = int(parts[0])
    except ValueError:
        return None, None, f"{label_path}: line {line_number} class_id is not an integer"

    if class_id < 0 or class_id >= num_classes:
        return None, None, (
            f"{label_path}: line {line_number} class_id {class_id} is out of range [0, {num_classes - 1}]"
        )

    try:
        x_center, y_center, width, height = (float(value) for value in parts[1:])
    except ValueError:
        return None, None, f"{label_path}: line {line_number} contains non-numeric coordinates"

    if not 0.0 <= x_center <= 1.0:
        return None, None, f"{label_path}: line {line_number} x_center {x_center} out of [0, 1]"
    if not 0.0 <= y_center <= 1.0:
        return None, None, f"{label_path}: line {line_number} y_center {y_center} out of [0, 1]"
    if not 0.0 < width <= 1.0:
        return None, None, f"{label_path}: line {line_number} width {width} out of (0, 1]"
    if not 0.0 < height <= 1.0:
        return None, None, f"{label_path}: line {line_number} height {height} out of (0, 1]"

    if class_id == 0:
        return 1, 0, None
    if class_id == 1:
        return 0, 1, None
    return 0, 0, None


def read_image(image_path: Path) -> bool:
    """Check whether an image file is readable using Pillow."""
    try:
        with Image.open(image_path) as image:
            image.verify()
    except (UnidentifiedImageError, OSError, ValueError):
        return False
    return True


def scan_split(
    split: str,
    paths: Dict[str, Path],
    num_classes: int,
    logger: logging.Logger,
) -> SplitValidation:
    """Scan one split for file and annotation validation."""
    summary = SplitValidation(split=split)
    summary.image_files = list_image_files(paths["images"])
    summary.label_files = list_files(paths["labels"], LABEL_EXTENSION)

    image_stems = {path.stem for path in summary.image_files}
    label_stems = {path.stem for path in summary.label_files}

    summary.orphan_images = [path for path in summary.image_files if path.stem not in label_stems]
    summary.orphan_labels = [path for path in summary.label_files if path.stem not in image_stems]

    logger.debug(
        "%s split has %d images and %d labels.",
        split,
        len(summary.image_files),
        len(summary.label_files),
    )

    for image_path in summary.image_files:
        if not read_image(image_path):
            summary.unreadable_images += 1
            summary.annotation_errors.append(f"Unreadable image: {image_path}")

    for label_path in summary.label_files:
        if not label_path.exists():
            continue

        lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            summary.empty_labels += 1
            if label_path.stem in image_stems:
                summary.negative_images += 1
            continue

        valid_objects = 0
        for line_number, line in enumerate(lines, start=1):
            fire_count, smoke_count, error = validate_label_line(line, label_path, line_number, num_classes)
            if error:
                summary.malformed_labels += 1
                summary.annotation_errors.append(error)
                continue
            valid_objects += 1
            summary.fire_objects += fire_count or 0
            summary.smoke_objects += smoke_count or 0

        if valid_objects > 0:
            summary.positive_images += 1
        elif label_path.stem in image_stems:
            summary.negative_images += 1

    return summary


def detect_duplicate_filenames(splits: List[SplitValidation]) -> List[str]:
    """Detect duplicate image filenames across splits."""
    name_counts: Dict[str, int] = {}
    for split in splits:
        for image_path in split.image_files:
            key = image_path.name.casefold()
            name_counts[key] = name_counts.get(key, 0) + 1
    return [name for name, count in name_counts.items() if count > 1]


def compile_summary(
    split_results: Dict[str, SplitValidation],
    duplicates: List[str],
) -> ValidationSummary:
    """Compile an overall validation summary."""
    train_images = len(split_results["train"].image_files)
    valid_images = len(split_results["valid"].image_files)
    test_images = len(split_results["test"].image_files)
    fire_objects = split_results["train"].fire_objects + split_results["valid"].fire_objects + split_results["test"].fire_objects
    smoke_objects = split_results["train"].smoke_objects + split_results["valid"].smoke_objects + split_results["test"].smoke_objects
    negative_images = split_results["train"].negative_images + split_results["valid"].negative_images + split_results["test"].negative_images
    empty_labels = split_results["train"].empty_labels + split_results["valid"].empty_labels + split_results["test"].empty_labels
    malformed_labels = split_results["train"].malformed_labels + split_results["valid"].malformed_labels + split_results["test"].malformed_labels
    unreadable_images = split_results["train"].unreadable_images + split_results["valid"].unreadable_images + split_results["test"].unreadable_images
    missing_labels = len(split_results["train"].orphan_images) + len(split_results["valid"].orphan_images) + len(split_results["test"].orphan_images)
    missing_images = len(split_results["train"].orphan_labels) + len(split_results["valid"].orphan_labels) + len(split_results["test"].orphan_labels)

    issues: List[Dict[str, str]] = []
    for split_name, split in split_results.items():
        for image_path in split.orphan_images:
            issues.append({"type": "missing_label", "split": split_name, "path": str(image_path)})
        for label_path in split.orphan_labels:
            issues.append({"type": "missing_image", "split": split_name, "path": str(label_path)})
        for error in split.annotation_errors:
            issues.append({"type": "annotation_error", "split": split_name, "message": error})

    overall_status = "PASS"
    if missing_labels or missing_images or malformed_labels or unreadable_images:
        overall_status = "FAIL"

    if duplicates:
        issues.append({"type": "duplicate_filename", "message": ", ".join(sorted(duplicates))})

    return ValidationSummary(
        train_images=train_images,
        valid_images=valid_images,
        test_images=test_images,
        fire_objects=fire_objects,
        smoke_objects=smoke_objects,
        negative_images=negative_images,
        empty_labels=empty_labels,
        malformed_labels=malformed_labels,
        unreadable_images=unreadable_images,
        missing_labels=missing_labels,
        missing_images=missing_images,
        duplicate_filenames=len(duplicates),
        overall_status=overall_status,
        issues=issues,
    )


def save_validation_summary(output_path: Path, summary: ValidationSummary) -> None:
    """Save validation summary to a JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(summary), handle, indent=2)


def render_summary_tables(summary: ValidationSummary) -> Table:
    """Render a Rich summary table for overall dataset validation."""
    table = Table(title="Dataset Validation Summary")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", style="white")

    table.add_row("Overall status", summary.overall_status)
    table.add_row("Train images", str(summary.train_images))
    table.add_row("Valid images", str(summary.valid_images))
    table.add_row("Test images", str(summary.test_images))
    table.add_row("Fire objects", str(summary.fire_objects))
    table.add_row("Smoke objects", str(summary.smoke_objects))
    table.add_row("Negative images", str(summary.negative_images))
    table.add_row("Empty label files", str(summary.empty_labels))
    table.add_row("Malformed labels", str(summary.malformed_labels))
    table.add_row("Unreadable images", str(summary.unreadable_images))
    table.add_row("Missing labels", str(summary.missing_labels))
    table.add_row("Missing images", str(summary.missing_images))
    table.add_row("Duplicate filenames", str(summary.duplicate_filenames))
    return table


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    args = parse_arguments()
    config = ValidateDatasetConfig(
        dataset_root=resolve_path(args.dataset, project_root),
        verbose=args.verbose,
    )

    logger = configure_logger(project_root / DEFAULT_LOG_PATH, config.verbose)
    console = Console()
    logger.info("Starting fast dataset validation for %s", config.dataset_root)

    try:
        validate_yaml_compatibility(config.dataset_root, project_root, logger)
        split_dirs = validate_directory_structure(config.dataset_root, logger)

        split_results: Dict[str, SplitValidation] = {}
        for split_name, paths in split_dirs.items():
            split_results[split_name] = scan_split(split_name, paths, num_classes=2, logger=logger)

        duplicate_names = detect_duplicate_filenames(list(split_results.values()))
        if duplicate_names:
            logger.warning(
                "Detected duplicate image filenames across splits: %s",
                ", ".join(sorted(duplicate_names)),
            )

        summary = compile_summary(split_results, duplicate_names)
        save_validation_summary(project_root / DEFAULT_METRICS_PATH, summary)

        console.print(render_summary_tables(summary))
        if summary.overall_status == "FAIL":
            logger.error("Dataset validation failed.")
            return 1

        logger.info("Dataset validation passed.")
        return 0

    except Exception as exc:
        logger.exception("Fast dataset validation encountered an error: %s", exc)
        console.print("[bold red]Dataset validation failed due to an exception. See logs for details.[/]")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
