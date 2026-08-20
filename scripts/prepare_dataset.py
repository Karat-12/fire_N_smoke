import argparse
import csv
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import yaml
from rich.console import Console
from rich.table import Table

SUPPORTED_IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VALID_LABEL_EXTENSION = ".txt"


@dataclass(frozen=True)
class PrepareDatasetConfig:
    dataset_root: Path
    output_root: Path
    verbose: bool


@dataclass
class SplitStatistics:
    split: str
    images: List[Path] = field(default_factory=list)
    labels: List[Path] = field(default_factory=list)
    orphan_images: List[Path] = field(default_factory=list)
    orphan_labels: List[Path] = field(default_factory=list)
    positive_images: int = 0
    negative_images: int = 0
    fire_instances: int = 0
    smoke_instances: int = 0
    annotation_count: int = 0
    invalid_annotations: int = 0
    annotation_errors: List[str] = field(default_factory=list)


@dataclass
class DatasetStatistics:
    total_images: int
    train_images: int
    valid_images: int
    test_images: int
    fire_instances: int
    smoke_instances: int
    negatives: int
    positive_images: int
    total_labels: int
    orphan_images: int
    orphan_labels: int
    duplicate_filenames: int
    invalid_annotations: int
    average_objects_per_image: float


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Prepare the merged YOLO dataset for training."
    )
    parser.add_argument(
        "--dataset",
        default="dataset/merged",
        help="Path to the merged dataset root directory.",
    )
    parser.add_argument(
        "--output",
        default="outputs/metrics",
        help="Path to the output metrics directory.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging output.",
    )
    return parser.parse_args()


def setup_logger(log_file: Path, verbose: bool) -> logging.Logger:
    """Configure a logger that writes to console and a file."""
    logger = logging.getLogger("prepare_dataset")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def resolve_path(value: str, root: Path, name: str) -> Path:
    """Resolve a path string relative to the repository root."""
    if not value:
        raise ValueError(f"Missing required argument: {name}")
    path = Path(value)
    return path if path.is_absolute() else root.joinpath(path).resolve()


def load_yaml_config(config_path: Path, logger: logging.Logger) -> Dict[str, Any]:
    """Load a YAML configuration file."""
    if not config_path.exists():
        raise FileNotFoundError(f"YAML configuration not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML format in {config_path}")
    logger.debug("Loaded YAML configuration from %s", config_path)
    return data


def validate_yaml_compatibility(
    dataset_root: Path,
    yaml_config: Dict[str, Any],
    root: Path,
    logger: logging.Logger,
) -> None:
    """Validate that the YAML dataset configuration matches the merged dataset structure."""
    required_keys = {"train", "test", "nc", "names"}
    if not required_keys.issubset(yaml_config.keys()):
        missing = required_keys.difference(yaml_config.keys())
        raise ValueError(f"Dataset YAML is missing required keys: {sorted(missing)}")

    train_path = resolve_path(str(yaml_config["train"]), root, "train")
    test_path = resolve_path(str(yaml_config["test"]), root, "test")
    validation_key = "val" if "val" in yaml_config else "valid"
    if validation_key not in yaml_config:
        raise ValueError("Dataset YAML must contain 'val' or 'valid' key.")
    valid_path = resolve_path(str(yaml_config[validation_key]), root, validation_key)

    expected_train = dataset_root / "train" / "images"
    expected_valid = dataset_root / "valid" / "images"
    expected_test = dataset_root / "test" / "images"

    for config_path, expected in ((train_path, expected_train), (valid_path, expected_valid), (test_path, expected_test)):
        if not expected.exists():
            raise FileNotFoundError(f"Expected dataset directory not found: {expected}")
        if not config_path.samefile(expected):
            raise ValueError(
                f"Dataset YAML path {config_path} does not match expected merged dataset path {expected}"
            )

    nc = yaml_config["nc"]
    names = yaml_config["names"]
    if not isinstance(nc, int) or nc <= 0:
        raise ValueError("Dataset YAML 'nc' must be a positive integer.")
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("Dataset YAML 'names' must be a list of strings.")

    if len(names) != nc:
        raise ValueError("Dataset YAML 'nc' value does not match number of class names.")

    logger.info("Dataset YAML configuration is compatible with the merged dataset.")


def find_split_paths(dataset_root: Path, logger: logging.Logger) -> Dict[str, Path]:
    """Find the train, valid, and test split directories."""
    splits = {"train": dataset_root / "train", "valid": dataset_root / "valid", "test": dataset_root / "test"}
    for split_name, split_path in splits.items():
        if not split_path.exists() or not split_path.is_dir():
            raise FileNotFoundError(f"Missing dataset split directory: {split_path}")
        images_dir = split_path / "images"
        labels_dir = split_path / "labels"
        if not images_dir.exists() or not images_dir.is_dir():
            raise FileNotFoundError(f"Missing images directory for {split_name}: {images_dir}")
        if not labels_dir.exists() or not labels_dir.is_dir():
            raise FileNotFoundError(f"Missing labels directory for {split_name}: {labels_dir}")
        logger.debug("Validated split %s with images at %s and labels at %s", split_name, images_dir, labels_dir)
    return splits


def collect_files(directory: Path, extension: str) -> List[Path]:
    """Collect files from a directory with a specific extension."""
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == extension)


def normalize_filename(filename: str) -> str:
    """Normalize a filename for duplicate detection."""
    return filename.casefold()


def detect_duplicate_filenames(image_paths: Iterable[Path]) -> List[str]:
    """Detect duplicate image filenames across splits."""
    filename_counts = Counter(normalize_filename(path.name) for path in image_paths)
    return [name for name, count in filename_counts.items() if count > 1]


def validate_label_file(label_path: Path, nc: int) -> Tuple[int, int, int, List[str]]:
    """Validate a YOLO label file and count object instances."""
    fire_count = 0
    smoke_count = 0
    annotation_errors: List[str] = []
    instance_count = 0

    with label_path.open("r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]

    for index, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            annotation_errors.append(
                f"{label_path}: line {index} does not contain 5 values"
            )
            continue

        try:
            class_id = int(parts[0])
        except ValueError:
            annotation_errors.append(f"{label_path}: line {index} class_id is not an integer")
            continue

        if class_id < 0 or class_id >= nc:
            annotation_errors.append(
                f"{label_path}: line {index} class_id {class_id} is out of range [0, {nc - 1}]"
            )
            continue

        try:
            x_center, y_center, width, height = (float(value) for value in parts[1:])
        except ValueError:
            annotation_errors.append(
                f"{label_path}: line {index} contains non-numeric coordinates"
            )
            continue

        line_errors: List[str] = []
        if not 0.0 <= x_center <= 1.0:
            line_errors.append(
                f"{label_path}: line {index} x_center {x_center} is outside [0, 1]"
            )
        if not 0.0 <= y_center <= 1.0:
            line_errors.append(
                f"{label_path}: line {index} y_center {y_center} is outside [0, 1]"
            )
        if not 0.0 < width <= 1.0:
            line_errors.append(
                f"{label_path}: line {index} width {width} is outside (0, 1]"
            )
        if not 0.0 < height <= 1.0:
            line_errors.append(
                f"{label_path}: line {index} height {height} is outside (0, 1]"
            )

        if line_errors:
            annotation_errors.extend(line_errors)
            continue

        instance_count += 1
        if class_id == 0:
            fire_count += 1
        elif class_id == 1:
            smoke_count += 1

    invalid_annotations = len(annotation_errors)
    return fire_count, smoke_count, instance_count, annotation_errors


def scan_split(split_name: str, split_path: Path, nc: int, logger: logging.Logger) -> SplitStatistics:
    """Scan a dataset split and gather validation statistics."""
    split_stat = SplitStatistics(split=split_name)

    image_dir = split_path / "images"
    label_dir = split_path / "labels"

    split_stat.images = [path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS]
    split_stat.labels = [path for path in label_dir.iterdir() if path.is_file() and path.suffix.lower() == VALID_LABEL_EXTENSION]

    image_stems = {image.stem for image in split_stat.images}
    label_stems = {label.stem for label in split_stat.labels}

    split_stat.orphan_images = [image for image in split_stat.images if image.stem not in label_stems]
    split_stat.orphan_labels = [label for label in split_stat.labels if label.stem not in image_stems]

    for image in split_stat.images:
        label_path = label_dir / f"{image.stem}{VALID_LABEL_EXTENSION}"
        if not label_path.exists():
            continue

        fire_count, smoke_count, instance_count, errors = validate_label_file(label_path, nc, logger)
        split_stat.fire_instances += fire_count
        split_stat.smoke_instances += smoke_count
        split_stat.annotation_count += instance_count
        split_stat.invalid_annotations += len(errors)
        split_stat.annotation_errors.extend(errors)

        if errors:
            for error in errors:
                logger.warning(error)

        if instance_count > 0:
            split_stat.positive_images += 1
        else:
            split_stat.negative_images += 1

    logger.info(
        "%s split: %d images, %d labels, %d positive, %d negative, %d orphan images, %d orphan labels, %d invalid annotations",
        split_name,
        len(split_stat.images),
        len(split_stat.labels),
        split_stat.positive_images,
        split_stat.negative_images,
        len(split_stat.orphan_images),
        len(split_stat.orphan_labels),
        split_stat.invalid_annotations,
    )

    return split_stat


def compute_dataset_statistics(split_stats: List[SplitStatistics], duplicate_filenames: int) -> DatasetStatistics:
    """Compute overall dataset statistics from split summaries."""
    total_images = sum(len(split.images) for split in split_stats)
    train_images = next((len(split.images) for split in split_stats if split.split == "train"), 0)
    valid_images = next((len(split.images) for split in split_stats if split.split == "valid"), 0)
    test_images = next((len(split.images) for split in split_stats if split.split == "test"), 0)
    fire_instances = sum(split.fire_instances for split in split_stats)
    smoke_instances = sum(split.smoke_instances for split in split_stats)
    negatives = sum(split.negative_images for split in split_stats)
    positive_images = sum(split.positive_images for split in split_stats)
    total_labels = sum(len(split.labels) for split in split_stats)
    orphan_images = sum(len(split.orphan_images) for split in split_stats)
    orphan_labels = sum(len(split.orphan_labels) for split in split_stats)
    invalid_annotations = sum(split.invalid_annotations for split in split_stats)
    average_objects_per_image = (
        (fire_instances + smoke_instances) / total_images if total_images else 0.0
    )

    return DatasetStatistics(
        total_images=total_images,
        train_images=train_images,
        valid_images=valid_images,
        test_images=test_images,
        fire_instances=fire_instances,
        smoke_instances=smoke_instances,
        negatives=negatives,
        positive_images=positive_images,
        total_labels=total_labels,
        orphan_images=orphan_images,
        orphan_labels=orphan_labels,
        duplicate_filenames=duplicate_filenames,
        invalid_annotations=invalid_annotations,
        average_objects_per_image=average_objects_per_image,
    )


def ensure_output_directories(output_root: Path) -> None:
    """Create required output directories if missing."""
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root.parent / "logs").mkdir(parents=True, exist_ok=True)


def save_statistics_json(output_root: Path, statistics: DatasetStatistics, logger: logging.Logger) -> None:
    """Save dataset statistics to a JSON file."""
    json_path = output_root / "dataset_statistics.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(statistics), handle, indent=2)
    logger.info("Saved JSON statistics to %s", json_path)


def save_statistics_csv(output_root: Path, statistics: DatasetStatistics, logger: logging.Logger) -> None:
    """Save dataset statistics to a CSV file."""
    csv_path = output_root / "dataset_statistics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for key, value in asdict(statistics).items():
            writer.writerow([key, value])
    logger.info("Saved CSV statistics to %s", csv_path)


def render_summary_table(statistics: DatasetStatistics) -> Table:
    """Render a summary table using Rich."""
    table = Table(title="Dataset Statistics")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", style="white")

    for label, value in (
        ("Total images", statistics.total_images),
        ("Train images", statistics.train_images),
        ("Valid images", statistics.valid_images),
        ("Test images", statistics.test_images),
        ("Fire instances", statistics.fire_instances),
        ("Smoke instances", statistics.smoke_instances),
        ("Negative images", statistics.negatives),
        ("Positive images", statistics.positive_images),
        ("Total labels", statistics.total_labels),
        ("Orphan images", statistics.orphan_images),
        ("Orphan labels", statistics.orphan_labels),
        ("Duplicate filenames", statistics.duplicate_filenames),
        ("Invalid annotations", statistics.invalid_annotations),
        ("Average objects per image", f"{statistics.average_objects_per_image:.3f}"),
    ):
        table.add_row(label, str(value))

    return table


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    args = parse_arguments()
    config = PrepareDatasetConfig(
        dataset_root=resolve_path(args.dataset, root, "dataset"),
        output_root=resolve_path(args.output, root, "output"),
        verbose=args.verbose,
    )

    log_file = root / "outputs" / "logs" / "prepare_dataset.log"
    ensure_output_directories(config.output_root)
    logger = setup_logger(log_file, config.verbose)
    console = Console()
    logger.info("Starting dataset preparation for %s", config.dataset_root)

    try:
        yaml_config = load_yaml_config(root / "config" / "dataset.yaml", logger)
        validate_yaml_compatibility(config.dataset_root, yaml_config, root, logger)
        split_paths = find_split_paths(config.dataset_root, logger)
        split_stats = [scan_split(name, path, yaml_config["nc"], logger) for name, path in split_paths.items()]

        duplicate_names = detect_duplicate_filenames(
            path for split in split_stats for path in split.images
        )
        if duplicate_names:
            logger.warning(
                "Detected duplicate image filenames: %s", ", ".join(sorted(duplicate_names))
            )

        statistics = compute_dataset_statistics(split_stats, len(duplicate_names))
        save_statistics_json(config.output_root, statistics, logger)
        save_statistics_csv(config.output_root, statistics, logger)

        console.print(render_summary_table(statistics))
        logger.info("Dataset preparation completed successfully.")
        return 0

    except Exception as error:
        logger.exception("Dataset preparation failed: %s", error)
        console = Console()
        console.print("[bold red]Dataset preparation failed. Check the log for details.[/]")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
