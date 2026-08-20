import argparse
import hashlib
import logging
import random
import shutil
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

SUPPORTED_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class AddNegativeSamplesConfig:
    source: Path
    destination: Path
    train_ratio: float
    valid_ratio: float
    test_ratio: float
    seed: int
    dry_run: bool
    verbose: bool


@dataclass
class AddNegativeSamplesSummary:
    total_images_found: int = 0
    duplicates_skipped: int = 0
    images_added: int = 0
    train_images: int = 0
    valid_images: int = 0
    test_images: int = 0
    execution_time_seconds: float = 0.0


def configure_logger(log_path: Path, verbose: bool) -> logging.Logger:
    """Configure console and file logging."""
    logger = logging.getLogger("add_negative_samples")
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


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for negative sample import."""
    parser = argparse.ArgumentParser(
        description="Import negative images into the merged YOLO dataset."
    )
    parser.add_argument(
        "--source",
        default="dataset/negatives",
        help="Path to the negative image source directory.",
    )
    parser.add_argument(
        "--destination",
        default="dataset/merged",
        help="Path to the merged dataset root directory.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Fraction of new negatives assigned to train.",
    )
    parser.add_argument(
        "--valid-ratio",
        type=float,
        default=0.1,
        help="Fraction of new negatives assigned to valid.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Fraction of new negatives assigned to test.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dataset splitting.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned operations without copying files.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )
    return parser.parse_args()


def resolve_path(path_str: str, root: Path, name: str) -> Path:
    """Resolve a path string relative to the repository root."""
    if not path_str:
        raise ValueError(f"Missing required argument: {name}")
    path = Path(path_str)
    return path if path.is_absolute() else root.joinpath(path).resolve()


def validate_ratios(train_ratio: float, valid_ratio: float, test_ratio: float) -> Tuple[float, float, float]:
    """Validate and normalize split ratios."""
    ratios = (train_ratio, valid_ratio, test_ratio)
    if any(r < 0.0 for r in ratios):
        raise ValueError("Ratios must not be negative.")
    total = sum(ratios)
    if total <= 0.0:
        raise ValueError("At least one ratio must be greater than zero.")
    normalized = tuple(r / total for r in ratios)
    return normalized


def collect_image_files(directory: Path) -> List[Path]:
    """Collect supported image files recursively from a directory."""
    if not directory.exists():
        raise FileNotFoundError(f"Source directory not found: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Source path is not a directory: {directory}")

    images = [
        path
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return images


def compute_sha256(file_path: Path) -> str:
    """Compute SHA256 hash digest for a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def collect_existing_hashes(merged_root: Path) -> Set[str]:
    """Collect SHA256 hashes for all images in the merged dataset."""
    hashes: Set[str] = set()
    if not merged_root.exists() or not merged_root.is_dir():
        return hashes

    for subfolder in ("train", "valid", "test"):
        images_dir = merged_root / subfolder / "images"
        if not images_dir.exists() or not images_dir.is_dir():
            continue
        for image_path in images_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                hashes.add(compute_sha256(image_path))
    return hashes


def build_addition_plan(
    source_images: Sequence[Path],
    existing_hashes: Set[str],
    logger: logging.Logger,
) -> Tuple[List[Path], int]:
    """Plan which images should be added and count duplicates."""
    planned_images: List[Path] = []
    seen_hashes: Set[str] = set(existing_hashes)
    duplicates = 0

    for image_path in source_images:
        image_hash = compute_sha256(image_path)
        if image_hash in seen_hashes:
            duplicates += 1
            logger.debug("Skipping duplicate image: %s", image_path)
            continue
        seen_hashes.add(image_hash)
        planned_images.append(image_path)

    return planned_images, duplicates


def allocate_split_counts(total: int, ratios: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """Allocate counts for train/valid/test splits using ratio proportions."""
    raw_counts = [total * ratio for ratio in ratios]
    base_counts = [int(value) for value in raw_counts]
    remainder = total - sum(base_counts)
    fractions = sorted(
        enumerate(raw_counts), key=lambda item: item[1] - base_counts[item[0]], reverse=True
    )
    for index, _ in fractions[:remainder]:
        base_counts[index] += 1
    return tuple(base_counts)


def split_images(
    image_paths: List[Path], ratios: Tuple[float, float, float], seed: int
) -> Dict[str, List[Path]]:
    """Shuffle and split images into train, valid, and test sets."""
    random_generator = random.Random(seed)
    shuffled = list(image_paths)
    random_generator.shuffle(shuffled)

    train_count, valid_count, test_count = allocate_split_counts(len(shuffled), ratios)
    return {
        "train": shuffled[:train_count],
        "valid": shuffled[train_count : train_count + valid_count],
        "test": shuffled[train_count + valid_count :],
    }


def ensure_destination_directories(destination: Path) -> None:
    """Create destination image and label directories if they do not exist."""
    for subset in ("train", "valid", "test"):
        for child in ("images", "labels"):
            directory = destination / subset / child
            directory.mkdir(parents=True, exist_ok=True)


def resolve_destination_path(
    source_path: Path,
    destination_dir: Path,
    existing_paths: Set[Path],
) -> Path:
    """Resolve a destination path and append a UUID if a filename collision occurs."""
    destination = destination_dir / source_path.name
    while destination.exists() or destination in existing_paths:
        destination = destination_dir / f"{source_path.stem}_{uuid.uuid4().hex}{source_path.suffix}"
    existing_paths.add(destination)
    return destination


def copy_image_and_create_label(
    source_path: Path,
    image_destination: Path,
    label_destination: Path,
    dry_run: bool,
    logger: logging.Logger,
) -> None:
    """Copy the source image and create an empty YOLO label file."""
    logger.info("Planned image import: %s -> %s", source_path, image_destination)
    if dry_run:
        logger.info("Dry-run mode: label would be created at %s", label_destination)
        return

    shutil.copy2(source_path, image_destination)
    logger.debug("Copied image to %s", image_destination)
    label_destination.touch(exist_ok=False)
    logger.debug("Created empty label file at %s", label_destination)


def validate_artifacts(destination: Path, logger: logging.Logger) -> None:
    """Verify that output label directories exist after operations."""
    missing_dirs = []
    for subset in ("train", "valid", "test"):
        images_dir = destination / subset / "images"
        labels_dir = destination / subset / "labels"
        if not images_dir.exists() or not images_dir.is_dir():
            missing_dirs.append(str(images_dir))
        if not labels_dir.exists() or not labels_dir.is_dir():
            missing_dirs.append(str(labels_dir))
    if missing_dirs:
        raise FileNotFoundError(
            "Expected output directories were not created: " + ", ".join(missing_dirs)
        )
    logger.debug("Validated destination directories for outputs.")


def build_summary(
    total_images: int,
    duplicates: int,
    split_counts: Dict[str, List[Path]],
    elapsed_seconds: float,
) -> AddNegativeSamplesSummary:
    """Build a summary object for the import operation."""
    added = sum(len(paths) for paths in split_counts.values())
    return AddNegativeSamplesSummary(
        total_images_found=total_images,
        duplicates_skipped=duplicates,
        images_added=added,
        train_images=len(split_counts["train"]),
        valid_images=len(split_counts["valid"]),
        test_images=len(split_counts["test"]),
        execution_time_seconds=elapsed_seconds,
    )


def print_summary(summary: AddNegativeSamplesSummary, logger: logging.Logger) -> None:
    """Print a concise summary of the import operation."""
    logger.info("Summary:")
    logger.info("Total images found: %d", summary.total_images_found)
    logger.info("Duplicates skipped: %d", summary.duplicates_skipped)
    logger.info("Images added: %d", summary.images_added)
    logger.info("Train images: %d", summary.train_images)
    logger.info("Valid images: %d", summary.valid_images)
    logger.info("Test images: %d", summary.test_images)
    logger.info("Execution time: %.2f seconds", summary.execution_time_seconds)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    args = parse_arguments()
    config = AddNegativeSamplesConfig(
        source=resolve_path(args.source, root, "source"),
        destination=resolve_path(args.destination, root, "destination"),
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        dry_run=args.dry_run,
        verbose=args.verbose,
    )

    log_file = root / "outputs" / "logs" / "add_negative_samples.log"
    logger = configure_logger(log_file, config.verbose)
    logger.info("Starting negative sample import")

    try:
        ratios = validate_ratios(config.train_ratio, config.valid_ratio, config.test_ratio)
        source_images = collect_image_files(config.source)
        logger.info("Found %d supported images in source directory.", len(source_images))

        existing_hashes = collect_existing_hashes(config.destination)
        planned_images, duplicates = build_addition_plan(source_images, existing_hashes, logger)

        split_assignments = split_images(planned_images, ratios, config.seed)
        ensure_destination_directories(config.destination)
        validate_artifacts(config.destination, logger)

        summary_start = time.time()
        image_operations = 0
        for subset, images in split_assignments.items():
            image_dir = config.destination / subset / "images"
            label_dir = config.destination / subset / "labels"
            destination_paths: Set[Path] = set(image_dir.glob("*"))

            for source_path in images:
                image_destination = resolve_destination_path(source_path, image_dir, destination_paths)
                label_destination = label_dir / f"{image_destination.stem}.txt"
                copy_image_and_create_label(
                    source_path,
                    image_destination,
                    label_destination,
                    config.dry_run,
                    logger,
                )
                image_operations += 1
        elapsed_seconds = time.time() - summary_start

        summary = build_summary(len(source_images), duplicates, split_assignments, elapsed_seconds)
        print_summary(summary, logger)
        logger.info("Finished negative sample import.")
        return 0

    except Exception as error:
        logger.exception("Failed to import negative samples: %s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
