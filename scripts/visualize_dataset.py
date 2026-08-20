import argparse
import logging
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from rich.console import Console
from rich.table import Table

matplotlib.use("Agg")

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_EXTENSION = ".txt"
DEFAULT_DATASET_PATH = "dataset/merged"
DEFAULT_OUTPUT_PATH = "outputs/visualizations"
DEFAULT_LOG_PATH = "outputs/logs/visualize_dataset.log"
DEFAULT_REPORT_PATH = "outputs/visualizations/visualization_report.md"
DEFAULT_CHARTS_DIR = "outputs/visualizations/charts"
CLASS_COLORS = {"fire": (255, 0, 0), "smoke": (0, 128, 255)}
PLACEHOLDER_CONFIDENCE = "GT"
CLASS_NAMES = ["fire", "smoke"]


@dataclass(frozen=True)
class VisualizationConfig:
    dataset_root: Path
    output_root: Path
    charts_root: Path
    report_path: Path
    samples_per_split: int
    seed: int
    verbose: bool


@dataclass
class SplitStatistics:
    split: str
    images_count: int = 0
    sampled_count: int = 0
    object_count: int = 0
    fire_count: int = 0
    smoke_count: int = 0
    negative_count: int = 0
    malformed_labels: int = 0
    corrupt_images: int = 0
    empty_labels: int = 0
    positive_images: int = 0
    resolutions: List[Tuple[int, int]] = field(default_factory=list)
    aspect_ratios: List[float] = field(default_factory=list)
    bbox_widths: List[float] = field(default_factory=list)
    bbox_heights: List[float] = field(default_factory=list)
    objects_per_image: List[int] = field(default_factory=list)
    missing_labels: int = 0
    missing_images: int = 0


@dataclass
class VisualizationSummary:
    total_images: int
    train_images: int
    valid_images: int
    test_images: int
    total_objects: int
    fire_objects: int
    smoke_objects: int
    negative_images: int
    malformed_labels: int
    corrupt_images: int
    missing_labels: int
    missing_images: int
    duplicate_filenames: int


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for visualization."""
    parser = argparse.ArgumentParser(
        description="Visualize the merged YOLO dataset and generate charts and reports."
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_PATH,
        help="Path to the merged dataset root directory.",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help="Base output directory for visualizations.",
    )
    parser.add_argument(
        "--samples-per-split",
        type=int,
        default=5,
        help="Number of samples to visualize per split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sample selection.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging.",
    )
    return parser.parse_args()


def configure_logger(log_path: Path, verbose: bool) -> logging.Logger:
    """Configure logger to write to console and file."""
    logger = logging.getLogger("visualize_dataset")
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
    """Resolve path relative to the project root."""
    path = Path(path_value)
    return path if path.is_absolute() else root.joinpath(path).resolve()


def read_yaml_dataset_config(root: Path, logger: logging.Logger) -> Dict[str, object]:
    """Read YAML dataset configuration to infer class names."""
    config_path = root / "config" / "dataset.yaml"
    if not config_path.exists():
        logger.warning("Dataset YAML not found at %s, using default class names.", config_path)
        return {"names": CLASS_NAMES, "nc": len(CLASS_NAMES)}

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    names = raw.get("names") or raw.get("classes") or CLASS_NAMES
    nc = raw.get("nc") or len(names)

    if not isinstance(names, list) or not all(isinstance(item, str) for item in names):
        logger.warning("Invalid dataset names in YAML, using default class names.")
        names = CLASS_NAMES
    if not isinstance(nc, int) or nc <= 0:
        nc = len(names)

    return {"names": names, "nc": nc}


def validate_dataset_structure(dataset_root: Path, logger: logging.Logger) -> Dict[str, Dict[str, Path]]:
    """Validate the merged dataset structure and return split paths."""
    splits = {}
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
        splits[split] = {"images": images_dir, "labels": labels_dir}
        logger.debug("Validated split structure: %s", split)
    return splits


def list_image_files(directory: Path) -> List[Path]:
    """List supported image files in a directory."""
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS and path.is_file())


def list_label_files(directory: Path) -> List[Path]:
    """List YOLO label files in a directory."""
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir() if path.suffix.lower() == LABEL_EXTENSION and path.is_file())


def detect_duplicate_filenames(image_paths: Sequence[Path]) -> List[str]:
    """Detect duplicate image filenames across all splits."""
    counts: Dict[str, int] = {}
    for image_path in image_paths:
        key = image_path.name.casefold()
        counts[key] = counts.get(key, 0) + 1
    return [name for name, count in counts.items() if count > 1]


def parse_yolo_label_file(label_path: Path, num_classes: int) -> Tuple[List[Dict[str, object]], List[str]]:
    """Parse a YOLO label file into annotation dictionaries and capture malformed label messages."""
    annotations = []
    errors: List[str] = []
    if not label_path.exists():
        return annotations, errors

    raw_text = label_path.read_text(encoding="utf-8", errors="replace")
    for index, line in enumerate(raw_text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{label_path} line {index}: expected 5 values, got {len(parts)}")
            continue
        try:
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
        except ValueError:
            errors.append(f"{label_path} line {index}: non-numeric annotation values")
            continue
        if class_id < 0 or class_id >= num_classes:
            errors.append(f"{label_path} line {index}: class_id {class_id} out of range")
            continue
        if not 0.0 <= x_center <= 1.0 or not 0.0 <= y_center <= 1.0:
            errors.append(f"{label_path} line {index}: center coordinates must be normalized")
            continue
        if not 0.0 < width <= 1.0 or not 0.0 < height <= 1.0:
            errors.append(f"{label_path} line {index}: width/height must be within (0, 1]")
            continue

        annotations.append(
            {
                "class_id": class_id,
                "x_center": x_center,
                "y_center": y_center,
                "width": width,
                "height": height,
            }
        )
    return annotations, errors


def read_image(image_path: Path) -> Optional[np.ndarray]:
    """Read an image using OpenCV and return an RGB array, or None if unreadable."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def annotate_image(
    image_array: np.ndarray,
    annotations: List[Dict[str, object]],
    class_names: List[str],
    image_size: Tuple[int, int],
) -> Image.Image:
    """Draw YOLO bounding boxes and class labels onto an image."""
    pil_image = Image.fromarray(image_array)
    draw = ImageDraw.Draw(pil_image)
    font = ImageFont.load_default()
    width, height = image_size

    for annotation in annotations:
        class_id = int(annotation["class_id"])
        x_center = float(annotation["x_center"])
        y_center = float(annotation["y_center"])
        box_width = float(annotation["width"])
        box_height = float(annotation["height"])

        class_name = class_names[class_id] if class_id < len(class_names) else str(class_id)
        color = CLASS_COLORS.get(class_name, (255, 255, 0))

        x0 = int((x_center - box_width / 2.0) * width)
        y0 = int((y_center - box_height / 2.0) * height)
        x1 = int((x_center + box_width / 2.0) * width)
        y1 = int((y_center + box_height / 2.0) * height)

        draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
        label = f"{class_name} {PLACEHOLDER_CONFIDENCE}"
        text_size = draw.textsize(label, font=font)
        text_background = [x0, y0 - text_size[1] - 4, x0 + text_size[0] + 4, y0]
        draw.rectangle(text_background, fill=color)
        draw.text((x0 + 2, y0 - text_size[1] - 2), label, fill=(255, 255, 255), font=font)

    return pil_image


def collect_split_statistics(
    split: str,
    images: List[Path],
    labels: List[Path],
    class_names: List[str],
    num_classes: int,
    logger: logging.Logger,
) -> Tuple[SplitStatistics, List[Path]]:
    """Collect statistics for a split and return available image paths."""
    stats = SplitStatistics(split=split)
    image_map = {image.stem: image for image in images}
    label_map = {label.stem: label for label in labels}

    stats.images_count = len(images)
    stats.resolutions = []
    stats.aspect_ratios = []
    stats.bbox_widths = []
    stats.bbox_heights = []
    stats.objects_per_image = []

    for image in images:
        label_path = label_map.get(image.stem)
        if label_path is None:
            stats.missing_labels += 1
            stats.negative_count += 1

    for label in labels:
        if label.stem not in image_map:
            stats.missing_images += 1

    for image in images:
        image_result = read_image(image)
        if image_result is None:
            stats.corrupt_images += 1
            continue

        height, width = image_result.shape[:2]
        stats.resolutions.append((width, height))
        stats.aspect_ratios.append(width / height if height else 0.0)

        label_path = label_map.get(image.stem)
        annotations: List[Dict[str, object]] = []
        malformed_errors: List[str] = []
        if label_path is not None:
            annotations, errors = parse_yolo_label_file(label_path, num_classes)
            malformed_errors.extend(errors)
            stats.malformed_labels += len(errors)

        if not annotations and label_path is not None and label_path.exists():
            stats.empty_labels += 1
            stats.negative_count += 1

        if annotations:
            stats.objects_per_image.append(len(annotations))
            for annotation in annotations:
                classname = class_names[int(annotation["class_id"])] if int(annotation["class_id"]) < len(class_names) else str(annotation["class_id"])
                if classname == "fire":
                    stats.fire_count += 1
                elif classname == "smoke":
                    stats.smoke_count += 1
                stats.bbox_widths.append(annotation["width"])
                stats.bbox_heights.append(annotation["height"])
            stats.object_count += len(annotations)
        else:
            if label_path is not None and label_path.exists():
                stats.negative_count += 1

        for error in malformed_errors:
            logger.warning(error)

    return stats, images


def sample_images(
    images: List[Path],
    samples_per_split: int,
    seed: int,
) -> List[Path]:
    """Randomly sample images from a split."""
    if not images:
        return []
    random_state = random.Random(seed)
    if len(images) <= samples_per_split:
        return images
    return random_state.sample(images, samples_per_split)


def save_annotated_samples(
    samples: List[Tuple[Path, Optional[Path], bool, List[str]]],
    class_names: List[str],
    num_classes: int,
    output_dir: Path,
    logger: logging.Logger,
) -> Tuple[int, int, int, List[str]]:
    """Annotate sampled images and save them to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_count = 0
    corrupt_count = 0
    malformed_errors: List[str] = []
    for image_path, label_path, has_label, notes in samples:
        image_array = read_image(image_path)
        if image_array is None:
            corrupt_count += 1
            logger.warning("Skipping corrupt image: %s", image_path)
            continue

        annotations, errors = ([], [])
        if label_path is not None and label_path.exists():
            annotations, errors = parse_yolo_label_file(label_path, num_classes)
            malformed_errors.extend(errors)

        annotated_image = annotate_image(
            image_array,
            annotations,
            class_names,
            (image_array.shape[1], image_array.shape[0]),
        )
        destination = output_dir / image_path.name
        annotated_image.save(destination)
        saved_count += 1

    return saved_count, corrupt_count, malformed_errors


def save_chart(figure: plt.Figure, chart_path: Path) -> None:
    """Save a Matplotlib figure to file."""
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(chart_path, bbox_inches="tight")
    plt.close(figure)


def build_charts(
    stats_by_split: Dict[str, SplitStatistics],
    charts_root: Path,
    logger: logging.Logger,
) -> Dict[str, Path]:
    """Generate charts for the dataset and return paths."""
    charts_root.mkdir(parents=True, exist_ok=True)
    chart_paths: Dict[str, Path] = {}

    split_labels = list(stats_by_split.keys())
    split_image_counts = [stats.images_count for stats in stats_by_split.values()]
    fire_counts = [stats.fire_count for stats in stats_by_split.values()]
    smoke_counts = [stats.smoke_count for stats in stats_by_split.values()]
    widths = [value for stats in stats_by_split.values() for value in stats.bbox_widths]
    heights = [value for stats in stats_by_split.values() for value in stats.bbox_heights]
    objects_per_image = [value for stats in stats_by_split.values() for value in stats.objects_per_image]

    fig = plt.figure(figsize=(8, 6))
    plt.bar(split_labels, split_image_counts, color=["#4c72b0", "#55a868", "#c44e52"])
    plt.title("Split Image Distribution")
    plt.xlabel("Split")
    plt.ylabel("Image count")
    chart_paths["split_distribution"] = charts_root / "split_distribution.png"
    save_chart(fig, chart_paths["split_distribution"])

    fig = plt.figure(figsize=(8, 6))
    x = np.arange(len(split_labels))
    width = 0.35
    plt.bar(x - width / 2, fire_counts, width, label="fire", color=(1.0, 0.0, 0.0))
    plt.bar(x + width / 2, smoke_counts, width, label="smoke", color=(0.0, 0.5, 1.0))
    plt.xticks(x, split_labels)
    plt.title("Class Distribution by Split")
    plt.ylabel("Object count")
    plt.legend()
    chart_paths["class_distribution"] = charts_root / "class_distribution.png"
    save_chart(fig, chart_paths["class_distribution"])

    if widths:
        fig = plt.figure(figsize=(8, 6))
        plt.hist(widths, bins=20, color="#4c72b0", edgecolor="black")
        plt.title("Bounding Box Width Distribution")
        plt.xlabel("Normalized width")
        plt.ylabel("Count")
        chart_paths["bbox_width_histogram"] = charts_root / "bbox_width_histogram.png"
        save_chart(fig, chart_paths["bbox_width_histogram"])

    if heights:
        fig = plt.figure(figsize=(8, 6))
        plt.hist(heights, bins=20, color="#55a868", edgecolor="black")
        plt.title("Bounding Box Height Distribution")
        plt.xlabel("Normalized height")
        plt.ylabel("Count")
        chart_paths["bbox_height_histogram"] = charts_root / "bbox_height_histogram.png"
        save_chart(fig, chart_paths["bbox_height_histogram"])

    aspect_ratios = [ratio for stats in stats_by_split.values() for ratio in stats.aspect_ratios]
    if aspect_ratios:
        fig = plt.figure(figsize=(8, 6))
        plt.hist(aspect_ratios, bins=20, color="#8172b3", edgecolor="black")
        plt.title("Aspect Ratio Distribution")
        plt.xlabel("Width / height")
        plt.ylabel("Count")
        chart_paths["aspect_ratio_histogram"] = charts_root / "aspect_ratio_histogram.png"
        save_chart(fig, chart_paths["aspect_ratio_histogram"])

    if objects_per_image:
        fig = plt.figure(figsize=(8, 6))
        plt.hist(objects_per_image, bins=range(0, max(objects_per_image) + 2), color="#c44e52", edgecolor="black", align="left")
        plt.title("Objects per Image Distribution")
        plt.xlabel("Objects per image")
        plt.ylabel("Count")
        chart_paths["objects_per_image_histogram"] = charts_root / "objects_per_image_histogram.png"
        save_chart(fig, chart_paths["objects_per_image_histogram"])

    return chart_paths


def write_markdown_report(
    report_path: Path,
    config: VisualizationConfig,
    summary: VisualizationSummary,
    charts: Dict[str, Path],
    samples_by_split: Dict[str, List[Path]],
    stats_by_split: Dict[str, SplitStatistics],
) -> None:
    """Write a markdown report summarizing the visualization outputs."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# Dataset Visualization Report\n\n")
        handle.write(f"**Dataset root:** {config.dataset_root}  \n")
        handle.write(f"**Output root:** {config.output_root}  \n")
        handle.write(f"**Samples per split:** {config.samples_per_split}  \n")
        handle.write(f"**Seed:** {config.seed}  \n\n")
        handle.write("## Summary\n\n")
        handle.write(f"- Total images: {summary.total_images}\n")
        handle.write(f"- Train images: {summary.train_images}\n")
        handle.write(f"- Valid images: {summary.valid_images}\n")
        handle.write(f"- Test images: {summary.test_images}\n")
        handle.write(f"- Total objects: {summary.total_objects}\n")
        handle.write(f"- Fire objects: {summary.fire_objects}\n")
        handle.write(f"- Smoke objects: {summary.smoke_objects}\n")
        handle.write(f"- Negative images: {summary.negative_images}\n")
        handle.write(f"- Malformed labels: {summary.malformed_labels}\n")
        handle.write(f"- Corrupt images: {summary.corrupt_images}\n")
        handle.write(f"- Missing labels: {summary.missing_labels}\n")
        handle.write(f"- Missing images: {summary.missing_images}\n")
        handle.write(f"- Duplicate filenames: {summary.duplicate_filenames}\n\n")

        handle.write("## Charts\n\n")
        for name, chart_path in charts.items():
            relative_chart = chart_path.relative_to(report_path.parent)
            handle.write(f"- ![{name}]({relative_chart.as_posix()})\n")
        handle.write("\n")

        handle.write("## Sample Counts\n\n")
        for split, samples in samples_by_split.items():
            handle.write(f"- {split}: {len(samples)} samples\n")
        handle.write("\n")

        handle.write("## Split Statistics\n\n")
        for split, stats in stats_by_split.items():
            handle.write(f"### {split.capitalize()}\n")
            handle.write(f"- Images: {stats.images_count}\n")
            handle.write(f"- Objects: {stats.object_count}\n")
            handle.write(f"- Fire objects: {stats.fire_count}\n")
            handle.write(f"- Smoke objects: {stats.smoke_count}\n")
            handle.write(f"- Negative images: {stats.negative_count}\n")
            handle.write(f"- Malformed labels: {stats.malformed_labels}\n")
            handle.write(f"- Corrupt images: {stats.corrupt_images}\n")
            handle.write(f"- Missing labels: {stats.missing_labels}\n")
            handle.write(f"- Missing images: {stats.missing_images}\n")
            handle.write("\n")

        handle.write("## Chart files\n\n")
        for name, chart_path in charts.items():
            handle.write(f"- {name}: {chart_path.relative_to(report_path.parent).as_posix()}\n")


def build_summary(
    stats_by_split: Dict[str, SplitStatistics],
    duplicate_filenames: int,
) -> VisualizationSummary:
    """Build the overall visualization summary."""
    total_images = sum(stats.images_count for stats in stats_by_split.values())
    total_objects = sum(stats.object_count for stats in stats_by_split.values())
    fire_objects = sum(stats.fire_count for stats in stats_by_split.values())
    smoke_objects = sum(stats.smoke_count for stats in stats_by_split.values())
    negative_images = sum(stats.negative_count for stats in stats_by_split.values())
    malformed_labels = sum(stats.malformed_labels for stats in stats_by_split.values())
    corrupt_images = sum(stats.corrupt_images for stats in stats_by_split.values())
    missing_labels = sum(stats.missing_labels for stats in stats_by_split.values())
    missing_images = sum(stats.missing_images for stats in stats_by_split.values())

    return VisualizationSummary(
        total_images=total_images,
        train_images=stats_by_split["train"].images_count,
        valid_images=stats_by_split["valid"].images_count,
        test_images=stats_by_split["test"].images_count,
        total_objects=total_objects,
        fire_objects=fire_objects,
        smoke_objects=smoke_objects,
        negative_images=negative_images,
        malformed_labels=malformed_labels,
        corrupt_images=corrupt_images,
        missing_labels=missing_labels,
        missing_images=missing_images,
        duplicate_filenames=duplicate_filenames,
    )


def render_summary_table(summary: VisualizationSummary) -> Table:
    """Render a Rich summary table for the visualization results."""
    table = Table(title="Visualization Summary")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", style="white")
    table.add_row("Total images", str(summary.total_images))
    table.add_row("Train images", str(summary.train_images))
    table.add_row("Valid images", str(summary.valid_images))
    table.add_row("Test images", str(summary.test_images))
    table.add_row("Total objects", str(summary.total_objects))
    table.add_row("Fire objects", str(summary.fire_objects))
    table.add_row("Smoke objects", str(summary.smoke_objects))
    table.add_row("Negative images", str(summary.negative_images))
    table.add_row("Malformed labels", str(summary.malformed_labels))
    table.add_row("Corrupt images", str(summary.corrupt_images))
    table.add_row("Missing labels", str(summary.missing_labels))
    table.add_row("Missing images", str(summary.missing_images))
    table.add_row("Duplicate filenames", str(summary.duplicate_filenames))
    return table


def ensure_output_directories(config: VisualizationConfig) -> None:
    """Ensure output directories exist."""
    config.output_root.mkdir(parents=True, exist_ok=True)
    config.charts_root.mkdir(parents=True, exist_ok=True)
    (config.output_root.parent / "logs").mkdir(parents=True, exist_ok=True)


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    args = parse_arguments()
    config = VisualizationConfig(
        dataset_root=resolve_path(args.dataset, project_root),
        output_root=resolve_path(args.output, project_root),
        charts_root=resolve_path(DEFAULT_CHARTS_DIR, project_root),
        report_path=project_root.joinpath(DEFAULT_REPORT_PATH).resolve(),
        samples_per_split=args.samples_per_split,
        seed=args.seed,
        verbose=args.verbose,
    )

    logger = configure_logger(project_root / DEFAULT_LOG_PATH, config.verbose)
    console = Console()
    logger.info("Starting dataset visualization for %s", config.dataset_root)

    try:
        ensure_output_directories(config)
        dataset_config = read_yaml_dataset_config(project_root, logger)
        class_names = [str(name) for name in dataset_config.get("names", CLASS_NAMES)]
        num_classes = int(dataset_config.get("nc", len(class_names)))

        split_paths = validate_dataset_structure(config.dataset_root, logger)
        all_image_files: List[Path] = []
        stats_by_split: Dict[str, SplitStatistics] = {}
        samples_by_split: Dict[str, List[Path]] = {}

        for split_name, paths in split_paths.items():
            images = list_image_files(paths["images"])
            labels = list_label_files(paths["labels"])
            all_image_files.extend(images)
            split_stats, available_images = collect_split_statistics(
                split_name, images, labels, class_names, num_classes, logger
            )
            stats_by_split[split_name] = split_stats
            sampled_images = sample_images(available_images, config.samples_per_split, config.seed)
            samples_by_split[split_name] = sampled_images

        duplicate_filenames = len(detect_duplicate_filenames(all_image_files))
        summary = build_summary(stats_by_split, duplicate_filenames)

        chart_paths = build_charts(stats_by_split, config.charts_root, logger)

        saved_sample_counts: Dict[str, List[Path]] = {}
        for split_name, sampled_images in samples_by_split.items():
            image_dir = split_paths[split_name]["images"]
            label_dir = split_paths[split_name]["labels"]
            output_split_dir = config.output_root / split_name
            output_split_dir.mkdir(parents=True, exist_ok=True)
            sample_metadata: List[Tuple[Path, Optional[Path], bool, List[str]]] = []
            for image_path in sampled_images:
                label_path = label_dir / f"{image_path.stem}{LABEL_EXTENSION}"
                has_label = label_path.exists()
                sample_metadata.append((image_path, label_path if has_label else None, has_label, []))
            save_annotated_samples(sample_metadata, class_names, num_classes, output_split_dir, logger)
            saved_sample_counts[split_name] = sampled_images

        write_markdown_report(
            config.report_path,
            config,
            summary,
            chart_paths,
            saved_sample_counts,
            stats_by_split,
        )

        console.print(render_summary_table(summary))
        logger.info("Dataset visualization completed successfully.")
        return 0

    except Exception as exc:
        logger.exception("Dataset visualization failed: %s", exc)
        console.print("[bold red]Dataset visualization failed. See logs for details.[/]")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
