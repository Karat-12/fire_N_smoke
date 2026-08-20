from __future__ import annotations

import argparse
import hashlib
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError
from rich.console import Console
from rich.table import Table
from tqdm import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
DEFAULT_CLASSES = ["fire", "smoke"]
DEFAULT_NUM_CLASSES = 2
RANDOM_SAMPLE_COUNT = 25


@dataclass
class DatasetIssue:
    code: str
    message: str
    severity: str
    category: str
    path: Optional[Path] = None
    split: Optional[str] = None

    def to_markdown(self, project_root: Optional[Path] = None) -> str:
        location = ""
        if self.path is not None:
            display_path = self.path
            if project_root is not None and self.path.is_absolute():
                try:
                    display_path = self.path.relative_to(project_root)
                except ValueError:
                    display_path = self.path
            location = f" ({display_path.as_posix()})"
        return f"- [{self.severity.upper()}] {self.category}: {self.message}{location}"


@dataclass
class SplitSummary:
    name: str
    images: int = 0
    labels: int = 0
    positive_images: int = 0
    negative_images: int = 0
    fire_objects: int = 0
    smoke_objects: int = 0
    duplicate_images: int = 0
    duplicate_labels: int = 0
    corrupt_images: int = 0
    missing_labels: int = 0
    missing_images: int = 0


@dataclass
class DatasetVerificationResult:
    root: Path
    splits: Dict[str, Dict[str, Path]]
    summaries: Dict[str, SplitSummary] = field(default_factory=dict)
    issues: List[DatasetIssue] = field(default_factory=list)
    duplicate_image_groups: Dict[str, List[Path]] = field(default_factory=dict)
    duplicate_label_groups: Dict[str, List[Path]] = field(default_factory=dict)

    @property
    def total_images(self) -> int:
        return sum(summary.images for summary in self.summaries.values())

    @property
    def total_labels(self) -> int:
        return sum(summary.labels for summary in self.summaries.values())

    @property
    def total_positive_images(self) -> int:
        return sum(summary.positive_images for summary in self.summaries.values())

    @property
    def total_negative_images(self) -> int:
        return sum(summary.negative_images for summary in self.summaries.values())

    @property
    def total_fire_objects(self) -> int:
        return sum(summary.fire_objects for summary in self.summaries.values())

    @property
    def total_smoke_objects(self) -> int:
        return sum(summary.smoke_objects for summary in self.summaries.values())

    @property
    def total_duplicate_images(self) -> int:
        return sum(len(paths) for paths in self.duplicate_image_groups.values() if len(paths) > 1)

    @property
    def total_duplicate_labels(self) -> int:
        return sum(len(paths) for paths in self.duplicate_label_groups.values() if len(paths) > 1)

    @property
    def total_corrupt_images(self) -> int:
        return sum(summary.corrupt_images for summary in self.summaries.values())

    @property
    def total_missing_labels(self) -> int:
        return sum(summary.missing_labels for summary in self.summaries.values())

    @property
    def total_missing_images(self) -> int:
        return sum(summary.missing_images for summary in self.summaries.values())

    @property
    def overall_status(self) -> str:
        if any(issue.severity == "error" for issue in self.issues):
            return "FAIL"
        if any(issue.severity == "warning" for issue in self.issues):
            return "WARNING"
        return "PASS"

    @property
    def has_critical_issues(self) -> bool:
        return any(issue.severity == "error" for issue in self.issues)

    @property
    def has_warnings(self) -> bool:
        return any(issue.severity == "warning" for issue in self.issues)


def configure_logger() -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    return logging.getLogger("verify_merged_dataset")


def load_dataset_config(config_path: Path, logger: logging.Logger) -> Tuple[List[str], int]:
    if not config_path.exists():
        logger.warning("Dataset config not found at %s; using default classes.", config_path)
        return DEFAULT_CLASSES, DEFAULT_NUM_CLASSES

    try:
        with config_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    except Exception as exc:
        logger.warning("Unable to read dataset config: %s; using default classes.", exc)
        return DEFAULT_CLASSES, DEFAULT_NUM_CLASSES

    names = raw.get("names") if isinstance(raw.get("names"), list) else raw.get("classes")
    if isinstance(names, list) and names:
        classes = [str(value) for value in names]
    else:
        classes = DEFAULT_CLASSES

    nc = raw.get("nc")
    if isinstance(nc, int) and nc > 0:
        num_classes = nc
    else:
        num_classes = len(classes)

    return classes, num_classes


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_dataset_root(project_root: Path) -> Path:
    return project_root / "dataset" / "merged"


def collect_split_dirs(dataset_root: Path) -> Dict[str, Dict[str, Path]]:
    splits = {}
    for split_name in ("train", "valid", "test"):
        split_root = dataset_root / split_name
        images_dir = split_root / "images"
        labels_dir = split_root / "labels"
        splits[split_name] = {
            "images": images_dir,
            "labels": labels_dir,
        }
    return splits


def validate_structure(result: DatasetVerificationResult) -> None:
    for split_name, paths in result.splits.items():
        images_dir = paths["images"]
        labels_dir = paths["labels"]
        if not images_dir.exists():
            result.issues.append(
                DatasetIssue(
                    code="missing_images_directory",
                    message=f"Split '{split_name}' is missing images/ directory.",
                    severity="error",
                    category="Dataset Structure",
                    path=images_dir,
                    split=split_name,
                )
            )
        if not labels_dir.exists():
            result.issues.append(
                DatasetIssue(
                    code="missing_labels_directory",
                    message=f"Split '{split_name}' is missing labels/ directory.",
                    severity="error",
                    category="Dataset Structure",
                    path=labels_dir,
                    split=split_name,
                )
            )


def list_images(directory: Path) -> List[Path]:
    if not directory.exists():
        return []
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def list_labels(directory: Path) -> List[Path]:
    if not directory.exists():
        return []
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".txt")


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_label_file(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return None


def normalize_label_text(raw: str) -> str:
    lines = []
    for raw_line in raw.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        normalized_line = " ".join(stripped.split())
        lines.append(normalized_line)
    return "\n".join(lines)


def validate_label_file(
    label_path: Path,
    split_name: str,
    num_classes: int,
    result: DatasetVerificationResult,
) -> Tuple[int, int, bool]:
    contents = read_label_file(label_path)
    if contents is None:
        result.issues.append(
            DatasetIssue(
                code="unreadable_label",
                message="Label file could not be read.",
                severity="error",
                category="YOLO Label Validation",
                path=label_path,
                split=split_name,
            )
        )
        return 0, 0, False

    if not contents.strip():
        return 0, 0, True

    fire_objects = 0
    smoke_objects = 0
    lines = contents.splitlines()
    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            result.issues.append(
                DatasetIssue(
                    code="malformed_label_line",
                    message=f"Empty annotation line at line {line_number}.",
                    severity="error",
                    category="YOLO Label Validation",
                    path=label_path,
                    split=split_name,
                )
            )
            continue

        values = stripped.split()
        if len(values) != 5:
            result.issues.append(
                DatasetIssue(
                    code="wrong_number_of_values",
                    message=f"Expected 5 values, got {len(values)} at line {line_number}.",
                    severity="error",
                    category="YOLO Label Validation",
                    path=label_path,
                    split=split_name,
                )
            )
            continue

        try:
            class_id = int(float(values[0]))
            coords = [float(value) for value in values[1:]]
        except ValueError:
            result.issues.append(
                DatasetIssue(
                    code="invalid_annotation_value",
                    message=f"Non-numeric annotation values at line {line_number}.",
                    severity="error",
                    category="YOLO Label Validation",
                    path=label_path,
                    split=split_name,
                )
            )
            continue

        if class_id < 0 or class_id >= num_classes:
            result.issues.append(
                DatasetIssue(
                    code="class_id_out_of_range",
                    message=f"Class id {class_id} is outside [0, {num_classes - 1}] at line {line_number}.",
                    severity="error",
                    category="YOLO Label Validation",
                    path=label_path,
                    split=split_name,
                )
            )

        if len(coords) != 4:
            result.issues.append(
                DatasetIssue(
                    code="wrong_coordinate_count",
                    message=f"Expected 4 coordinate values at line {line_number}.",
                    severity="error",
                    category="YOLO Label Validation",
                    path=label_path,
                    split=split_name,
                )
            )
            continue

        if any(coord < 0.0 or coord > 1.0 for coord in coords):
            result.issues.append(
                DatasetIssue(
                    code="coordinate_out_of_bounds",
                    message=f"Coordinates must be in [0,1] at line {line_number}.",
                    severity="error",
                    category="YOLO Label Validation",
                    path=label_path,
                    split=split_name,
                )
            )

        x_center, y_center, width, height = coords
        if width <= 0.0 or height <= 0.0:
            result.issues.append(
                DatasetIssue(
                    code="invalid_bbox_size",
                    message=f"Invalid bounding box width/height at line {line_number}.",
                    severity="error",
                    category="YOLO Label Validation",
                    path=label_path,
                    split=split_name,
                )
            )

        if x_center - width / 2 < 0.0 or x_center + width / 2 > 1.0 or y_center - height / 2 < 0.0 or y_center + height / 2 > 1.0:
            result.issues.append(
                DatasetIssue(
                    code="bbox_out_of_frame",
                    message=f"Bounding box extends outside image frame at line {line_number}.",
                    severity="error",
                    category="YOLO Label Validation",
                    path=label_path,
                    split=split_name,
                )
            )

        if class_id == 0:
            fire_objects += 1
        elif class_id == 1:
            smoke_objects += 1

    return fire_objects, smoke_objects, False


def validate_image_file(image_path: Path, split_name: str, result: DatasetVerificationResult) -> bool:
    if image_path.stat().st_size == 0:
        result.issues.append(
            DatasetIssue(
                code="zero_byte_image",
                message="Image file is zero bytes.",
                severity="error",
                category="Image Validation",
                path=image_path,
                split=split_name,
            )
        )
        return False

    try:
        with Image.open(image_path) as image:
            image.verify()
    except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError) as exc:
        result.issues.append(
            DatasetIssue(
                code="corrupt_or_unreadable_image",
                message=f"Image could not be opened: {exc}",
                severity="error",
                category="Image Validation",
                path=image_path,
                split=split_name,
            )
        )
        return False
    return True


def inspect_split(result: DatasetVerificationResult, split_name: str, num_classes: int) -> None:
    images_dir = result.splits[split_name]["images"]
    labels_dir = result.splits[split_name]["labels"]
    image_paths = list_images(images_dir)
    label_paths = list_labels(labels_dir)

    result.summaries[split_name] = SplitSummary(name=split_name, images=len(image_paths), labels=len(label_paths))

    image_basename_map = {image_path.stem: image_path for image_path in image_paths}
    label_basename_map = {label_path.stem: label_path for label_path in label_paths}

    for image_path in tqdm(image_paths, desc=f"Validating images ({split_name})", unit="image"):
        valid = validate_image_file(image_path, split_name, result)
        if not valid:
            result.summaries[split_name].corrupt_images += 1

    for label_path in tqdm(label_paths, desc=f"Validating labels ({split_name})", unit="label"):
        fire_objects, smoke_objects, is_negative = validate_label_file(label_path, split_name, num_classes, result)
        result.summaries[split_name].fire_objects += fire_objects
        result.summaries[split_name].smoke_objects += smoke_objects
        if is_negative:
            result.summaries[split_name].negative_images += 1
        else:
            result.summaries[split_name].positive_images += 1

    missing_labels = set(image_basename_map) - set(label_basename_map)
    missing_images = set(label_basename_map) - set(image_basename_map)

    for basename in sorted(missing_labels):
        result.summaries[split_name].missing_labels += 1
        result.issues.append(
            DatasetIssue(
                code="missing_label_for_image",
                message=f"Image '{basename}' has no corresponding label file.",
                severity="error",
                category="Image/Label Matching",
                split=split_name,
                path=image_basename_map[basename],
            )
        )

    for basename in sorted(missing_images):
        result.summaries[split_name].missing_images += 1
        result.issues.append(
            DatasetIssue(
                code="missing_image_for_label",
                message=f"Label '{basename}' has no corresponding image file.",
                severity="error",
                category="Image/Label Matching",
                split=split_name,
                path=label_basename_map[basename],
            )
        )

    result.summaries[split_name].positive_images = (
        result.summaries[split_name].positive_images
        if result.summaries[split_name].positive_images > 0
        else result.summaries[split_name].labels - result.summaries[split_name].negative_images
    )


def detect_duplicate_filenames(result: DatasetVerificationResult) -> None:
    basename_index: Dict[str, List[Tuple[str, Path]]] = {}

    for split_name, paths in result.splits.items():
        for image_path in list_images(paths["images"]):
            basename_index.setdefault(image_path.name, []).append((split_name, image_path))

    for basename, entries in basename_index.items():
        if len(entries) > 1:
            file_paths = [image_path for _, image_path in entries]
            for split_name, _ in entries:
                result.summaries[split_name].duplicate_images += 1
            result.issues.append(
                DatasetIssue(
                    code="duplicate_filename",
                    message=f"Duplicate image filename across splits: {basename}.",
                    severity="warning",
                    category="Duplicate Filenames",
                    path=file_paths[0],
                )
            )


def get_split_name_from_path(result: DatasetVerificationResult, path: Path) -> str:
    try:
        relative = path.relative_to(result.root)
    except ValueError:
        return "unknown"
    if relative.parts:
        return relative.parts[0]
    return "unknown"


def detect_duplicate_content(result: DatasetVerificationResult) -> None:
    image_hashes: Dict[str, List[Path]] = {}
    label_hashes: Dict[str, List[Path]] = {}

    for split_name, paths in result.splits.items():
        for image_path in list_images(paths["images"]):
            try:
                digest = compute_sha256(image_path)
            except Exception:
                continue
            image_hashes.setdefault(digest, []).append(image_path)

        for label_path in list_labels(paths["labels"]):
            text = read_label_file(label_path)
            if text is None:
                continue
            normalized_text = normalize_label_text(text)
            if not normalized_text:
                continue
            digest = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()
            label_hashes.setdefault(digest, []).append(label_path)

    result.duplicate_image_groups = {digest: paths for digest, paths in image_hashes.items() if len(paths) > 1}
    result.duplicate_label_groups = {digest: paths for digest, paths in label_hashes.items() if len(paths) > 1}

    for digest, paths in result.duplicate_image_groups.items():
        for path in paths:
            split_name = get_split_name_from_path(result, path)
            if split_name in result.summaries:
                result.summaries[split_name].duplicate_images += 1
        result.issues.append(
            DatasetIssue(
                code="duplicate_image_content",
                message=f"Exact duplicate image content found in {len(paths)} files.",
                severity="warning",
                category="Duplicate Images",
                path=paths[0],
            )
        )

    for digest, paths in result.duplicate_label_groups.items():
        for path in paths:
            split_name = get_split_name_from_path(result, path)
            if split_name in result.summaries:
                result.summaries[split_name].duplicate_labels += 1
        result.issues.append(
            DatasetIssue(
                code="duplicate_label_content",
                message=(
                    f"Duplicate label files found in {len(paths)} locations. "
                    "Identical YOLO annotation text across different images is common and does not necessarily indicate duplicate training samples."
                ),
                severity="warning",
                category="Duplicate Labels",
                path=paths[0],
            )
        )


def render_summary_table(result: DatasetVerificationResult) -> None:
    console = Console()
    table = Table(title="Merged Dataset Verification Summary")
    table.add_column("Split", style="bold cyan")
    table.add_column("Images", justify="right")
    table.add_column("Labels", justify="right")
    table.add_column("Positive", justify="right")
    table.add_column("Negative", justify="right")
    table.add_column("Fire", justify="right")
    table.add_column("Smoke", justify="right")
    table.add_column("Duplicate Images", justify="right")
    table.add_column("Duplicate Labels", justify="right")
    table.add_column("Corrupt Images", justify="right")
    table.add_column("Missing Labels", justify="right")
    table.add_column("Missing Images", justify="right")

    for split_name in ("train", "valid", "test"):
        summary = result.summaries.get(split_name, SplitSummary(name=split_name))
        table.add_row(
            split_name,
            str(summary.images),
            str(summary.labels),
            str(summary.positive_images),
            str(summary.negative_images),
            str(summary.fire_objects),
            str(summary.smoke_objects),
            str(summary.duplicate_images),
            str(summary.duplicate_labels),
            str(summary.corrupt_images),
            str(summary.missing_labels),
            str(summary.missing_images),
        )

    total_row = (
        "TOTAL",
        str(result.total_images),
        str(result.total_labels),
        str(result.total_positive_images),
        str(result.total_negative_images),
        str(result.total_fire_objects),
        str(result.total_smoke_objects),
        str(result.total_duplicate_images),
        str(result.total_duplicate_labels),
        str(result.total_corrupt_images),
        str(result.total_missing_labels),
        str(result.total_missing_images),
    )
    table.add_row(*total_row, style="bold yellow")
    console.print(table)


def save_markdown_report(report_path: Path, title: str, result: DatasetVerificationResult, include_duplicates: bool = False) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        f"# {title}",
        "",
        f"Generated from dataset: `{result.root.as_posix()}`",
        "",
        "## Summary",
        "",
        f"- Overall status: **{result.overall_status}**",
        f"- PASS: **{result.overall_status == 'PASS'}**",
        f"- WARNING: **{result.overall_status == 'WARNING'}**",
        f"- FAIL: **{result.overall_status == 'FAIL'}**",
        "",
        "## Issues",
        "",
    ]

    grouped: Dict[str, List[DatasetIssue]] = {}
    for issue in result.issues:
        if include_duplicates or issue.category not in {"Duplicate Images", "Duplicate Labels"}:
            grouped.setdefault(issue.category, []).append(issue)

    if not grouped:
        lines.append("No issues found.")
    else:
        for category, issues in sorted(grouped.items()):
            lines.append(f"### {category}")
            lines.append("")
            for issue in issues:
                lines.append(issue.to_markdown(project_root=get_project_root()))
            lines.append("")

    if include_duplicates:
        lines.extend(["## Duplicate Image Groups", ""])
        if not result.duplicate_image_groups:
            lines.append("No duplicate images detected.")
        else:
            for digest, paths in result.duplicate_image_groups.items():
                lines.append(f"- SHA256 `{digest}` has {len(paths)} files:")
                for path in paths:
                    relative = path.relative_to(get_project_root()) if path.is_absolute() else path
                    lines.append(f"  - `{relative.as_posix()}`")
                lines.append("")

        lines.extend(["## Duplicate Label Groups", ""])
        lines.append(
            "Note: identical YOLO annotation text across different images is common and does not necessarily indicate duplicate training samples."
        )
        lines.append("")
        if not result.duplicate_label_groups:
            lines.append("No duplicate label files detected.")
        else:
            for digest, paths in result.duplicate_label_groups.items():
                lines.append(f"- SHA256 `{digest}` has {len(paths)} files:")
                for path in paths:
                    relative = path.relative_to(get_project_root()) if path.is_absolute() else path
                    lines.append(f"  - `{relative.as_posix()}`")
                lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def draw_annotations_on_image(image_path: Path, annotations: List[Tuple[int, float, float, float, float]], output_path: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Unable to load image for annotation drawing: {image_path}")

    height, width = image.shape[:2]
    label_colors = {0: (0, 255, 0), 1: (255, 0, 0)}

    for class_id, x_center, y_center, box_width, box_height in annotations:
        x1 = int(max((x_center - box_width / 2) * width, 0))
        y1 = int(max((y_center - box_height / 2) * height, 0))
        x2 = int(min((x_center + box_width / 2) * width, width - 1))
        y2 = int(min((y_center + box_height / 2) * height, height - 1))
        color = label_colors.get(class_id, (255, 255, 255))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=2)
        label_text = DEFAULT_CLASSES[class_id] if class_id < len(DEFAULT_CLASSES) else str(class_id)
        cv2.putText(image, label_text, (x1, max(y1 - 8, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def select_visual_inspection_samples(result: DatasetVerificationResult) -> List[Tuple[str, Path]]:
    samples: List[Tuple[str, Path]] = []
    for split_name, paths in result.splits.items():
        for image_path in list_images(paths["images"]):
            samples.append((split_name, image_path))
    if not samples:
        return []
    return random.sample(samples, min(RANDOM_SAMPLE_COUNT, len(samples)))


def load_annotations_for_image(label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    contents = read_label_file(label_path)
    if not contents:
        return []

    annotations: List[Tuple[int, float, float, float, float]] = []
    for line in contents.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        values = stripped.split()
        if len(values) != 5:
            continue
        try:
            class_id = int(float(values[0]))
            coords = [float(value) for value in values[1:]]
        except ValueError:
            continue
        annotations.append((class_id, coords[0], coords[1], coords[2], coords[3]))
    return annotations


def save_inspection_samples(result: DatasetVerificationResult) -> None:
    output_root = get_project_root() / "outputs" / "verification_samples"
    selected = select_visual_inspection_samples(result)
    if not selected:
        return

    for split_name, image_path in tqdm(selected, desc="Creating visual inspection samples", unit="image"):
        label_path = result.splits[split_name]["labels"] / f"{image_path.stem}.txt"
        output_path = output_root / split_name / f"{image_path.stem}_verification.png"
        annotations: List[Tuple[int, float, float, float, float]] = []
        if label_path.exists():
            annotations = load_annotations_for_image(label_path)

        try:
            if annotations:
                draw_annotations_on_image(image_path, annotations, output_path)
            else:
                image = Image.open(image_path).convert("RGB")
                output_path.parent.mkdir(parents=True, exist_ok=True)
                image.save(output_path)
                with Image.open(output_path) as saved:
                    canvas = cv2.cvtColor(np.array(saved), cv2.COLOR_RGB2BGR)
                    text = "NEGATIVE SAMPLE"
                    cv2.putText(canvas, text, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.imwrite(str(output_path), canvas)
        except Exception:
            continue


def run_verification(dataset_root: Path, num_classes: int) -> DatasetVerificationResult:
    result = DatasetVerificationResult(root=dataset_root, splits=collect_split_dirs(dataset_root))
    validate_structure(result)

    for split_name in result.splits:
        if result.splits[split_name]["images"].exists() and result.splits[split_name]["labels"].exists():
            inspect_split(result, split_name, num_classes)

    detect_duplicate_filenames(result)
    detect_duplicate_content(result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify the merged Fire & Smoke dataset without modifying source files.")
    parser.add_argument("--dataset-root", default="dataset/merged", help="Path to the merged dataset root.")
    parser.add_argument("--config", default="config/dataset.yaml", help="Optional dataset config YAML for class names.")
    parser.add_argument("--report-dir", default="docs", help="Directory to write markdown reports.")
    parser.add_argument("--no-samples", action="store_true", help="Skip writing random visual inspection samples.")
    return parser.parse_args()


def main() -> int:
    logger = configure_logger()
    args = parse_args()
    project_root = get_project_root()
    dataset_root = project_root / args.dataset_root
    report_dir = project_root / args.report_dir

    classes, num_classes = load_dataset_config(project_root / args.config, logger)
    logger.info("Using dataset root: %s", dataset_root)
    logger.info("Classes: %s", classes)
    logger.info("Number of classes: %s", num_classes)

    if not dataset_root.exists():
        logger.error("Merged dataset root does not exist: %s", dataset_root)
        return 1

    result = run_verification(dataset_root, num_classes)

    if not args.no_samples:
        save_inspection_samples(result)

    render_summary_table(result)
    logger.info("Dataset Verification Complete")
    logger.info("Overall Status: %s", result.overall_status)
    logger.info("PASS: %s", result.overall_status == "PASS")
    logger.info("WARNING: %s", result.overall_status == "WARNING")
    logger.info("FAIL: %s", result.overall_status == "FAIL")
    logger.info("Images: %s", result.total_images)
    logger.info("Labels: %s", result.total_labels)
    logger.info("Positive Images: %s", result.total_positive_images)
    logger.info("Negative Images: %s", result.total_negative_images)
    logger.info("Fire Objects: %s", result.total_fire_objects)
    logger.info("Smoke Objects: %s", result.total_smoke_objects)
    logger.info("Duplicate Images: %s", result.total_duplicate_images)
    logger.info("Duplicate Labels: %s", result.total_duplicate_labels)
    logger.info("Corrupt Images: %s", result.total_corrupt_images)
    logger.info("Missing Labels: %s", result.total_missing_labels)
    logger.info("Missing Images: %s", result.total_missing_images)

    save_markdown_report(report_dir / "verification_report.md", "Merged Dataset Verification Report", result)
    save_markdown_report(report_dir / "duplicates_report.md", "Merged Dataset Duplicates Report", result, include_duplicates=True)

    return 0 if not result.has_critical_issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
