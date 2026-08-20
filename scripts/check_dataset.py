"""Read-only dataset inspection and reporting for YOLO-style image datasets.

This script scans every dataset discovered under the project's raw dataset
folder, validates image/label integrity, detects common annotation errors,
and writes a rich Markdown report without modifying any source data.
"""

from __future__ import annotations

import logging
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml
from PIL import Image, UnidentifiedImageError
from rich.console import Console
from rich.table import Table
from tqdm import tqdm


@dataclass
class DatasetIssue:
    """A single issue detected during dataset inspection."""

    code: str
    message: str
    severity: str = "error"
    path: Optional[Path] = None
    split: Optional[str] = None

    def to_markdown(self, project_root: Optional[Path] = None) -> str:
        """Render the issue as a Markdown bullet point."""
        prefix = "[ERROR]" if self.severity == "error" else "[WARNING]"
        location = ""
        if self.path is not None:
            display_path = self.path
            if project_root is not None and self.path.is_absolute():
                try:
                    display_path = self.path.relative_to(project_root)
                except ValueError:
                    display_path = self.path
            location = f" ({display_path.as_posix()})"
        return f"- {prefix} {self.code}: {self.message}{location}"


@dataclass
class SplitReport:
    """Per-split image and label statistics for a dataset."""

    name: str
    images_dir: Optional[Path] = None
    labels_dir: Optional[Path] = None
    image_count: int = 0
    label_count: int = 0
    issues: list[DatasetIssue] = field(default_factory=list)


@dataclass
class DatasetReport:
    """Full inspection report for one dataset."""

    dataset_name: str
    dataset_dir: Path
    config_path: Optional[Path]
    classes: list[str]
    num_classes: int
    splits: dict[str, SplitReport]
    issues: list[DatasetIssue] = field(default_factory=list)

    @property
    def problems(self) -> list[DatasetIssue]:
        """Return all error-level issues."""
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[DatasetIssue]:
        """Return all warning-level issues."""
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def overall_status(self) -> str:
        """Return a concise overall dataset status."""
        if self.problems:
            return "FAIL"
        if self.warnings:
            return "WARNING"
        return "PASS"


def configure_logging() -> logging.Logger:
    """Configure the package logger for console output."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    return logging.getLogger("dataset_inspector")


def resolve_project_root() -> Path:
    """Return the repository root based on the script location."""
    return Path(__file__).resolve().parent.parent


def discover_dataset_dirs(raw_root: Path) -> list[Path]:
    """Discover dataset directories under the raw dataset root."""
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw dataset root not found: {raw_root}")

    return sorted(path for path in raw_root.iterdir() if path.is_dir())


def find_config_path(dataset_dir: Path) -> Optional[Path]:
    """Locate the dataset configuration file in a dataset directory."""
    for candidate in ("dataset.yaml", "data.yaml"):
        config_path = dataset_dir / candidate
        if config_path.exists():
            return config_path
    return None


def load_dataset_config(config_path: Optional[Path], dataset_dir: Path) -> tuple[str, list[str], int]:
    """Load dataset metadata from a YAML config file."""
    dataset_name = dataset_dir.name
    classes: list[str] = []
    num_classes = 0

    if config_path is None:
        return dataset_name, classes, num_classes

    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if isinstance(data.get("names"), list) and data["names"]:
        classes = [str(item) for item in data["names"]]
    elif isinstance(data.get("classes"), list) and data["classes"]:
        classes = [str(item) for item in data["classes"]]

    if isinstance(data.get("nc"), int) and data["nc"] > 0:
        num_classes = data["nc"]
    elif classes:
        num_classes = len(classes)

    if isinstance(data.get("dataset"), str) and data["dataset"]:
        dataset_name = data["dataset"]
    elif isinstance(data.get("name"), str) and data["name"]:
        dataset_name = data["name"]

    return dataset_name, classes, num_classes


def collect_split_directories(dataset_dir: Path) -> dict[str, Path]:
    """Locate the supported split directories for a dataset."""
    splits: dict[str, Path] = {}

    if (dataset_dir / "train").exists():
        splits["train"] = dataset_dir / "train"

    validation_candidates = ["valid", "val"]
    for candidate in validation_candidates:
        candidate_path = dataset_dir / candidate
        if candidate_path.exists():
            splits["validation"] = candidate_path
            break

    if (dataset_dir / "test").exists():
        splits["test"] = dataset_dir / "test"

    return splits


def list_image_paths(images_dir: Path) -> list[Path]:
    """Return image files from a directory using common image extensions."""
    if not images_dir.exists():
        return []

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
    return sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )


def list_label_paths(labels_dir: Path) -> list[Path]:
    """Return label files from a directory."""
    if not labels_dir.exists():
        return []

    return sorted(path for path in labels_dir.iterdir() if path.is_file() and path.suffix.lower() == ".txt")


def validate_image(path: Path, split_name: str, issues: list[DatasetIssue]) -> None:
    """Inspect an image file for readability and corruption."""
    try:
        with Image.open(path) as image:
            image.verify()
    except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError) as exc:
        issues.append(
            DatasetIssue(
                code="corrupt_or_unreadable_image",
                message=f"Image could not be opened: {exc}",
                severity="error",
                path=path,
                split=split_name,
            )
        )


def parse_yolo_label_file(
    label_path: Path,
    split_name: str,
    num_classes: int,
    issues: list[DatasetIssue],
) -> None:
    """Validate a YOLO-format label file."""
    try:
        contents = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        issues.append(
            DatasetIssue(
                code="unreadable_label",
                message=f"Label file could not be read: {exc}",
                severity="error",
                path=label_path,
                split=split_name,
            )
        )
        return

    if not contents.strip():
        issues.append(
            DatasetIssue(
                code="empty_label_file",
                message="Label file is empty.",
                severity="error",
                path=label_path,
                split=split_name,
            )
        )
        return

    for line_number, line in enumerate(contents.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            issues.append(
                DatasetIssue(
                    code="malformed_annotation",
                    message="Encountered an empty annotation line.",
                    severity="error",
                    path=label_path,
                    split=split_name,
                )
            )
            continue

        values = stripped.split()
        if len(values) != 5:
            issues.append(
                DatasetIssue(
                    code="wrong_annotation_length",
                    message=f"Expected 5 values but found {len(values)} on line {line_number}.",
                    severity="error",
                    path=label_path,
                    split=split_name,
                )
            )
            continue

        try:
            class_id_raw = float(values[0])
            x_center = float(values[1])
            y_center = float(values[2])
            width = float(values[3])
            height = float(values[4])
        except ValueError:
            issues.append(
                DatasetIssue(
                    code="malformed_annotation",
                    message=f"Annotation values are not numeric on line {line_number}.",
                    severity="error",
                    path=label_path,
                    split=split_name,
                )
            )
            continue

        if not class_id_raw.is_integer():
            issues.append(
                DatasetIssue(
                    code="malformed_annotation",
                    message=f"Class id is not an integer on line {line_number}.",
                    severity="error",
                    path=label_path,
                    split=split_name,
                )
            )
            continue

        class_id = int(class_id_raw)
        if num_classes and (class_id < 0 or class_id >= num_classes):
            issues.append(
                DatasetIssue(
                    code="class_id_out_of_range",
                    message=f"Class id {class_id} is outside the configured range [0, {num_classes - 1}].",
                    severity="error",
                    path=label_path,
                    split=split_name,
                )
            )

        for coord_name, value in (
            ("x_center", x_center),
            ("y_center", y_center),
            ("width", width),
            ("height", height),
        ):
            if not 0.0 <= value <= 1.0:
                issues.append(
                    DatasetIssue(
                        code="coordinate_out_of_range",
                        message=f"{coord_name}={value} is outside [0, 1] on line {line_number}.",
                        severity="error",
                        path=label_path,
                        split=split_name,
                    )
                )


def inspect_dataset(dataset_dir: Path, logger: logging.Logger) -> DatasetReport:
    """Inspect one dataset directory for integrity issues."""
    config_path = find_config_path(dataset_dir)
    dataset_name, classes, num_classes = load_dataset_config(config_path, dataset_dir)
    splits = collect_split_directories(dataset_dir)

    split_reports: dict[str, SplitReport] = {}
    issues: list[DatasetIssue] = []

    for split_name in ("train", "validation", "test"):
        if split_name not in splits:
            issues.append(
                DatasetIssue(
                    code="missing_split",
                    message=f"Split '{split_name}' was not found.",
                    severity="warning",
                    path=dataset_dir,
                    split=split_name,
                )
            )
            continue

        split_dir = splits[split_name]
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"
        image_paths = list_image_paths(images_dir)
        label_paths = list_label_paths(labels_dir)

        split_issues: list[DatasetIssue] = []
        for image_path in image_paths:
            validate_image(image_path, split_name, split_issues)

        for label_path in label_paths:
            parse_yolo_label_file(label_path, split_name, num_classes, split_issues)

        image_stems = {path.stem.lower() for path in image_paths}
        label_stems = {path.stem.lower() for path in label_paths}
        missing_labels = sorted(image_stems - label_stems)
        missing_images = sorted(label_stems - image_stems)

        for stem in missing_labels:
            split_issues.append(
                DatasetIssue(
                    code="missing_label",
                    message=f"Image '{stem}' has no matching label file.",
                    severity="error",
                    path=images_dir,
                    split=split_name,
                )
            )

        for stem in missing_images:
            split_issues.append(
                DatasetIssue(
                    code="missing_image",
                    message=f"Label '{stem}' has no matching image file.",
                    severity="error",
                    path=labels_dir,
                    split=split_name,
                )
            )

        split_reports[split_name] = SplitReport(
            name=split_name,
            images_dir=images_dir,
            labels_dir=labels_dir,
            image_count=len(image_paths),
            label_count=len(label_paths),
            issues=split_issues,
        )
        issues.extend(split_issues)

    # Detect duplicate image filenames across the dataset.
    image_names: list[str] = []
    for split_report in split_reports.values():
        if split_report.images_dir and split_report.images_dir.exists():
            image_names.extend(path.name.lower() for path in list_image_paths(split_report.images_dir))

    duplicate_names = [name for name, count in Counter(image_names).items() if count > 1]
    for name in sorted(duplicate_names):
        issues.append(
            DatasetIssue(
                code="duplicate_image_filename",
                message=f"Duplicate image filename detected: {name}",
                severity="warning",
                path=None,
                split=None,
            )
        )

    logger.info("Inspected dataset %s", dataset_name)
    return DatasetReport(
        dataset_name=dataset_name,
        dataset_dir=dataset_dir,
        config_path=config_path,
        classes=classes,
        num_classes=num_classes,
        splits=split_reports,
        issues=issues,
    )


def render_summary_table(console: Console, reports: list[DatasetReport]) -> None:
    """Render a Rich table summarizing all datasets."""
    table = Table(title="Dataset Inspection Summary", header_style="bold cyan")
    table.add_column("Dataset", style="bold")
    table.add_column("Classes")
    table.add_column("Images (train/val/test)", justify="right")
    table.add_column("Labels (train/val/test)", justify="right")
    table.add_column("Status")

    for report in reports:
        train_images = report.splits.get("train", SplitReport("train")).image_count if "train" in report.splits else 0
        validation_images = report.splits.get("validation", SplitReport("validation")).image_count if "validation" in report.splits else 0
        test_images = report.splits.get("test", SplitReport("test")).image_count if "test" in report.splits else 0

        train_labels = report.splits.get("train", SplitReport("train")).label_count if "train" in report.splits else 0
        validation_labels = report.splits.get("validation", SplitReport("validation")).label_count if "validation" in report.splits else 0
        test_labels = report.splits.get("test", SplitReport("test")).label_count if "test" in report.splits else 0

        table.add_row(
            report.dataset_name,
            ", ".join(report.classes) if report.classes else "-",
            f"{train_images}/{validation_images}/{test_images}",
            f"{train_labels}/{validation_labels}/{test_labels}",
            report.overall_status,
        )

    console.print(table)


def write_markdown_report(reports: list[DatasetReport], report_path: Path) -> None:
    """Write a human-readable Markdown report for all discovered datasets."""
    lines: list[str] = ["# Dataset Report", "", "This report was generated by the read-only dataset inspection script.", ""]

    for report in reports:
        lines.extend(
            [
                f"## {report.dataset_name}",
                "",
                "### Dataset Name",
                f"- {report.dataset_name}",
                "",
                "### Classes",
                f"- {', '.join(report.classes) if report.classes else 'None'}",
                "",
                "### Images",
                f"- Train: {report.splits.get('train', SplitReport('train')).image_count}",
                f"- Validation: {report.splits.get('validation', SplitReport('validation')).image_count}",
                f"- Test: {report.splits.get('test', SplitReport('test')).image_count}",
                "",
                "### Labels",
                f"- Train: {report.splits.get('train', SplitReport('train')).label_count}",
                f"- Validation: {report.splits.get('validation', SplitReport('validation')).label_count}",
                f"- Test: {report.splits.get('test', SplitReport('test')).label_count}",
                "",
                "### Problems",
            ]
        )

        if report.problems:
            lines.extend(issue.to_markdown(project_root=project_root) for issue in report.problems)
        else:
            lines.append("- None")

        lines.extend(["", "### Warnings"])
        if report.warnings:
            lines.extend(issue.to_markdown(project_root=project_root) for issue in report.warnings)
        else:
            lines.append("- None")

        lines.extend(["", "### Overall Status", f"- {report.overall_status}", ""])

    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main() -> int:
    """Run the inspection workflow and return an exit code."""
    logger = configure_logging()
    project_root = resolve_project_root()
    raw_root = project_root / "dataset" / "raw"
    report_path = project_root / "docs" / "dataset_report.md"

    logger.info("Inspecting datasets under %s", raw_root)
    dataset_dirs = discover_dataset_dirs(raw_root)
    if not dataset_dirs:
        logger.warning("No datasets found under %s", raw_root)
        report_path.write_text("# Dataset Report\n\nNo datasets were found.\n", encoding="utf-8")
        return 0

    console = Console()
    reports: list[DatasetReport] = []
    for dataset_dir in tqdm(dataset_dirs, desc="Scanning datasets", unit="dataset"):
        reports.append(inspect_dataset(dataset_dir, logger))

    render_summary_table(console, reports)
    write_markdown_report(reports, report_path)

    problems_count = sum(len(report.problems) for report in reports)
    warning_count = sum(len(report.warnings) for report in reports)

    if problems_count:
        logger.error("Inspection completed with %d problem(s) and %d warning(s).", problems_count, warning_count)
        logger.info("Markdown report written to %s", report_path)
        return 1

    logger.info("Inspection completed with 0 problems and %d warning(s).", warning_count)
    logger.info("Markdown report written to %s", report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
