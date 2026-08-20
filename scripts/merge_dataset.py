"""Merge YOLO-style datasets from the raw dataset folder into one normalized dataset.

The script copies images and labels from every discovered raw dataset into a
single merged dataset under dataset/merged while preserving the original source
files. It remaps class IDs to a canonical Fire/Smoke ordering and writes a
Markdown report describing the merge outcome.
"""

from __future__ import annotations

import logging
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml
from rich.console import Console
from rich.table import Table
from tqdm import tqdm


@dataclass
class MergeIssue:
    """A single warning or error emitted during the merge."""

    code: str
    message: str
    severity: str = "error"
    path: Optional[Path] = None

    def to_markdown(self, project_root: Optional[Path] = None) -> str:
        """Render the issue as a Markdown bullet."""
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
class DatasetMergeResult:
    """Per-dataset merge statistics and issues."""

    dataset_name: str
    source_dir: Path
    classes: list[str]
    class_mapping: dict[int, int]
    images_copied: int = 0
    labels_copied: int = 0
    negative_samples: int = 0
    renamed_files: int = 0
    issues: list[MergeIssue] = field(default_factory=list)


@dataclass
class MergeSummary:
    """Aggregate summary for the full merge operation."""

    datasets_processed: int = 0
    train_images: int = 0
    valid_images: int = 0
    test_images: int = 0
    total_images: int = 0
    labels: int = 0
    negative_samples: int = 0
    warnings: list[MergeIssue] = field(default_factory=list)
    errors: list[MergeIssue] = field(default_factory=list)
    merged_size_bytes: int = 0


def configure_logging() -> logging.Logger:
    """Create and configure a logger for the merge process."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    return logging.getLogger("dataset_merger")


def resolve_project_root() -> Path:
    """Resolve the project root from the current script location."""
    return Path(__file__).resolve().parent.parent


def discover_dataset_dirs(raw_root: Path) -> list[Path]:
    """Discover candidate dataset directories under the raw dataset root."""
    if not raw_root.exists():
        raise FileNotFoundError(f"Raw dataset root not found: {raw_root}")
    return sorted(path for path in raw_root.iterdir() if path.is_dir())


def find_config_path(dataset_dir: Path) -> Optional[Path]:
    """Locate a dataset.yaml or data.yaml file for a dataset directory."""
    for root in (dataset_dir, dataset_dir / "data"):
        if not root.exists():
            continue
        for candidate in ("dataset.yaml", "data.yaml"):
            config_path = root / candidate
            if config_path.exists():
                return config_path
    return None


def load_dataset_config(config_path: Optional[Path], dataset_dir: Path) -> tuple[str, list[str]]:
    """Load the dataset name and class names from a YAML config file."""
    dataset_name = dataset_dir.name
    classes: list[str] = []

    if config_path is None:
        return dataset_name, classes

    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if isinstance(data.get("names"), list) and data["names"]:
        classes = [str(item) for item in data["names"]]
    elif isinstance(data.get("classes"), list) and data["classes"]:
        classes = [str(item) for item in data["classes"]]

    if isinstance(data.get("dataset"), str) and data["dataset"]:
        dataset_name = data["dataset"]
    elif isinstance(data.get("name"), str) and data["name"]:
        dataset_name = data["name"]

    return dataset_name, classes


def locate_split_dirs(dataset_dir: Path) -> dict[str, Path]:
    """Find train/valid/test directories for a dataset, supporting both layouts."""
    split_dirs: dict[str, Path] = {}

    for root in (dataset_dir, dataset_dir / "data"):
        if not root.exists():
            continue

        if (root / "train").exists():
            split_dirs["train"] = root / "train"
        if (root / "valid").exists():
            split_dirs["valid"] = root / "valid"
        elif (root / "val").exists():
            split_dirs["valid"] = root / "val"
        if (root / "test").exists():
            split_dirs["test"] = root / "test"

    return split_dirs


def normalize_class_names(classes: list[str]) -> list[str]:
    """Return normalized class names as lowercase strings."""
    return [class_name.strip().lower() for class_name in classes]


def build_class_mapping(classes: list[str]) -> dict[int, int]:
    """Map original class IDs to canonical Fire/Smoke IDs."""
    if not classes:
        return {0: 0, 1: 1}

    normalized_classes = normalize_class_names(classes)
    mapping: dict[int, int] = {}
    for index, class_name in enumerate(normalized_classes):
        if class_name == "fire":
            mapping[index] = 0
        elif class_name == "smoke":
            mapping[index] = 1

    if len(classes) == 2 and set(mapping.values()) == {0, 1}:
        return mapping

    if len(classes) == 1:
        if normalized_classes[0] == "fire":
            return {0: 0}
        if normalized_classes[0] == "smoke":
            return {0: 1}

    return {0: 0, 1: 1}


def sanitize_name(name: str) -> str:
    """Clean a name so it can be safely used in file names."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-") or "dataset"


def list_image_paths(images_dir: Path) -> list[Path]:
    """Return image files from a directory."""
    if not images_dir.exists():
        return []
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
    return sorted(path for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() in extensions)


def list_label_paths(labels_dir: Path) -> list[Path]:
    """Return label files from a directory."""
    if not labels_dir.exists():
        return []
    return sorted(path for path in labels_dir.iterdir() if path.is_file() and path.suffix.lower() == ".txt")


def remap_label_content(content: str, class_mapping: dict[int, int]) -> tuple[str, bool]:
    """Rewrite YOLO class IDs according to the provided mapping."""
    if not content.strip():
        return content, False

    rewritten_lines: list[str] = []
    remapped = False

    for raw_line in content.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            rewritten_lines.append("")
            continue

        values = stripped.split()
        if len(values) != 5:
            rewritten_lines.append(raw_line)
            continue

        try:
            original_id = int(float(values[0]))
        except ValueError:
            rewritten_lines.append(raw_line)
            continue

        new_id = class_mapping.get(original_id, original_id)
        if new_id != original_id:
            remapped = True
        values[0] = str(new_id)
        rewritten_lines.append(" ".join(values))

    return "\n".join(rewritten_lines), remapped


def ensure_output_dirs(merged_root: Path) -> dict[str, Path]:
    """Create the required merged dataset folders."""
    output_dirs = {
        "train_images": merged_root / "train" / "images",
        "train_labels": merged_root / "train" / "labels",
        "valid_images": merged_root / "valid" / "images",
        "valid_labels": merged_root / "valid" / "labels",
        "test_images": merged_root / "test" / "images",
        "test_labels": merged_root / "test" / "labels",
    }
    for directory in output_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return output_dirs


def build_unique_pair_name(
    source_path: Path,
    dataset_name: str,
    used_image_names: set[str],
    used_label_names: set[str],
) -> tuple[str, bool]:
    """Build a collision-safe base name shared by an image and its label."""
    base_name = source_path.stem
    candidate_base = base_name
    renamed = False
    counter = 2

    while True:
        image_name = f"{candidate_base}{source_path.suffix}"
        label_name = f"{candidate_base}.txt"
        if image_name not in used_image_names and label_name not in used_label_names:
            return candidate_base, renamed

        if candidate_base == base_name:
            candidate_base = f"{sanitize_name(dataset_name)}_{base_name}"
            renamed = True
            continue

        candidate_base = f"{sanitize_name(dataset_name)}_{base_name}_{counter}"
        counter += 1
        renamed = True


def copy_split(
    source_split_dir: Path,
    split_name: str,
    merged_root: Path,
    dataset_name: str,
    class_mapping: dict[int, int],
    logger: logging.Logger,
) -> tuple[int, int, int, int, list[MergeIssue]]:
    """Copy images and labels for one split into the merged output."""
    images_dir = source_split_dir / "images"
    labels_dir = source_split_dir / "labels"

    if not images_dir.exists() and not labels_dir.exists():
        raise FileNotFoundError(f"Split directory is missing image and label folders: {source_split_dir}")

    output_dirs = ensure_output_dirs(merged_root)
    output_images_dir = output_dirs[f"{split_name}_images"]
    output_labels_dir = output_dirs[f"{split_name}_labels"]

    image_files = list_image_paths(images_dir)
    label_files = list_label_paths(labels_dir)
    image_stems = {path.stem for path in image_files}
    label_by_stem = {path.stem: path for path in label_files}

    used_image_names: set[str] = set(path.name for path in output_images_dir.iterdir() if path.is_file())
    used_label_names: set[str] = set(path.name for path in output_labels_dir.iterdir() if path.is_file())

    copied_images = 0
    copied_labels = 0
    renamed_files = 0
    issues: list[MergeIssue] = []
    copied_label_stems: set[str] = set()

    for image_path in tqdm(image_files, desc=f"Copying {split_name} images", leave=False):
        target_stem, was_renamed = build_unique_pair_name(image_path, dataset_name, used_image_names, used_label_names)
        target_image_name = f"{target_stem}{image_path.suffix}"
        target_image_path = output_images_dir / target_image_name
        if target_image_path.exists():
            logger.info("Skipping existing image %s", target_image_path)
            continue

        shutil.copy2(image_path, target_image_path)
        used_image_names.add(target_image_name)
        copied_images += 1
        if was_renamed:
            renamed_files += 1

        label_path = label_by_stem.get(image_path.stem)
        if not label_path:
            continue

        target_label_name = f"{target_stem}.txt"
        target_label_path = output_labels_dir / target_label_name
        if target_label_path.exists():
            logger.info("Skipping existing label %s", target_label_path)
            continue

        content = label_path.read_text(encoding="utf-8") if label_path.exists() else ""
        transformed_content, remapped = remap_label_content(content, class_mapping)
        target_label_path.write_text(transformed_content, encoding="utf-8")
        used_label_names.add(target_label_name)
        copied_label_stems.add(label_path.stem)
        copied_labels += 1
        if was_renamed:
            renamed_files += 1
        if not content.strip():
            issues.append(
                MergeIssue(
                    code="empty_label_file",
                    message="Copied an empty label file as a negative sample.",
                    severity="warning",
                    path=label_path,
                )
            )
        elif remapped:
            issues.append(
                MergeIssue(
                    code="class_remapped",
                    message="Remapped class IDs to the canonical Fire/Smoke ordering.",
                    severity="info",
                    path=label_path,
                )
            )

    for label_path in tqdm(label_files, desc=f"Copying {split_name} labels", leave=False):
        if label_path.stem in copied_label_stems:
            continue

        target_stem, was_renamed = build_unique_pair_name(label_path, dataset_name, used_image_names, used_label_names)
        target_label_name = f"{target_stem}.txt"
        target_label_path = output_labels_dir / target_label_name
        if target_label_path.exists():
            logger.info("Skipping existing label %s", target_label_path)
            continue

        content = label_path.read_text(encoding="utf-8") if label_path.exists() else ""
        transformed_content, remapped = remap_label_content(content, class_mapping)
        target_label_path.write_text(transformed_content, encoding="utf-8")
        used_label_names.add(target_label_name)
        copied_label_stems.add(label_path.stem)
        copied_labels += 1
        if was_renamed:
            renamed_files += 1
        if not content.strip():
            issues.append(
                MergeIssue(
                    code="empty_label_file",
                    message="Copied an empty label file as a negative sample.",
                    severity="warning",
                    path=label_path,
                )
            )
        elif remapped:
            issues.append(
                MergeIssue(
                    code="class_remapped",
                    message="Remapped class IDs to the canonical Fire/Smoke ordering.",
                    severity="info",
                    path=label_path,
                )
            )

    negative_samples = sum(1 for path in output_labels_dir.iterdir() if path.is_file() and not path.read_text(encoding="utf-8").strip())
    return copied_images, copied_labels, renamed_files, negative_samples, issues


def write_merge_report(summary: MergeSummary, results: list[DatasetMergeResult], report_path: Path) -> None:
    """Write a Markdown report summarizing the merge operation."""
    lines: list[str] = [
        "# Merge Report",
        "",
        "This report was generated by the merge workflow.",
        "",
        "## Datasets Merged",
    ]
    for result in results:
        lines.append(f"- {result.dataset_name}")

    lines.extend(
        [
            "",
            "## Images Copied",
            f"- Train: {summary.train_images}",
            f"- Validation: {summary.valid_images}",
            f"- Test: {summary.test_images}",
            f"- Total: {summary.total_images}",
            "",
            "## Labels Copied",
            f"- Total: {summary.labels}",
            f"- Negative Samples: {summary.negative_samples}",
            "",
            "## Files Renamed",
            f"- {sum(result.renamed_files for result in results)}",
            "",
            "## Class Remappings",
        ]
    )

    for result in results:
        remap_text = ", ".join(f"{src}->{dst}" for src, dst in sorted(result.class_mapping.items()))
        lines.append(f"- {result.dataset_name}: {remap_text}")

    lines.extend(["", "## Warnings"])
    if summary.warnings:
        lines.extend(issue.to_markdown(project_root=report_path.parent.parent) for issue in summary.warnings)
    else:
        lines.append("- None")

    lines.extend(["", "## Errors"])
    if summary.errors:
        lines.extend(issue.to_markdown(project_root=report_path.parent.parent) for issue in summary.errors)
    else:
        lines.append("- None")

    lines.extend(["", "## Total Merged Dataset Size", f"- {summary.merged_size_bytes} bytes", ""])

    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def render_summary_table(console: Console, summary: MergeSummary) -> None:
    """Render a Rich summary table for the merge operation."""
    table = Table(title="Merged Dataset Summary", header_style="bold cyan")
    table.add_column("Datasets")
    table.add_column("Train Images")
    table.add_column("Valid Images")
    table.add_column("Test Images")
    table.add_column("Labels")
    table.add_column("Status")

    table.add_row(
        str(summary.datasets_processed),
        str(summary.train_images),
        str(summary.valid_images),
        str(summary.test_images),
        str(summary.labels),
        "SUCCESS" if not summary.errors else "FAILED",
    )
    console.print(table)


def collect_final_stats(merged_root: Path) -> tuple[int, int, int, int, int, int]:
    """Count the files present in the merged dataset."""
    train_images = len(list_image_paths(merged_root / "train" / "images"))
    valid_images = len(list_image_paths(merged_root / "valid" / "images"))
    test_images = len(list_image_paths(merged_root / "test" / "images"))

    train_labels = len(list_label_paths(merged_root / "train" / "labels"))
    valid_labels = len(list_label_paths(merged_root / "valid" / "labels"))
    test_labels = len(list_label_paths(merged_root / "test" / "labels"))

    total_images = train_images + valid_images + test_images
    total_labels = train_labels + valid_labels + test_labels
    negative_samples = sum(1 for path in list_label_paths(merged_root / "train" / "labels") if not path.read_text(encoding="utf-8").strip())
    negative_samples += sum(1 for path in list_label_paths(merged_root / "valid" / "labels") if not path.read_text(encoding="utf-8").strip())
    negative_samples += sum(1 for path in list_label_paths(merged_root / "test" / "labels") if not path.read_text(encoding="utf-8").strip())
    return train_images, valid_images, test_images, total_images, total_labels, negative_samples


def main() -> int:
    """Run the full merge workflow and return a process exit code."""
    logger = configure_logging()
    project_root = resolve_project_root()
    raw_root = project_root / "dataset" / "raw"
    merged_root = project_root / "dataset" / "merged"
    report_path = project_root / "docs" / "merge_report.md"

    logger.info("Discovering datasets from %s", raw_root)
    dataset_dirs = discover_dataset_dirs(raw_root)
    if not dataset_dirs:
        logger.warning("No datasets found under %s", raw_root)
        report_path.write_text("# Merge Report\n\nNo datasets were found.\n", encoding="utf-8")
        return 0

    merged_root.mkdir(parents=True, exist_ok=True)
    console = Console()
    results: list[DatasetMergeResult] = []
    summary = MergeSummary()

    for dataset_dir in tqdm(dataset_dirs, desc="Merging datasets", unit="dataset"):
        config_path = find_config_path(dataset_dir)
        dataset_name, classes = load_dataset_config(config_path, dataset_dir)
        class_mapping = build_class_mapping(classes)
        split_dirs = locate_split_dirs(dataset_dir)

        if not split_dirs:
            logger.warning("No supported split folders found for %s", dataset_dir)
            continue

        dataset_result = DatasetMergeResult(
            dataset_name=dataset_name,
            source_dir=dataset_dir,
            classes=classes,
            class_mapping=class_mapping,
        )

        for split_name in ("train", "valid", "test"):
            if split_name not in split_dirs:
                continue
            source_split_dir = split_dirs[split_name]
            try:
                copied_images, copied_labels, renamed_files, negative_samples, issues = copy_split(
                    source_split_dir=source_split_dir,
                    split_name=split_name,
                    merged_root=merged_root,
                    dataset_name=dataset_name,
                    class_mapping=class_mapping,
                    logger=logger,
                )
            except FileNotFoundError as exc:
                logger.error("Skipping %s due to error: %s", dataset_dir, exc)
                dataset_result.issues.append(MergeIssue(code="missing_split_structure", message=str(exc), severity="error", path=dataset_dir))
                continue

            dataset_result.images_copied += copied_images
            dataset_result.labels_copied += copied_labels
            dataset_result.negative_samples += negative_samples
            dataset_result.renamed_files += renamed_files
            dataset_result.issues.extend(issues)

        results.append(dataset_result)
        summary.datasets_processed += 1

    summary.train_images, summary.valid_images, summary.test_images, summary.total_images, summary.labels, summary.negative_samples = collect_final_stats(merged_root)
    summary.merged_size_bytes = sum(path.stat().st_size for path in merged_root.rglob("*") if path.is_file())

    for result in results:
        summary.warnings.extend([issue for issue in result.issues if issue.severity == "warning"])
        summary.errors.extend([issue for issue in result.issues if issue.severity == "error"])

    render_summary_table(console, summary)
    write_merge_report(summary, results, report_path)

    console.print(f"[bold]Datasets processed[/bold]: {summary.datasets_processed}")
    console.print(f"[bold]Total Train Images[/bold]: {summary.train_images}")
    console.print(f"[bold]Total Validation Images[/bold]: {summary.valid_images}")
    console.print(f"[bold]Total Test Images[/bold]: {summary.test_images}")
    console.print(f"[bold]Total Images[/bold]: {summary.total_images}")
    console.print(f"[bold]Total Labels[/bold]: {summary.labels}")
    console.print(f"[bold]Total Negative Samples[/bold]: {summary.negative_samples}")
    console.print(f"[bold]Overall Status[/bold]: {'SUCCESS' if not summary.errors else 'FAILED'}")

    logger.info("Merge completed successfully")
    return 0 if not summary.errors else 1


if __name__ == "__main__":
    sys.exit(main())
