from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hazard_analysis import HazardAnalyzer
from hazard_classifier import HazardFeatureExtractor
from predictor import Predictor

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NEGATIVE_CATEGORY_ALIASES = {
    "cigarette": "cigarette",
    "dust": "dust",
    "gas stove": "gas_stove",
    "gas-stove": "gas_stove",
    "steam": "steam",
    "welding_1": "welding",
    "welding_2": "welding",
    "welding": "welding",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the hazard feature dataset from the real fire/smoke dataset and archive-based non-hazardous negatives.")
    parser.add_argument("--dataset-config", default=str(ROOT / "config" / "dataset.yaml"), help="Path to the dataset YAML.")
    parser.add_argument("--model", default=str(ROOT / "models" / "best.pt"), help="YOLO model to use for feature extraction.")
    parser.add_argument("--output", default=str(ROOT / "outputs" / "hazard_dataset"), help="Directory to save the generated feature dataset.")
    parser.add_argument("--negative-source", default=str(ROOT / "dataset" / "negatives"), help="Folder containing negative archive files.")
    parser.add_argument("--confidence", type=float, default=0.25, help="Minimum YOLO confidence for feature extraction.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO image size for feature extraction.")
    parser.add_argument("--device", default="auto", help="Device string for the detector.")
    parser.add_argument("--batch-size", type=int, default=32, help="YOLO inference batch size; images are loaded one batch at a time.")
    parser.add_argument("--progress-every", type=int, default=500, help="Print progress after this many source images.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on the number of images processed per split.")
    parser.add_argument("--max-per-category", type=int, default=None, help="Optional cap on examples per negative category to keep the pool balanced.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for balancing and splitting negative data.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a feature-extraction smoke test with 20 hazardous images per split and 10 negatives per category.")
    parser.add_argument("--allocation-smoke-test", action="store_true", help="Verify deterministic pre-extraction allocation only; no model inference or output files are created.")
    parser.add_argument("--verify-allocation-only", action="store_true", help="Verify and report the full pre-extraction allocation only; no model inference or output files are created.")
    return parser.parse_args()


def load_image_paths(dataset_config: Path) -> dict[str, list[Path]]:
    import yaml

    with dataset_config.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Dataset config is invalid: {dataset_config}")

    split_paths: dict[str, list[Path]] = {}
    for split_name in ("train", "valid", "test"):
        # Try both "valid" and "val" keys for validation split
        raw_path = payload.get(split_name) or (payload.get("val") if split_name == "valid" else None)
        if raw_path is None:
            continue
        base_path = Path(raw_path)
        if not base_path.is_absolute():
            base_path = (dataset_config.parent / base_path).resolve()
        if not base_path.exists():
            continue
        split_paths[split_name] = sorted(
            path for path in base_path.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    if not split_paths:
        raise ValueError(f"No train/valid/test image folders were found in {dataset_config}.")
    return split_paths


def normalize_negative_category(name: str) -> str:
    stem = Path(name).stem.lower().replace(" ", "_")
    for alias, normalized in NEGATIVE_CATEGORY_ALIASES.items():
        alias_key = alias.lower().replace(" ", "_")
        if stem == alias_key or alias_key in stem:
            return normalized
    return stem


def collect_negative_archive_paths(negative_dir: Path) -> list[Path]:
    if not negative_dir.exists():
        return []
    return sorted(path for path in negative_dir.iterdir() if path.is_file() and path.suffix.lower() == ".zip")


def infer_split_from_zip_name(path: str) -> str:
    normalized = path.replace("\\", "/").lower()
    if "/train/" in normalized or normalized.startswith("train/"):
        return "train"
    if "/valid/" in normalized or normalized.startswith("valid/"):
        return "valid"
    if "/test/" in normalized or normalized.startswith("test/"):
        return "test"
    return "train"


def digest_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def decode_image_payload(payload: bytes) -> np.ndarray | None:
    array = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def allocate_items_to_splits(items: list[dict[str, Any]], seed: int) -> dict[str, list[dict[str, Any]]]:
    """Deterministically allocate source items to train/valid/test before extraction.

    The allocation follows 70/15/15 proportions.  When at least three source
    items are available, each split receives at least one.  This is source
    allocation only: it never balances labels in validation or test.
    """
    split_names = ("train", "valid", "test")
    if not items:
        return {split: [] for split in split_names}

    ordered = list(items)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    total = len(ordered)
    ratios = {"train": 0.70, "valid": 0.15, "test": 0.15}
    counts = {split: 1 if total >= 3 else 0 for split in split_names}
    remaining = total - sum(counts.values())
    raw = {split: remaining * ratios[split] for split in split_names}
    for split in split_names:
        counts[split] += int(raw[split])
    remainder = remaining - sum(int(raw[split]) for split in split_names)
    # Stable tie-breaking makes the allocation reproducible across Python runs.
    for split in sorted(split_names, key=lambda split: (-((raw[split]) % 1), split))[:remainder]:
        counts[split] += 1

    allocated: dict[str, list[dict[str, Any]]] = {}
    start = 0
    for split in split_names:
        allocated[split] = ordered[start : start + counts[split]]
        start += counts[split]
    return allocated


def collect_balanced_negative_samples(negative_dir: Path, seed: int, max_per_category: int | None = None) -> dict[str, dict[str, list[dict[str, Any]]]]:
    archives = collect_negative_archive_paths(negative_dir)
    if not archives:
        return {}

    category_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for archive_path in archives:
        category = normalize_negative_category(archive_path.name)
        with zipfile.ZipFile(archive_path, "r") as archive:
            seen_hashes: set[str] = set()
            for member in archive.infolist():
                if member.is_dir():
                    continue
                name = member.filename
                if Path(name).suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                payload = archive.read(member)
                image_hash = digest_bytes(payload)
                if image_hash in seen_hashes:
                    continue
                seen_hashes.add(image_hash)
                category_members[category].append(
                    {
                        "archive": str(archive_path),
                        "member_name": name,
                        "image_hash": image_hash,
                    }
                )

    if not category_members:
        return {}

    balanced: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    category_counts = {category: len(items) for category, items in category_members.items()}
    # No explicit cap means use the full source pool.  Category caps are an
    # opt-in sampling control, not implicit balancing of the real dataset.
    cap = max_per_category if max_per_category is not None else max(category_counts.values()) if category_counts else 0
    if cap <= 0:
        return {}

    for category, items in sorted(category_members.items()):
        collected = list(items)
        category_rng = random.Random(f"{seed}:{category}")
        category_rng.shuffle(collected)
        category_items = collected[: min(len(collected), cap)]
        if not category_items:
            continue
        # ZIP-internal folders are metadata only.  Assign every selected source
        # image exactly once here, before feature extraction.
        balanced[category] = allocate_items_to_splits(category_items, seed=seed)
    return balanced


def collect_smoke_test_negative_samples(negative_dir: Path, limit_per_category: int = 20, seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    """Collect a limited number of negative samples for smoke testing, organized by category."""
    archives = collect_negative_archive_paths(negative_dir)
    if not archives:
        return {}

    category_samples: dict[str, list[dict[str, Any]]] = {}
    rng = random.Random(seed)

    for archive_path in archives:
        category = normalize_negative_category(archive_path.name)
        samples: list[dict[str, Any]] = []

        with zipfile.ZipFile(archive_path, "r") as archive:
            seen_hashes: set[str] = set()
            for member in archive.infolist():
                if member.is_dir():
                    continue
                name = member.filename
                if Path(name).suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                payload = archive.read(member)
                image_hash = digest_bytes(payload)
                if image_hash in seen_hashes:
                    continue
                seen_hashes.add(image_hash)
                samples.append({
                    "archive": str(archive_path),
                    "member_name": name,
                    "image_hash": image_hash,
                    "payload": payload,
                })

        if samples:
            rng.shuffle(samples)
            category_samples[category] = samples[:limit_per_category]

    return category_samples


def unwrap_prediction_results(result: Any) -> list[Any]:
    if result is None:
        return []
    if isinstance(result, (list, tuple)):
        return [entry for entry in result if entry is not None]
    return [result]


def chunked(items: Iterable[Any], chunk_size: int) -> Iterable[list[Any]]:
    """Yield bounded chunks without materializing the complete input."""
    if chunk_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    batch: list[Any] = []
    for item in items:
        batch.append(item)
        if len(batch) == chunk_size:
            yield batch
            batch = []
    if batch:
        yield batch


def read_negative_images(samples: list[dict[str, Any]]) -> list[tuple[dict[str, Any], np.ndarray]]:
    """Decode one bounded batch of ZIP members, keeping no archive payloads globally."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[str(sample["archive"])].append(sample)

    decoded: list[tuple[dict[str, Any], np.ndarray]] = []
    for archive_name, archive_samples in grouped.items():
        with zipfile.ZipFile(archive_name, "r") as archive:
            for sample in archive_samples:
                try:
                    image = decode_image_payload(archive.read(str(sample["member_name"])))
                except (KeyError, OSError, zipfile.BadZipFile) as exc:
                    print(f"[WARN] Unable to read zip negative {sample.get('member_name')}: {exc}")
                    continue
                if image is not None:
                    decoded.append((sample, image))
    return decoded


def build_rows_for_images(split_name: str, image_paths: Iterable[Path], predictor: Predictor, analyzer: HazardAnalyzer, label_name: str, source_name: str = "dataset", batch_size: int = 32, progress_every: int = 500) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    processed = 0
    model = predictor.load_model()
    for path_batch in chunked(image_paths, batch_size):
        try:
            raw_results = unwrap_prediction_results(predictor._infer(model, [str(path) for path in path_batch], batch_size=batch_size))
        except Exception as exc:
            print(f"[WARN] Unable to infer hazardous batch in {split_name}: {exc}")
            continue
        if len(raw_results) != len(path_batch):
            print(f"[WARN] Hazardous batch returned {len(raw_results)} results for {len(path_batch)} images; batch skipped.")
            continue
        for image_path, raw_result in zip(path_batch, raw_results):
            detections = predictor._result_to_detections(raw_result, source=str(image_path), frame_id=image_path.stem)
            if not detections:
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            for detection in detections:
                try:
                    analysis = analyzer.analyze_detection(detection, image_rgb)
                except Exception as exc:
                    print(f"[WARN] Feature extraction failed for {image_path}/{detection.class_name}: {exc}")
                    continue
                feature_row = HazardFeatureExtractor.extract(analysis)
                feature_row.update({"split": split_name, "image_path": str(image_path), "source_label": label_name, "source_name": source_name, "dataset_label": detection.class_name, "hazard_label": label_name, "yolo_class": detection.class_name, "yolo_confidence": float(detection.confidence)})
                rows.append(feature_row)
        processed += len(path_batch)
        if progress_every > 0 and (processed % progress_every < len(path_batch)):
            print(f"[PROGRESS] {split_name} hazardous: {processed} images processed")
    return rows


def build_rows_for_zip_negative_samples(category: str, samples: list[dict[str, Any]], predictor: Predictor, analyzer: HazardAnalyzer, split_name: str, batch_size: int = 32, progress_every: int = 500) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Extract features from negative samples.
    
    Returns:
        (rows, stats) where rows is list of feature dicts and stats tracks:
        - images_with_detections: count of images where YOLO found fire/smoke
        - images_with_zero_detections: count of images where YOLO found nothing
        - rows_from_detections: count of rows created from YOLO detections
        - rows_from_image_level: count of rows created from image-level analysis
    """
    rows: list[dict[str, Any]] = []
    stats = {
        "images_with_detections": 0,
        "images_with_zero_detections": 0,
        "rows_from_detections": 0,
        "rows_from_image_level": 0,
    }
    processed = 0
    model = predictor.load_model()
    for sample_batch in chunked(samples, batch_size):
        decoded = read_negative_images(sample_batch)
        if not decoded:
            processed += len(sample_batch)
            continue
        try:
            raw_results = unwrap_prediction_results(predictor._infer(model, [image for _, image in decoded], batch_size=batch_size))
        except Exception as exc:
            print(f"[WARN] Unable to infer zip-negative batch for {category}/{split_name}: {exc}")
            processed += len(sample_batch)
            continue
        if len(raw_results) != len(decoded):
            print(f"[WARN] Zip-negative batch returned {len(raw_results)} results for {len(decoded)} images; batch skipped.")
            processed += len(sample_batch)
            continue
        for (sample, image), raw_result in zip(decoded, raw_results):
            detections = predictor._result_to_detections(raw_result, source=sample.get("member_name"), frame_id=sample.get("image_hash"))
            if detections:
                stats["images_with_detections"] += 1
                for detection in detections:
                    try:
                        analysis = analyzer.analyze_detection(detection, image)
                    except Exception as exc:
                        print(f"[WARN] Feature extraction failed for zip negative {category}/{sample.get('member_name')}: {exc}")
                        continue
                    feature_row = HazardFeatureExtractor.extract(analysis)
                    feature_row.update({"split": split_name, "image_path": sample.get("member_name"), "source_label": "non_hazardous", "source_name": category, "dataset_label": detection.class_name, "hazard_label": "non_hazardous", "yolo_class": detection.class_name, "yolo_confidence": float(detection.confidence), "region_type": "detection"})
                    rows.append(feature_row)
                    stats["rows_from_detections"] += 1
            else:
                stats["images_with_zero_detections"] += 1
                try:
                    image_size = (image.shape[1], image.shape[0])
                    analysis = analyzer.analyze_full_image(image, image_size, source=sample.get("member_name"))
                except Exception as exc:
                    print(f"[WARN] Image-level feature extraction failed for zip negative {category}/{sample.get('member_name')}: {exc}")
                    continue
                feature_row = HazardFeatureExtractor.extract(analysis)
                feature_row.update({"split": split_name, "image_path": sample.get("member_name"), "source_label": "non_hazardous", "source_name": category, "dataset_label": "image", "hazard_label": "non_hazardous", "yolo_class": "none", "yolo_confidence": 0.0, "region_type": "image"})
                rows.append(feature_row)
                stats["rows_from_image_level"] += 1
        processed += len(sample_batch)
        if progress_every > 0 and (processed % progress_every < len(sample_batch)):
            print(f"[PROGRESS] {split_name} {category} negatives: {processed} images processed")
    
    return rows, stats


def balance_hazard_classes_per_split(rows: list[dict[str, Any]], train_only: bool = True, seed: int = 42) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    """Balance hazardous and non_hazardous classes WITHIN each split independently.
    
    CRITICAL: Keeps train/valid/test completely separate to prevent split leakage.
    
    Args:
        rows: All rows with 'split' field (train, valid, test)
        train_only: If True, only balance train split. Keep valid/test at natural distribution.
        seed: Random seed for reproducibility
    
    Returns:
        (balanced_rows, stats_per_split) where:
        - balanced_rows: All rows, each split independently balanced
        - stats_per_split: Dict of {split_name: stats} for each split
    """
    # Group rows by split
    split_rows: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    for row in rows:
        split = row.get("split", "train")
        if split not in split_rows:
            split_rows[split] = []
        split_rows[split].append(row)
    
    balanced: list[dict[str, Any]] = []
    stats_per_split: dict[str, dict[str, int]] = {}
    
    for split_name in ("train", "valid", "test"):
        split_data = split_rows.get(split_name, [])
        if not split_data:
            stats_per_split[split_name] = {"skipped": True, "count": 0}
            continue
        
        # Within this split, extract by class
        split_hazardous = [r for r in split_data if r.get("hazard_label") == "hazardous"]
        split_non_hazardous = [r for r in split_data if r.get("hazard_label") == "non_hazardous"]
        
        if not train_only or split_name != "train":
            # For valid/test: KEEP NATURAL DISTRIBUTION (no balancing)
            # This ensures validation/test metrics reflect real-world performance
            balanced.extend(split_data)
            stats_per_split[split_name] = {
                "original_hazardous": len(split_hazardous),
                "original_non_hazardous": len(split_non_hazardous),
                "final_hazardous": len(split_hazardous),
                "final_non_hazardous": len(split_non_hazardous),
                "hazardous_removed": 0,
                "note": "No balancing applied - natural distribution preserved for valid evaluation",
            }
        else:
            # For train split only: BALANCE TO 2:1 RATIO
            # This helps training despite class imbalance
            target_hazardous = min(len(split_hazardous), max(len(split_non_hazardous) * 2, 10))
            
            rng = random.Random(seed)
            rng.shuffle(split_hazardous)
            balanced_split_hazardous = split_hazardous[:int(target_hazardous)]
            
            # Combine and shuffle within this split only
            split_balanced = split_non_hazardous + balanced_split_hazardous
            rng.shuffle(split_balanced)
            balanced.extend(split_balanced)
            
            stats_per_split[split_name] = {
                "original_hazardous": len(split_hazardous),
                "original_non_hazardous": len(split_non_hazardous),
                "final_hazardous": len(balanced_split_hazardous),
                "final_non_hazardous": len(split_non_hazardous),
                "hazardous_removed": len(split_hazardous) - len(balanced_split_hazardous),
                "note": "Balanced to 2:1 ratio (train only)",
            }
    
    # Return all balanced rows with splits preserved
    return balanced, stats_per_split



def save_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def verify_source_split_allocation(
    hazardous_allocation: dict[str, int], negative_allocation: dict[str, dict[str, int]]
) -> None:
    """Require both source labels in every split before inference begins."""
    missing: list[str] = []
    for split_name in ("train", "valid", "test"):
        hazardous_count = hazardous_allocation.get(split_name, 0)
        non_hazardous_count = sum(counts.get(split_name, 0) for counts in negative_allocation.values())
        if hazardous_count <= 0:
            missing.append(f"{split_name}: hazardous=0")
        if non_hazardous_count <= 0:
            missing.append(f"{split_name}: non_hazardous=0")
    if missing:
        raise RuntimeError(
            "Pre-extraction split allocation is invalid; every split must contain both labels. "
            + "; ".join(missing)
        )


def main() -> int:
    args = parse_args()
    dataset_config = Path(args.dataset_config)
    output_dir = Path(args.output)
    dataset_splits = load_image_paths(dataset_config)
    
    # REPORT: Show pre-extraction split allocation
    print("\n=== PRE-EXTRACTION SPLIT ALLOCATION ===")
    print(f"\nHazardous samples (merged fire/smoke images):")
    hazardous_allocation = {}
    for split_name, image_paths in dataset_splits.items():
        if args.smoke_test or args.allocation_smoke_test:
            count = min(20, len(image_paths))
        elif args.limit is not None:
            count = min(int(args.limit), len(image_paths))
        else:
            count = len(image_paths)
        hazardous_allocation[split_name] = count
        print(f"  {split_name}: {count} images")
    
    print(f"\nNon-hazardous samples (negative ZIPs):")
    negative_dir = Path(args.negative_source)
    smoke_mode = args.smoke_test or args.allocation_smoke_test
    max_negatives_per_category = 10 if smoke_mode else args.max_per_category
    balanced_negatives = collect_balanced_negative_samples(negative_dir, seed=args.seed, max_per_category=max_negatives_per_category)
    
    # Report pre-extraction allocation for each category and split
    negative_allocation: dict[str, dict[str, int]] = {}
    for category in sorted(balanced_negatives.keys()):
        negative_allocation[category] = {}
        print(f"  {category}:")
        for split_name in ("train", "valid", "test"):
            samples = balanced_negatives[category].get(split_name, [])
            count = len(samples)
            negative_allocation[category][split_name] = count
            print(f"    {split_name}: {count} images")
    
    print(f"\nExpected split composition (BEFORE feature extraction):")
    for split_name in ("train", "valid", "test"):
        haz_count = hazardous_allocation.get(split_name, 0)
        non_haz_count = sum(negative_allocation.get(cat, {}).get(split_name, 0) for cat in negative_allocation)
        total = haz_count + non_haz_count
        print(f"  {split_name}: {haz_count} hazardous + {non_haz_count} non-hazardous = {total} source images")
        if haz_count > 0 and non_haz_count > 0:
            print(f"    ✓ Both classes present in {split_name}")
        elif haz_count > 0:
            print(f"    ⚠ Only hazardous in {split_name}")
        elif non_haz_count > 0:
            print(f"    ⚠ Only non-hazardous in {split_name}")

    verify_source_split_allocation(hazardous_allocation, negative_allocation)
    print("\nAllocation verification: PASS — both source labels are assigned to train, valid, and test.")
    if args.allocation_smoke_test or args.verify_allocation_only:
        print("Allocation-only verification complete; feature extraction was not run.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    predictor = Predictor(model_path=args.model, confidence_threshold=args.confidence, device=args.device, image_size=args.imgsz, verbose=False)
    analyzer = HazardAnalyzer()
    feature_rows: list[dict[str, Any]] = []

    print("\n=== STARTING FEATURE EXTRACTION ===\n")
    
    if args.smoke_test:
        # For smoke test, only process 20 hazardous images
        for split_name, image_paths in dataset_splits.items():
            image_paths_limited = image_paths[:20]  # Take only first 20
            rows = build_rows_for_images(split_name, image_paths_limited, predictor, analyzer, label_name="hazardous", source_name="fire_smoke_dataset", batch_size=args.batch_size, progress_every=args.progress_every)
            feature_rows.extend(rows)
    else:
        # Normal processing with limit if specified
        for split_name, image_paths in dataset_splits.items():
            if args.limit is not None:
                image_paths = image_paths[: int(args.limit)]
            rows = build_rows_for_images(split_name, image_paths, predictor, analyzer, label_name="hazardous", source_name="fire_smoke_dataset", batch_size=args.batch_size, progress_every=args.progress_every)
            feature_rows.extend(rows)

    negative_dir = Path(args.negative_source)
    negative_stats: dict[str, dict[str, int]] = {}  # Track stats per category
    
    # For both smoke test and normal mode, use split-aware negative collection
    # Smoke test uses smaller max-per-category to ensure both classes in all splits while staying fast
    # Using 10 per category to ensure each split gets at least 1-2 per category via 70/15/15 split
    max_negatives_per_category = 10 if args.smoke_test else args.max_per_category
    
    # Note: balanced_negatives was already loaded for the pre-extraction report above
    # Reuse it here instead of calling collect_balanced_negative_samples again
    if balanced_negatives:
        for category, split_map in sorted(balanced_negatives.items()):
            negative_stats[category] = {
                "images_with_detections": 0,
                "images_with_zero_detections": 0,
                "rows_from_detections": 0,
                "rows_from_image_level": 0,
            }
            # Iterate over splits and process negatives for each split
            for split_name in ("train", "valid", "test"):
                samples = split_map.get(split_name, [])
                if not samples:
                    continue
                rows, stats = build_rows_for_zip_negative_samples(category, samples, predictor, analyzer, split_name, batch_size=args.batch_size, progress_every=args.progress_every)
                feature_rows.extend(rows)
                # Accumulate stats per category
                for key in stats:
                    negative_stats[category][key] += stats[key]
    else:
        print("[WARN] No usable negative archives were found in the negative source directory; hazard labels may be insufficient for reliable training.")

    if not feature_rows:
        raise RuntimeError("No hazard feature rows were produced. Check the YOLO model and dataset inputs.")

    # Apply SPLIT-AWARE class balancing (train only, preserves valid/test natural distribution)
    print("\n=== APPLYING SPLIT-AWARE CLASS BALANCING ===")
    balanced_rows, balance_stats_per_split = balance_hazard_classes_per_split(feature_rows, train_only=True, seed=args.seed)
    
    for split_name in ("train", "valid", "test"):
        if split_name in balance_stats_per_split:
            stats = balance_stats_per_split[split_name]
            if stats.get("skipped"):
                print(f"\n{split_name}: (no data)")
            else:
                print(f"\n{split_name}:")
                print(f"  Original:  {stats['original_hazardous']:>4} hazardous, {stats['original_non_hazardous']:>4} non-hazardous")
                print(f"  Final:     {stats['final_hazardous']:>4} hazardous, {stats['final_non_hazardous']:>4} non-hazardous")
                if stats['hazardous_removed'] > 0:
                    print(f"  Removed:   {stats['hazardous_removed']:>4} hazardous rows")
                print(f"  Note:      {stats.get('note', '')}")

    csv_path = output_dir / "hazard_features.csv"
    summary_path = output_dir / "hazard_feature_summary.json"
    save_csv(balanced_rows, csv_path)

    # Build detailed counts by source category and split
    hazardous_counts: dict[str, int] = defaultdict(int)
    non_hazardous_counts: dict[str, int] = defaultdict(int)
    split_counts: dict[str, int] = defaultdict(int)
    split_label_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"hazardous": 0, "non_hazardous": 0})
    region_type_counts: dict[str, int] = defaultdict(int)  # Track detection vs image-level
    
    for row in balanced_rows:
        split_name = str(row.get("split", "unknown"))
        split_counts[split_name] += 1
        hazard_label = str(row.get("hazard_label", "")).lower()
        source_name = str(row.get("source_name", "unknown"))
        region_type = str(row.get("region_type", "detection"))  # Default to detection if not specified
        
        region_type_counts[region_type] += 1
        
        if hazard_label == "hazardous":
            hazardous_counts[source_name] += 1
            split_label_counts[split_name]["hazardous"] += 1
        elif hazard_label == "non_hazardous":
            non_hazardous_counts[source_name] += 1
            split_label_counts[split_name]["non_hazardous"] += 1

    total_hazardous = sum(hazardous_counts.values())
    total_non_hazardous = sum(non_hazardous_counts.values())

    summary = {
        "dataset": str(dataset_config),
        "model": str(args.model),
        "total_rows": len(balanced_rows),
        "hazardous_total": total_hazardous,
        "non_hazardous_total": total_non_hazardous,
        "hazardous_to_non_hazardous_ratio": round(total_hazardous / max(1, total_non_hazardous), 2),
        "split_counts": dict(sorted(split_counts.items())),
        "split_label_counts": {split: dict(counts) for split, counts in sorted(split_label_counts.items())},
        "hazardous_counts": dict(sorted(hazardous_counts.items())),
        "non_hazardous_counts": dict(sorted(non_hazardous_counts.items())),
        "region_type_counts": dict(sorted(region_type_counts.items())),
        "negative_categories_present": sorted(list(non_hazardous_counts.keys())),
        "negative_sampling_stats": negative_stats,
        "class_balancing_per_split": balance_stats_per_split,
        "balancing_strategy": "Train split balanced to 2:1 ratio. Valid/test kept at natural distribution for meaningful evaluation.",
        "furnace_present": False,
        "note": "Dataset uses region_type='detection' for YOLO-detected regions and region_type='image' for image-level features from negatives with zero detections.",
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== DATASET SUMMARY ===")
    print(f"Saved hazard feature dataset to: {csv_path}")
    print(f"Saved hazard feature summary to: {summary_path}")
    print(f"\nTotal feature rows (after balancing): {len(balanced_rows)}")
    print(f"Hazardous: {total_hazardous}")
    print(f"Non-hazardous: {total_non_hazardous}")
    print(f"Ratio: {round(total_hazardous / max(1, total_non_hazardous), 2)}:1 (hazardous:non-hazardous)")
    
    print(f"\nRegion type breakdown:")
    for region_type in sorted(region_type_counts.keys()):
        count = region_type_counts[region_type]
        print(f"  {region_type}: {count}")
    
    print(f"\nSplit-wise distribution (after balancing):")
    for split in sorted(split_label_counts.keys()):
        counts = split_label_counts[split]
        print(f"  {split}: hazardous={counts['hazardous']}, non-hazardous={counts['non_hazardous']}, total={counts['hazardous'] + counts['non_hazardous']}")
    
    # Print counts per negative category
    if non_hazardous_counts:
        print("\nNon-hazardous category breakdown (after balancing):")
        for category in sorted(non_hazardous_counts.keys()):
            count = non_hazardous_counts[category]
            print(f"  {category}: {count}")
    
    # Print negative sampling stats if available
    if negative_stats:
        print("\nNegative sampling statistics (before balancing):")
        for category in sorted(negative_stats.keys()):
            stats = negative_stats[category]
            print(f"  {category}:")
            print(f"    Images with YOLO detections: {stats['images_with_detections']}")
            print(f"    Images with zero detections: {stats['images_with_zero_detections']}")
            print(f"    Rows from detections: {stats['rows_from_detections']}")
            print(f"    Rows from image-level: {stats['rows_from_image_level']}")
    
    print(f"\nTotal split counts (after balancing): {dict(sorted(split_counts.items()))}")
    
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
