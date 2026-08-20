from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hazard_classifier import HazardClassifier
from predictor import Predictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the V2 fire/smoke + hazard pipeline.")
    parser.add_argument("--model", default=str(ROOT / "models" / "best.pt"), help="V1/V2 YOLO model to evaluate.")
    parser.add_argument("--hazard-model", default=str(ROOT / "models" / "hazard_classifier.pkl"), help="Trained second-stage hazard classifier.")
    parser.add_argument("--feature-file", default=str(ROOT / "outputs" / "hazard_dataset" / "hazard_features.csv"), help="Feature files for hazard evaluation.")
    parser.add_argument("--image-dir", default=str(ROOT / "dataset" / "merged" / "test" / "images"), help="Image directory used for YOLO evaluation.")
    parser.add_argument("--confidence", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO image size.")
    parser.add_argument("--device", default="auto", help="Device string.")
    return parser.parse_args()


def evaluate_hazard_classifier(feature_path: Path) -> dict[str, object]:
    if not feature_path.exists():
        return {
            "status": "missing",
            "message": f"Feature file not found: {feature_path}. Run scripts/extract_hazard_features.py first.",
            "precision": None,
            "recall": None,
            "f1": None,
            "accuracy": None,
            "confusion_matrix": None,
        }
    with feature_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    valid_rows = []
    valid_labels = []
    for row in rows:
        label = str(row.get("hazard_label", "")).strip().lower()
        if label in {"hazardous", "non_hazardous"}:
            valid_rows.append({key: row.get(key, 0) for key in row.keys() if key != "hazard_label"})
            valid_labels.append(label)
    if len(valid_rows) < 2:
        return {
            "status": "insufficient",
            "message": "Hazard labels are insufficient for a reliable evaluation; both hazardous and non_hazardous examples are required.",
            "precision": None,
            "recall": None,
            "f1": None,
            "accuracy": None,
            "confusion_matrix": None,
        }

    classifier = HazardClassifier.load(Path(args.hazard_model) if 'args' in globals() else ROOT / 'models' / 'hazard_classifier.pkl')
    predictions = [classifier.predict(row) for row in valid_rows]
    precision = precision_score(valid_labels, predictions, average="binary", pos_label="hazardous", zero_division=0)
    recall = recall_score(valid_labels, predictions, average="binary", pos_label="hazardous", zero_division=0)
    f1 = f1_score(valid_labels, predictions, average="binary", pos_label="hazardous", zero_division=0)
    accuracy = accuracy_score(valid_labels, predictions)
    cm = confusion_matrix(valid_labels, predictions, labels=["hazardous", "non_hazardous"])
    return {
        "status": "ok",
        "message": "Hazard classifier evaluated successfully.",
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "confusion_matrix": cm.tolist(),
    }


def main() -> int:
    args = parse_args()
    start_time = time.perf_counter()
    model_path = Path(args.model)
    predictor = Predictor(
        model_path=model_path,
        confidence_threshold=args.confidence,
        device=args.device,
        image_size=args.imgsz,
        verbose=False,
    )
    if not model_path.exists():
        raise FileNotFoundError(f"YOLO model not found: {model_path}")
    if model_path.suffix.lower() == '.pt':
        print(f"YOLO model: {model_path}")
    image_dir = Path(args.image_dir)
    print(f"Image directory: {image_dir}")
    if image_dir.exists():
        sample_count = len([p for p in image_dir.iterdir() if p.is_file()])
        print(f"Found {sample_count} image(s) for evaluation.")
    hazard_summary = evaluate_hazard_classifier(Path(args.feature_file))
    total_time = time.perf_counter() - start_time
    print(f"V2 evaluation total wall-time: {total_time:.2f}s")
    print(json.dumps({"hazard_summary": hazard_summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
