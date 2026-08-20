from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from hazard_classifier import FEATURE_COLUMNS, HazardClassifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the second-stage hazard classifier from extracted feature rows.")
    parser.add_argument("--feature-file", default=str(ROOT / "outputs" / "hazard_dataset" / "hazard_features.csv"), help="CSV file containing hazard features.")
    parser.add_argument("--output-dir", default=str(ROOT / "outputs" / "hazard_model"), help="Directory where the trained classifier will be saved.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def load_feature_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        raise ValueError(f"Feature dataset is empty: {path}")
    if "hazard_label" not in reader.fieldnames or "split" not in reader.fieldnames:
        raise ValueError("The feature dataset must include 'hazard_label' and 'split' columns from scripts/extract_hazard_features.py.")
    return rows


def prepare_labeled_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[str]]:
    feature_rows: list[dict[str, str]] = []
    labels: list[str] = []
    for row in rows:
        label = str(row.get("hazard_label", "")).strip().lower()
        if label in {"hazardous", "non_hazardous"}:
            feature_rows.append({key: row.get(key, 0) for key in FEATURE_COLUMNS})
            labels.append(label)
    return feature_rows, labels


def evaluate(classifier: HazardClassifier, rows: list[dict[str, str]], labels: list[str]) -> dict[str, object]:
    predictions = [classifier.predict(row) for row in rows]
    return {
        "examples": len(rows),
        "hazardous_examples": sum(label == "hazardous" for label in labels),
        "non_hazardous_examples": sum(label == "non_hazardous" for label in labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, average="binary", pos_label="hazardous", zero_division=0)),
        "recall": float(recall_score(labels, predictions, average="binary", pos_label="hazardous", zero_division=0)),
        "f1": float(f1_score(labels, predictions, average="binary", pos_label="hazardous", zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=["hazardous", "non_hazardous"]).tolist(),
    }


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    rows = load_feature_rows(Path(args.feature_file))
    train_rows, train_labels = prepare_labeled_rows([row for row in rows if row.get("split") == "train"])
    if len(train_rows) < 2 or len(set(train_labels)) < 2:
        raise ValueError("The train split requires at least one hazardous and one non_hazardous feature row.")

    classifier = HazardClassifier(random_state=args.seed)
    classifier.fit(train_rows, train_labels)
    split_metrics: dict[str, dict[str, object]] = {"train": evaluate(classifier, train_rows, train_labels)}
    for split_name in ("valid", "test"):
        split_rows, split_labels = prepare_labeled_rows([row for row in rows if row.get("split") == split_name])
        if split_rows:
            split_metrics[split_name] = evaluate(classifier, split_rows, split_labels)

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "hazard_classifier.pkl"
    metadata_path = output_dir / "hazard_classifier_metadata.json"
    classifier.save(model_path)
    metadata = {
        "version": classifier.version,
        "feature_names": classifier.feature_names,
        "training_examples": len(train_rows),
        "hazardous_examples": sum(label == "hazardous" for label in train_labels),
        "non_hazardous_examples": sum(label == "non_hazardous" for label in train_labels),
        "model_path": str(model_path),
        "split_metrics": split_metrics,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved hazard classifier to: {model_path}")
    print(f"Saved metadata to: {metadata_path}")
    for split_name, metrics in split_metrics.items():
        print(f"{split_name}: {metrics['examples']} examples, accuracy={metrics['accuracy']:.4f}, f1={metrics['f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
