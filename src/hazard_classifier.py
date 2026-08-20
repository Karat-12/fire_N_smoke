from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hazard_analysis import HazardAnalysisResult, HazardDecision

FEATURE_COLUMNS: tuple[str, ...] = (
    "yolo_confidence",
    "yolo_class_fire",
    "yolo_class_smoke",
    "mean_hue",
    "mean_saturation",
    "mean_value",
    "high_saturation_ratio",
    "high_value_ratio",
    "mean_brightness",
    "max_brightness",
    "p95_brightness",
    "bright_pixel_ratio",
    "width",
    "height",
    "area",
    "normalized_area",
    "aspect_ratio",
)

LABEL_ALIASES = {
    "hazardous": "hazardous",
    "fire": "hazardous",
    "smoke": "hazardous",
    "danger": "hazardous",
    "safe": "non_hazardous",
    "non_hazardous": "non_hazardous",
    "benign": "non_hazardous",
    "unknown": "unknown",
    "none": "unknown",
    "missing": "unknown",
}


class HazardFeatureExtractor:
    """Normalize hazard-analysis output into model-ready feature vectors."""

    @staticmethod
    def _value(sample: Mapping[str, Any], key: str, default: float = 0.0) -> float:
        value = sample.get(key, default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    @classmethod
    def extract(cls, analysis_result: HazardAnalysisResult) -> dict[str, float]:
        detection = analysis_result.detection
        feature_row: dict[str, float] = {
            "yolo_confidence": float(detection.confidence),
            "yolo_class_fire": 1.0 if detection.class_name.lower() == "fire" else 0.0,
            "yolo_class_smoke": 1.0 if detection.class_name.lower() == "smoke" else 0.0,
            "mean_hue": float(analysis_result.hsv.mean_hue),
            "mean_saturation": float(analysis_result.hsv.mean_saturation),
            "mean_value": float(analysis_result.hsv.mean_value),
            "high_saturation_ratio": float(analysis_result.hsv.high_saturation_ratio),
            "high_value_ratio": float(analysis_result.hsv.high_value_ratio),
            "mean_brightness": float(analysis_result.intensity.mean_brightness),
            "max_brightness": float(analysis_result.intensity.max_brightness),
            "p95_brightness": float(analysis_result.intensity.p95_brightness),
            "bright_pixel_ratio": float(analysis_result.intensity.bright_pixel_ratio),
            "width": float(analysis_result.region.width),
            "height": float(analysis_result.region.height),
            "area": float(analysis_result.region.area),
            "normalized_area": float(analysis_result.region.normalized_area),
            "aspect_ratio": float(analysis_result.region.aspect_ratio),
        }
        return feature_row

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> dict[str, float]:
        feature_row = {column: cls._value(payload, column) for column in FEATURE_COLUMNS}
        return feature_row

    @staticmethod
    def feature_matrix(samples: Sequence[Mapping[str, Any]]) -> np.ndarray:
        rows = []
        for sample in samples:
            rows.append([float(sample.get(column, 0.0)) for column in FEATURE_COLUMNS])
        if not rows:
            return np.empty((0, len(FEATURE_COLUMNS)), dtype=float)
        return np.asarray(rows, dtype=float)


class HazardClassifier:
    """Lightweight second-stage classifier trained from hazard-analysis features."""

    def __init__(self, model_path: Optional[str | Path] = None, random_state: int = 42) -> None:
        self.random_state = int(random_state)
        self.feature_names = list(FEATURE_COLUMNS)
        self.model: Optional[Pipeline] = None
        self.model_path = Path(model_path) if model_path is not None else None
        self.version = "hazard-v2"
        self.metadata: dict[str, Any] = {"feature_names": list(self.feature_names), "version": self.version}
        if self.model_path is not None and self.model_path.exists():
            self.load(self.model_path)

    @staticmethod
    def _normalize_label(value: Any) -> str:
        label = str(value).strip().lower()
        if not label:
            return "unknown"
        return LABEL_ALIASES.get(label, label)

    def check_training_ready(self, feature_data: Mapping[str, Any] | None, labels: Optional[Sequence[Any]] = None) -> dict[str, Any]:
        missing_fields = [name for name in self.feature_names if name not in (feature_data or {})]
        if feature_data is None:
            return {
                "ready": False,
                "missing_fields": list(self.feature_names),
                "message": "No feature data was supplied for hazard-classifier training.",
            }
        if missing_fields:
            return {
                "ready": False,
                "missing_fields": missing_fields,
                "message": "The hazard feature dataset is missing required fields for model training.",
            }
        if labels is not None and len(labels) == 0:
            return {
                "ready": False,
                "missing_fields": ["hazard_label"],
                "message": "No hazard labels were supplied for model training.",
            }
        return {"ready": True, "missing_fields": [], "message": "Hazard feature dataset is ready for training."}

    def fit(self, feature_rows: Sequence[Mapping[str, Any]], labels: Sequence[Any]) -> "HazardClassifier":
        if len(feature_rows) != len(labels):
            raise ValueError("Feature rows and labels must have the same length.")
        if not feature_rows:
            raise ValueError("At least one feature row is required for training.")

        prepared_rows = [HazardFeatureExtractor.from_mapping(row) for row in feature_rows]
        normalized_labels = [self._normalize_label(label) for label in labels]
        valid_rows = []
        valid_labels = []
        for row, label in zip(prepared_rows, normalized_labels):
            if label in {"hazardous", "non_hazardous"}:
                valid_rows.append(row)
                valid_labels.append(label)

        if len(valid_rows) < 2:
            raise ValueError(
                "Hazard-classifier training requires at least two labeled examples with either 'hazardous' or 'non_hazardous' labels. "
                "The current feature dataset does not provide enough reliable labels."
            )

        classes = sorted(set(valid_labels))
        if set(classes) != {"hazardous", "non_hazardous"}:
            raise ValueError(
                "Hazard-classifier training requires both hazardous and non_hazardous examples. "
                f"Found labels: {sorted(set(valid_labels))}."
            )

        X = HazardFeatureExtractor.feature_matrix(valid_rows)
        y = np.asarray(valid_labels, dtype=object)
        pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=self.random_state)),
            ]
        )
        pipeline.fit(X, y)
        self.model = pipeline
        self.metadata["feature_names"] = list(self.feature_names)
        self.metadata["classes"] = ["hazardous", "non_hazardous"]
        return self

    def _prepare_sample(self, sample: Mapping[str, Any]) -> np.ndarray:
        if sample is None:
            raise ValueError("Hazard sample cannot be None.")
        prepared = HazardFeatureExtractor.from_mapping(sample)
        return HazardFeatureExtractor.feature_matrix([prepared])

    def predict(self, sample: Mapping[str, Any]) -> str:
        if self.model is None:
            return "unknown"
        try:
            features = self._prepare_sample(sample)
            label = self.model.predict(features)[0]
            return str(self._normalize_label(label))
        except Exception:
            return "unknown"

    def score_sample(self, sample: Mapping[str, Any]) -> float:
        if self.model is None:
            return 0.5
        try:
            features = self._prepare_sample(sample)
            probabilities = self.model.predict_proba(features)[0]
            class_names = list(self.model.named_steps["classifier"].classes_)
            if "hazardous" in class_names:
                index = class_names.index("hazardous")
                return float(probabilities[index])
            return float(np.max(probabilities))
        except Exception:
            return 0.5

    def predict_with_score(self, sample: Mapping[str, Any]) -> tuple[str, float]:
        decision = self.predict(sample)
        score = self.score_sample(sample)
        if decision == "hazardous":
            return decision, float(score)
        if decision == "non_hazardous":
            return decision, float(1.0 - score)
        return "unknown", 0.5

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": list(self.feature_names),
            "version": self.version,
            "random_state": self.random_state,
            "model": self.model,
            "metadata": self.metadata,
        }
        with output.open("wb") as handle:
            pickle.dump(payload, handle)
        return output

    @classmethod
    def load(cls, path: str | Path) -> "HazardClassifier":
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(f"Hazard classifier not found: {model_path}")
        with model_path.open("rb") as handle:
            payload = pickle.load(handle)
        classifier = cls(random_state=int(payload.get("random_state", 42)))
        classifier.model = payload.get("model")
        classifier.metadata = payload.get("metadata", classifier.metadata)
        classifier.feature_names = list(payload.get("feature_names", classifier.feature_names))
        classifier.version = str(payload.get("version", classifier.version))
        classifier.model_path = model_path
        return classifier

    @classmethod
    def from_json(cls, path: str | Path) -> "HazardClassifier":
        model_path = Path(path)
        if model_path.suffix.lower() != ".json":
            return cls.load(model_path)
        with model_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        model_path = Path(payload.get("model_path", model_path.with_suffix(".pkl")))
        return cls.load(model_path)


def apply_hazard_classifier(analysis_result: HazardAnalysisResult, classifier: HazardClassifier) -> HazardAnalysisResult:
    """Apply a learned second stage to a hazard-analysis result."""
    if classifier is None or classifier.model is None:
        analysis_result.final_decision = HazardDecision.UNKNOWN
        return analysis_result

    features = HazardFeatureExtractor.extract(analysis_result)
    decision, score = classifier.predict_with_score(features)
    if decision == "hazardous":
        analysis_result.final_decision = HazardDecision.HAZARDOUS
        analysis_result.hazard_score = float(score)
    elif decision == "non_hazardous":
        analysis_result.final_decision = HazardDecision.NON_HAZARDOUS
        analysis_result.hazard_score = float(score)
    else:
        analysis_result.final_decision = HazardDecision.UNKNOWN
        analysis_result.hazard_score = 0.5
    analysis_result.classifier_version = classifier.version
    analysis_result.decision_reason = (
        "Hazard classifier score was applied to the extracted visual features after YOLO detection."
    )
    return analysis_result
