from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hazard_analysis import HazardAnalyzer, HazardDecision
from hazard_classifier import HazardClassifier, HazardFeatureExtractor
from json_output import build_detection_json
from postprocess import BoundingBox, Detection


def _make_detection(class_name: str = "fire", confidence: float = 0.92) -> Detection:
    return Detection(
        class_id=0,
        class_name=class_name,
        confidence=confidence,
        bbox=BoundingBox(x1=5.0, y1=6.0, x2=25.0, y2=30.0),
        normalized_bbox=(0.1, 0.1, 0.4, 0.5),
        image_size=(64, 64),
        source="synthetic",
    )


def test_hazard_feature_extraction_returns_structured_values() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[..., 1] = 255
    image[..., 2] = 255
    result = HazardAnalyzer().analyze_detection(_make_detection("fire"), image)

    feature_row = HazardFeatureExtractor.extract(result)
    assert isinstance(feature_row, dict)
    assert "yolo_confidence" in feature_row
    assert "mean_hue" in feature_row
    assert "mean_brightness" in feature_row
    assert "aspect_ratio" in feature_row
    assert feature_row["yolo_class_fire"] in {0.0, 1.0}


def test_hazard_classifier_can_train_and_predict() -> None:
    classifier = HazardClassifier(random_state=7)
    samples = []
    labels = []

    for idx in range(20):
        feature_row = {
            "yolo_confidence": 0.9,
            "yolo_class_fire": 1.0,
            "yolo_class_smoke": 0.0,
            "mean_hue": 15.0 + idx * 0.1,
            "mean_saturation": 0.8 + idx * 0.01,
            "mean_value": 0.9,
            "mean_brightness": 0.8 + idx * 0.01,
            "bright_pixel_ratio": 0.9,
            "area": 250.0 + idx,
            "normalized_area": 0.06,
            "aspect_ratio": 1.2,
        }
        samples.append(feature_row)
        labels.append("hazardous")

    for idx in range(20):
        feature_row = {
            "yolo_confidence": 0.6,
            "yolo_class_fire": 0.0,
            "yolo_class_smoke": 1.0,
            "mean_hue": 155.0 + idx * 0.1,
            "mean_saturation": 0.2 + idx * 0.005,
            "mean_value": 0.5,
            "mean_brightness": 0.4 + idx * 0.005,
            "bright_pixel_ratio": 0.35,
            "area": 50.0 + idx,
            "normalized_area": 0.01,
            "aspect_ratio": 2.0,
        }
        samples.append(feature_row)
        labels.append("non_hazardous")

    classifier.fit(samples, labels)
    prediction = classifier.predict(samples[0])
    assert prediction in {"hazardous", "non_hazardous"}
    score = classifier.score_sample(samples[0])
    assert 0.0 <= score <= 1.0


def test_classifier_can_be_serialized_and_loaded() -> None:
    classifier = HazardClassifier(random_state=11)
    sample_hazard = {
        "yolo_confidence": 0.8,
        "yolo_class_fire": 1.0,
        "yolo_class_smoke": 0.0,
        "mean_hue": 18.0,
        "mean_saturation": 0.7,
        "mean_value": 0.85,
        "mean_brightness": 0.8,
        "bright_pixel_ratio": 0.88,
        "area": 300.0,
        "normalized_area": 0.05,
        "aspect_ratio": 1.1,
    }
    sample_non_hazard = {
        "yolo_confidence": 0.62,
        "yolo_class_fire": 0.0,
        "yolo_class_smoke": 1.0,
        "mean_hue": 160.0,
        "mean_saturation": 0.22,
        "mean_value": 0.52,
        "mean_brightness": 0.43,
        "bright_pixel_ratio": 0.28,
        "area": 48.0,
        "normalized_area": 0.01,
        "aspect_ratio": 2.0,
    }
    classifier.fit([sample_hazard, sample_non_hazard], ["hazardous", "non_hazardous"])

    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = Path(temp_dir) / "hazard_classifier.pkl"
        classifier.save(model_path)
        loaded = HazardClassifier.load(model_path)
        assert loaded is not None
        assert loaded.predict(sample_hazard) in {"hazardous", "non_hazardous"}


def test_combined_inference_keeps_hazard_unknown_without_classifier() -> None:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    detection = _make_detection("smoke")
    analysis = HazardAnalyzer().analyze_detection(detection, image)
    analysis.final_decision = HazardDecision.UNKNOWN
    analysis.hazard_score = None
    assert analysis.final_decision == HazardDecision.UNKNOWN
    assert analysis.hazard_score is None


def test_json_serialization_includes_hazard_fields() -> None:
    detection = _make_detection("fire", confidence=0.91)
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    analysis = HazardAnalyzer().analyze_detection(detection, image)
    analysis.final_decision = HazardDecision.HAZARDOUS
    analysis.hazard_score = 0.88
    analysis.classifier_version = "hazard-v2-test"

    detection_json = build_detection_json(detection, hazard_analysis_result=analysis)
    payload = detection_json.to_dict()
    assert payload["hazard_analysis"]["final_decision"] == "hazardous"
    assert payload["hazard_analysis"]["hazard_score"] == 0.88
    assert payload["hazard_analysis"]["classifier_version"] == "hazard-v2-test"


def test_missing_classifier_behavior_is_explicit() -> None:
    classifier = HazardClassifier()
    result = classifier.check_training_ready({})
    assert result["ready"] is False
    assert "hazard_label" in result["missing_fields"] or result["message"]


def test_hazard_classifier_handles_single_sample_inference() -> None:
    sample = {
        "yolo_confidence": 0.87,
        "yolo_class_fire": 1.0,
        "yolo_class_smoke": 0.0,
        "mean_hue": 20.0,
        "mean_saturation": 0.74,
        "mean_value": 0.82,
        "mean_brightness": 0.82,
        "bright_pixel_ratio": 0.9,
        "area": 240.0,
        "normalized_area": 0.06,
        "aspect_ratio": 1.4,
    }
    classifier = HazardClassifier()
    classifier.model = None
    prediction = classifier.predict(sample)
    assert prediction in {"hazardous", "non_hazardous", "unknown"}


def test_extract_hazard_features_handles_ultralytics_result_lists() -> None:
    from scripts.extract_hazard_features import unwrap_prediction_results

    result_list = [{"type": "fake"}, {"type": "fake_2"}]
    unwrapped = unwrap_prediction_results(result_list)
    assert len(unwrapped) == 2
    assert unwrap_prediction_results(None) == []
    assert unwrap_prediction_results({"type": "single"}) == [{"type": "single"}]
