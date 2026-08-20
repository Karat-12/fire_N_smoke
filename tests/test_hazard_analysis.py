from __future__ import annotations

import numpy as np

from hazard_analysis import HazardAnalyzer, HazardDecision
from postprocess import BoundingBox, Detection


def _make_detection(class_name: str = "fire", confidence: float = 0.9, bbox: BoundingBox | None = None) -> Detection:
    if bbox is None:
        bbox = BoundingBox(x1=10.0, y1=12.0, x2=40.0, y2=44.0)
    return Detection(
        class_id=0,
        class_name=class_name,
        confidence=confidence,
        bbox=bbox,
        normalized_bbox=(0.2, 0.2, 0.6, 0.6),
        image_size=(64, 64),
        source="synthetic",
    )


def test_region_features_are_calculated() -> None:
    bbox = BoundingBox(x1=8.0, y1=6.0, x2=24.0, y2=30.0)
    detection = _make_detection(bbox=bbox)

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    analysis = HazardAnalyzer().analyze_detection(detection, image)

    assert analysis.region.width == 16.0
    assert analysis.region.height == 24.0
    assert analysis.region.area == 384.0
    assert analysis.region.normalized_area == 384.0 / (64 * 64)
    assert analysis.region.aspect_ratio == 16.0 / 24.0


def test_hsv_features_capture_color_statistics_without_declaring_hazard() -> None:
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[..., 0] = 0
    image[..., 1] = 255
    image[..., 2] = 255

    detection = _make_detection(class_name="fire", bbox=BoundingBox(x1=0.0, y1=0.0, x2=20.0, y2=20.0))
    analysis = HazardAnalyzer().analyze_detection(detection, image)

    assert analysis.hsv.mean_hue >= 0.0
    assert analysis.hsv.mean_hue <= 180.0
    assert analysis.hsv.mean_saturation > 0.9
    assert analysis.hsv.high_saturation_ratio > 0.9
    assert analysis.final_decision == HazardDecision.UNKNOWN


def test_intensity_features_are_normalized_and_configurable() -> None:
    image = np.ones((20, 20, 3), dtype=np.uint8) * 200
    detection = _make_detection(class_name="smoke", bbox=BoundingBox(x1=0.0, y1=0.0, x2=20.0, y2=20.0))

    analysis = HazardAnalyzer().analyze_detection(detection, image)

    assert analysis.intensity.mean_brightness > 0.75
    assert analysis.intensity.max_brightness == 1.0
    assert analysis.intensity.bright_pixel_ratio > 0.95
    assert analysis.intensity.normalized_mean_brightness == analysis.intensity.mean_brightness
    assert analysis.final_decision == HazardDecision.UNKNOWN


def test_detection_information_is_preserved() -> None:
    detection = _make_detection(class_name="smoke", confidence=0.78)
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    analysis = HazardAnalyzer().analyze_detection(detection, image)

    assert analysis.detection.class_name == "smoke"
    assert analysis.detection.confidence == 0.78
    assert analysis.detection.image_width == 64
    assert analysis.detection.image_height == 64
    assert analysis.detection.bbox == detection.bbox
