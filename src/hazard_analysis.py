from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import cv2
import numpy as np

from postprocess import BoundingBox, Detection
from hazard_config import DEFAULT_HAZARD_ANALYSIS_CONFIG, HazardAnalysisConfig


class HazardDecision(str, Enum):
    """Potential hazard labels for future risk classification."""

    FIRE = "fire"
    SMOKE = "smoke"
    HAZARDOUS = "hazardous"
    NON_HAZARDOUS = "non_hazardous"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class HSVRegionFeatures:
    """Color and HSV statistics measured inside the detection region."""

    mean_hue: float
    mean_saturation: float
    mean_value: float
    hue_p05: float
    hue_p95: float
    saturation_p05: float
    saturation_p95: float
    value_p05: float
    value_p95: float
    high_saturation_ratio: float
    high_value_ratio: float


@dataclass(frozen=True)
class IntensityFeatures:
    """Brightness and intensity statistics for the detection region."""

    mean_brightness: float
    max_brightness: float
    p95_brightness: float
    bright_pixel_ratio: float
    normalized_mean_brightness: float
    normalized_max_brightness: float
    normalized_p95_brightness: float


@dataclass(frozen=True)
class RegionFeatures:
    """Geometry features for the detection box and its size relative to the image."""

    width: float
    height: float
    area: float
    normalized_area: float
    aspect_ratio: float


@dataclass(frozen=True)
class DetectionInformation:
    """Core detection metadata preserved from the YOLO result."""

    class_name: str
    confidence: float
    bbox: BoundingBox
    image_width: int
    image_height: int
    source: Optional[str] = None


@dataclass
class HazardAnalysisResult:
    """Structured output from visual feature extraction.

    The analyzer records visual features and can be upgraded by a second-stage
    classifier. Until the classifier is trained, the final decision remains
    UNKNOWN and the score is left unset.
    """

    detection: DetectionInformation
    hsv: HSVRegionFeatures
    intensity: IntensityFeatures
    region: RegionFeatures
    final_decision: HazardDecision = HazardDecision.UNKNOWN
    hazard_score: Optional[float] = None
    classifier_version: Optional[str] = None
    decision_reason: str = "Feature-based hazard classification is not implemented or calibrated yet; the final decision remains unknown until multi-signal scoring is added."
    analysis_version: str = "hazard-v1"
    notes: tuple[str, ...] = field(default_factory=tuple)


class HazardAnalyzer:
    """Extract visual features from a YOLO detection region.

    This layer does not decide whether a region is dangerous. It measures the
    region and exposes configurable statistics for future hazard modeling.
    """

    def __init__(self, config: Optional[HazardAnalysisConfig] = None) -> None:
        self.config = config or DEFAULT_HAZARD_ANALYSIS_CONFIG

    def analyze_detection(self, detection: Detection, image: np.ndarray) -> HazardAnalysisResult:
        """Measure visual features for one detection and return a structured result."""
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array.")
        if image.ndim != 3 or image.shape[2] not in {3, 4}:
            raise ValueError("Image must be an HxWxC array with 3 or 4 channels.")

        bbox = detection.bbox
        x1, y1, x2, y2 = self._clamp_box(bbox, image.shape[1], image.shape[0])
        crop = image[int(y1) : int(y2), int(x1) : int(x2)]
        if crop.size == 0:
            raise ValueError("Detection bounding box is empty after clipping to image bounds.")

        rgb_crop = crop[..., :3]
        hsv_crop = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2HSV)
        hue_channel = hsv_crop[..., 0].astype(np.float32)
        saturation_channel = hsv_crop[..., 1].astype(np.float32) / 255.0
        value_channel = hsv_crop[..., 2].astype(np.float32) / 255.0

        hsv_features = HSVRegionFeatures(
            mean_hue=float(np.mean(hue_channel)),
            mean_saturation=float(np.mean(saturation_channel)),
            mean_value=float(np.mean(value_channel)),
            hue_p05=float(np.percentile(hue_channel, 5)),
            hue_p95=float(np.percentile(hue_channel, 95)),
            saturation_p05=float(np.percentile(saturation_channel, 5)),
            saturation_p95=float(np.percentile(saturation_channel, 95)),
            value_p05=float(np.percentile(value_channel, 5)),
            value_p95=float(np.percentile(value_channel, 95)),
            high_saturation_ratio=float(np.mean(saturation_channel >= self.config.hsv_high_saturation)),
            high_value_ratio=float(np.mean(value_channel >= self.config.hsv_high_value)),
        )

        brightness_channel = rgb_crop.mean(axis=2).astype(np.float32)
        brightness_values = brightness_channel / 255.0
        intensity_features = IntensityFeatures(
            mean_brightness=float(np.mean(brightness_values)),
            max_brightness=float(np.max(brightness_values)),
            p95_brightness=float(np.percentile(brightness_values, 95)),
            bright_pixel_ratio=float(np.mean(brightness_values >= self.config.hsv_high_value)),
            normalized_mean_brightness=float(np.mean(brightness_values)),
            normalized_max_brightness=float(np.max(brightness_values)),
            normalized_p95_brightness=float(np.percentile(brightness_values, 95)),
        )

        width = float(bbox.width)
        height = float(bbox.height)
        image_width, image_height = detection.image_size
        total_image_area = max(1.0, float(image_width * image_height))
        region_features = RegionFeatures(
            width=width,
            height=height,
            area=float(width * height),
            normalized_area=float((width * height) / total_image_area),
            aspect_ratio=float(width / height) if height > 0 else 0.0,
        )

        detection_info = DetectionInformation(
            class_name=detection.class_name,
            confidence=float(detection.confidence),
            bbox=detection.bbox,
            image_width=image_width,
            image_height=image_height,
            source=detection.source,
        )

        return HazardAnalysisResult(
            detection=detection_info,
            hsv=hsv_features,
            intensity=intensity_features,
            region=region_features,
            final_decision=HazardDecision.UNKNOWN,
            decision_reason=self.config.decision_unimplemented_reason,
            analysis_version="hazard-v1",
            notes=(
                "HSV and brightness values are measured as features only; they are not interpreted as direct hazard rules.",
                "Final hazardous/non-hazardous classification remains for future calibration.",
            ),
        )

    def analyze_full_image(self, image: np.ndarray, image_size: tuple[int, int], source: Optional[str] = None) -> HazardAnalysisResult:
        """Measure visual features for the whole image (image-level analysis, not detection-based).
        
        This is used for negative samples with zero YOLO detections to ensure all samples
        contribute to training, even when no fire/smoke is detected.
        """
        if not isinstance(image, np.ndarray):
            raise TypeError("Image must be a NumPy array.")
        if image.ndim != 3 or image.shape[2] not in {3, 4}:
            raise ValueError("Image must be an HxWxC array with 3 or 4 channels.")

        # Use full image as the region
        rgb_image = image[..., :3]
        hsv_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
        hue_channel = hsv_image[..., 0].astype(np.float32)
        saturation_channel = hsv_image[..., 1].astype(np.float32) / 255.0
        value_channel = hsv_image[..., 2].astype(np.float32) / 255.0

        hsv_features = HSVRegionFeatures(
            mean_hue=float(np.mean(hue_channel)),
            mean_saturation=float(np.mean(saturation_channel)),
            mean_value=float(np.mean(value_channel)),
            hue_p05=float(np.percentile(hue_channel, 5)),
            hue_p95=float(np.percentile(hue_channel, 95)),
            saturation_p05=float(np.percentile(saturation_channel, 5)),
            saturation_p95=float(np.percentile(saturation_channel, 95)),
            value_p05=float(np.percentile(value_channel, 5)),
            value_p95=float(np.percentile(value_channel, 95)),
            high_saturation_ratio=float(np.mean(saturation_channel >= self.config.hsv_high_saturation)),
            high_value_ratio=float(np.mean(value_channel >= self.config.hsv_high_value)),
        )

        brightness_channel = rgb_image.mean(axis=2).astype(np.float32)
        brightness_values = brightness_channel / 255.0
        intensity_features = IntensityFeatures(
            mean_brightness=float(np.mean(brightness_values)),
            max_brightness=float(np.max(brightness_values)),
            p95_brightness=float(np.percentile(brightness_values, 95)),
            bright_pixel_ratio=float(np.mean(brightness_values >= self.config.hsv_high_value)),
            normalized_mean_brightness=float(np.mean(brightness_values)),
            normalized_max_brightness=float(np.max(brightness_values)),
            normalized_p95_brightness=float(np.percentile(brightness_values, 95)),
        )

        image_width, image_height = image_size
        region_features = RegionFeatures(
            width=float(image_width),
            height=float(image_height),
            area=float(image_width * image_height),
            normalized_area=1.0,  # Full image = 100% of image
            aspect_ratio=float(image_width / image_height) if image_height > 0 else 0.0,
        )

        detection_info = DetectionInformation(
            class_name="image",  # Marker: this is image-level, not a detection
            confidence=1.0,  # No YOLO confidence for image-level
            bbox=BoundingBox(0.0, 0.0, float(image_width), float(image_height)),
            image_width=image_width,
            image_height=image_height,
            source=source,
        )

        return HazardAnalysisResult(
            detection=detection_info,
            hsv=hsv_features,
            intensity=intensity_features,
            region=region_features,
            final_decision=HazardDecision.UNKNOWN,
            decision_reason=self.config.decision_unimplemented_reason,
            analysis_version="hazard-v1-image-level",
            notes=(
                "Image-level analysis: features extracted from whole image.",
                "Used for negative samples with zero YOLO detections.",
            ),
        )

    @staticmethod
    def _clamp_box(bbox: BoundingBox, image_width: int, image_height: int) -> tuple[float, float, float, float]:
        """Clamp box coordinates to image boundaries without altering detection geometry."""
        x1 = max(0.0, min(float(bbox.x1), float(image_width)))
        y1 = max(0.0, min(float(bbox.y1), float(image_height)))
        x2 = max(0.0, min(float(bbox.x2), float(image_width)))
        y2 = max(0.0, min(float(bbox.y2), float(image_height)))
        return x1, y1, x2, y2


def analyze_detection(detection: Detection, image: np.ndarray, config: Optional[HazardAnalysisConfig] = None) -> HazardAnalysisResult:
    """Convenience function for extracting visual features from a single detection."""
    return HazardAnalyzer(config=config).analyze_detection(detection, image)
