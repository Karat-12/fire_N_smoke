from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from postprocess import Detection, PredictionSummary

if TYPE_CHECKING:
    from hazard_analysis import HazardAnalysisResult


JSONType = Dict[str, Any]


@dataclass(frozen=True)
class DetectionJSON:
    """Serialized detection entry for JSON output."""

    class_id: int
    class_name: str
    confidence: float
    bounding_box: Dict[str, float]
    normalized_bounding_box: Dict[str, float]
    source: Optional[str] = None
    hazard_analysis: Optional[Dict[str, Any]] = None

    def to_dict(self) -> JSONType:
        """Convert the detection JSON object to a dictionary."""
        data: JSONType = {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": float(self.confidence),
            "bounding_box": self.bounding_box,
            "normalized_bounding_box": self.normalized_bounding_box,
        }
        if self.source is not None:
            data["source"] = self.source
        if self.hazard_analysis is not None:
            data["hazard_analysis"] = self.hazard_analysis
        return data

    def to_json(self, pretty: bool = True) -> str:
        """Serialize the detection JSON object as a JSON string."""
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=2 if pretty else None,
            separators=(", ", ": ") if pretty else (",", ":"),
        )


def _hazard_analysis_result_to_dict(result: HazardAnalysisResult) -> JSONType:
    """Convert a HazardAnalysisResult to a JSON-compatible dictionary."""
    payload: JSONType = {
        "hsv": {
            "mean_hue": float(result.hsv.mean_hue),
            "mean_saturation": float(result.hsv.mean_saturation),
            "mean_value": float(result.hsv.mean_value),
            "hue_p05": float(result.hsv.hue_p05),
            "hue_p95": float(result.hsv.hue_p95),
            "saturation_p05": float(result.hsv.saturation_p05),
            "saturation_p95": float(result.hsv.saturation_p95),
            "value_p05": float(result.hsv.value_p05),
            "value_p95": float(result.hsv.value_p95),
            "high_saturation_ratio": float(result.hsv.high_saturation_ratio),
            "high_value_ratio": float(result.hsv.high_value_ratio),
        },
        "intensity": {
            "mean_brightness": float(result.intensity.mean_brightness),
            "max_brightness": float(result.intensity.max_brightness),
            "p95_brightness": float(result.intensity.p95_brightness),
            "bright_pixel_ratio": float(result.intensity.bright_pixel_ratio),
            "normalized_mean_brightness": float(result.intensity.normalized_mean_brightness),
            "normalized_max_brightness": float(result.intensity.normalized_max_brightness),
            "normalized_p95_brightness": float(result.intensity.normalized_p95_brightness),
        },
        "region": {
            "width": float(result.region.width),
            "height": float(result.region.height),
            "area": float(result.region.area),
            "normalized_area": float(result.region.normalized_area),
            "aspect_ratio": float(result.region.aspect_ratio),
        },
        "final_decision": result.final_decision.value,
        "decision_reason": result.decision_reason,
        "analysis_version": result.analysis_version,
        "notes": list(result.notes),
    }
    if result.hazard_score is not None:
        payload["hazard_score"] = float(result.hazard_score)
    if result.classifier_version is not None:
        payload["classifier_version"] = str(result.classifier_version)
    return payload



@dataclass(frozen=True)
class PredictionMetadata:
    """Metadata describing the inference environment."""

    model_name: str
    model_version: Optional[str] = None
    inference_time_ms: Optional[float] = None
    device: Optional[str] = None
    image_size: Optional[Dict[str, int]] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> JSONType:
        """Convert metadata to a JSON-compatible dictionary."""
        data: JSONType = {
            "model_name": self.model_name,
        }
        if self.model_version is not None:
            data["model_version"] = self.model_version
        if self.inference_time_ms is not None:
            data["inference_time_ms"] = float(self.inference_time_ms)
        if self.device is not None:
            data["device"] = self.device
        if self.image_size is not None:
            data["image_size"] = self.image_size
        if self.extra:
            data["extra"] = self.extra
        return data

    def to_json(self, pretty: bool = True) -> str:
        """Serialize metadata as a JSON string."""
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=2 if pretty else None,
            separators=(", ", ": ") if pretty else (",", ":"),
        )


@dataclass(frozen=True)
class InferenceSummary:
    """Aggregate summary statistics across one or more frames."""

    total_frames: int
    total_detections: int
    total_fire: int
    total_smoke: int
    average_confidence: float
    maximum_confidence: float
    minimum_confidence: float

    def to_dict(self) -> JSONType:
        """Convert the inference summary to a dictionary."""
        return {
            "total_frames": self.total_frames,
            "total_detections": self.total_detections,
            "total_fire": self.total_fire,
            "total_smoke": self.total_smoke,
            "average_confidence": float(self.average_confidence),
            "maximum_confidence": float(self.maximum_confidence),
            "minimum_confidence": float(self.minimum_confidence),
        }

    def to_json(self, pretty: bool = True) -> str:
        """Serialize the summary to a JSON string."""
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=2 if pretty else None,
            separators=(", ", ": ") if pretty else (",", ":"),
        )


@dataclass(frozen=True)
class FrameJSON:
    """Serialized frame output for JSON response."""

    frame_id: str
    timestamp: str
    source: Optional[str]
    width: int
    height: int
    detections: Tuple[DetectionJSON, ...]
    total_detections: int
    fire_count: int
    smoke_count: int
    metadata: PredictionMetadata

    def to_dict(self) -> JSONType:
        """Convert the frame JSON object to a dictionary."""
        return {
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "source": self.source,
            "image_size": {
                "width": self.width,
                "height": self.height,
            },
            "detections": [d.to_dict() for d in self.detections],
            "summary": {
                "total_detections": self.total_detections,
                "fire_count": self.fire_count,
                "smoke_count": self.smoke_count,
            },
            "metadata": self.metadata.to_dict(),
        }

    def to_json(self, pretty: bool = True) -> str:
        """Serialize the frame JSON object as a JSON string."""
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=2 if pretty else None,
            separators=(", ", ": ") if pretty else (",", ":"),
        )


def _ensure_timestamp(timestamp: Optional[Union[str, datetime]]) -> str:
    """Return an ISO 8601 UTC timestamp string."""
    if timestamp is None:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(timestamp, str):
        return timestamp
    return timestamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def build_detection_json(
    detection: Detection,
    include_source: bool = True,
    hazard_analysis_result: Optional[HazardAnalysisResult] = None,
) -> DetectionJSON:
    """Convert a Detection object into a serializable DetectionJSON."""
    hazard_data = None
    if hazard_analysis_result is not None:
        hazard_data = _hazard_analysis_result_to_dict(hazard_analysis_result)
    
    return DetectionJSON(
        class_id=detection.class_id,
        class_name=detection.class_name,
        confidence=float(detection.confidence),
        bounding_box={
            "x1": float(detection.bbox.x1),
            "y1": float(detection.bbox.y1),
            "x2": float(detection.bbox.x2),
            "y2": float(detection.bbox.y2),
        },
        normalized_bounding_box={
            "x1": float(detection.normalized_bbox[0]),
            "y1": float(detection.normalized_bbox[1]),
            "x2": float(detection.normalized_bbox[2]),
            "y2": float(detection.normalized_bbox[3]),
        },
        source=detection.source if include_source else None,
        hazard_analysis=hazard_data,
    )


def _build_summary_from_detections(
    detections: Sequence[Detection],
) -> Tuple[int, int, int, float, float, float]:
    """Compute counts and confidence statistics from a list of detections."""
    total_detections = len(detections)
    fire_count = sum(1 for detection in detections if "fire" in detection.class_name.lower())
    smoke_count = sum(1 for detection in detections if "smoke" in detection.class_name.lower())
    confidences = [float(d.confidence) for d in detections]
    if confidences:
        return (
            total_detections,
            fire_count,
            smoke_count,
            float(max(confidences)),
            float(min(confidences)),
            float(mean(confidences)),
        )
    return total_detections, fire_count, smoke_count, 0.0, 0.0, 0.0


def build_frame_json(
    frame_id: str,
    detections: Sequence[Detection],
    source: Optional[str],
    width: int,
    height: int,
    metadata: PredictionMetadata,
    timestamp: Optional[Union[str, datetime]] = None,
    hazard_analysis_results: Optional[Sequence[HazardAnalysisResult]] = None,
) -> FrameJSON:
    """Build a FrameJSON object from detections and metadata."""
    frame_timestamp = _ensure_timestamp(timestamp)
    detection_jsons = []
    for index, detection in enumerate(detections):
        hazard_result = None
        if hazard_analysis_results is not None and index < len(hazard_analysis_results):
            hazard_result = hazard_analysis_results[index]
        detection_jsons.append(build_detection_json(detection, hazard_analysis_result=hazard_result))
    detection_jsons = tuple(detection_jsons)
    total_detections, fire_count, smoke_count, _, _, _ = _build_summary_from_detections(detections)
    return FrameJSON(
        frame_id=frame_id,
        timestamp=frame_timestamp,
        source=source,
        width=width,
        height=height,
        detections=detection_jsons,
        total_detections=total_detections,
        fire_count=fire_count,
        smoke_count=smoke_count,
        metadata=metadata,
    )


def save_json_output(
    data: Any,
    path_value: Union[str, Path],
    pretty: bool = True,
) -> Path:
    """Save serialized JSON output to disk using UTF-8 encoding."""
    path = Path(path_value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(
            data,
            output_file,
            ensure_ascii=False,
            indent=2 if pretty else None,
            separators=(", ", ": ") if pretty else (",", ":"),
        )
    return path


def load_json_output(path_value: Union[str, Path]) -> Any:
    """Load JSON output from disk using UTF-8 encoding."""
    path = Path(path_value)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as input_file:
        return json.load(input_file)


def serialize_prediction(
    detections: Sequence[Detection],
    frame_id: str,
    source: Optional[str],
    image_size: Tuple[int, int],
    metadata: PredictionMetadata,
    timestamp: Optional[Union[str, datetime]] = None,
    hazard_analysis_results: Optional[Sequence[HazardAnalysisResult]] = None,
) -> FrameJSON:
    """Serialize a single prediction into a FrameJSON payload."""
    width, height = image_size
    return build_frame_json(
        frame_id=frame_id,
        detections=detections,
        source=source,
        width=width,
        height=height,
        metadata=metadata,
        timestamp=timestamp,
        hazard_analysis_results=hazard_analysis_results,
    )


def serialize_predictions(
    predictions: Iterable[Tuple[str, Sequence[Detection], Optional[str], Tuple[int, int], PredictionMetadata, Optional[Union[str, datetime]]]],
) -> List[FrameJSON]:
    """Serialize multiple predictions into a list of FrameJSON payloads."""
    frames: List[FrameJSON] = []
    for frame_id, detections, source, image_size, metadata, timestamp in predictions:
        frames.append(
            serialize_prediction(
                detections=detections,
                frame_id=frame_id,
                source=source,
                image_size=image_size,
                metadata=metadata,
                timestamp=timestamp,
            )
        )
    return frames


def merge_frame_results(
    frames: Sequence[Union[FrameJSON, JSONType]],
    pretty: bool = True,
) -> JSONType:
    """Merge multiple frame results into a single JSON-ready structure."""
    frame_dicts: List[JSONType] = []
    detections_confidences: List[float] = []
    total_fire = 0
    total_smoke = 0
    for frame in frames:
        frame_data = frame.to_dict() if hasattr(frame, "to_dict") else dict(frame)
        frame_dicts.append(frame_data)
        summary = frame_data.get("summary", {})
        total_fire += int(summary.get("fire_count", 0))
        total_smoke += int(summary.get("smoke_count", 0))
        for detection in frame_data.get("detections", []):
            if isinstance(detection, dict) and "confidence" in detection:
                try:
                    detections_confidences.append(float(detection["confidence"]))
                except (TypeError, ValueError):
                    continue

    total_frames = len(frame_dicts)
    total_detections = sum(frame.get("summary", {}).get("total_detections", 0) for frame in frame_dicts)
    average_confidence = float(mean(detections_confidences)) if detections_confidences else 0.0
    maximum_confidence = float(max(detections_confidences)) if detections_confidences else 0.0
    minimum_confidence = float(min(detections_confidences)) if detections_confidences else 0.0

    return {
        "frames": frame_dicts,
        "summary": InferenceSummary(
            total_frames=total_frames,
            total_detections=total_detections,
            total_fire=total_fire,
            total_smoke=total_smoke,
            average_confidence=average_confidence,
            maximum_confidence=maximum_confidence,
            minimum_confidence=minimum_confidence,
        ).to_dict(),
    }
