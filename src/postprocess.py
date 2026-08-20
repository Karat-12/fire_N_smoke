from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        """Return the bounding box width."""
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        """Return the bounding box height."""
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        """Return the bounding box area."""
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        """Return the bounding box center point."""
        return self.x1 + self.width / 2.0, self.y1 + self.height / 2.0

    def normalized(self, image_width: int, image_height: int) -> Tuple[float, float, float, float]:
        """Return normalized coordinates in [0.0, 1.0] relative to image size."""
        if image_width <= 0 or image_height <= 0:
            raise ValueError("Image dimensions must be positive to normalize bounding box.")
        return (
            float(self.x1) / image_width,
            float(self.y1) / image_height,
            float(self.x2) / image_width,
            float(self.y2) / image_height,
        )


@dataclass(frozen=True)
class Detection:
    """A detection produced from a YOLO prediction result."""

    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    normalized_bbox: Tuple[float, float, float, float]
    image_size: Tuple[int, int]
    source: Optional[str] = None


@dataclass(frozen=True)
class PredictionSummary:
    """Summary statistics for a collection of detections."""

    total_detections: int
    fire_detections: int
    smoke_detections: int
    min_confidence: float
    max_confidence: float
    average_confidence: float
    class_counts: Dict[str, int]


@dataclass(frozen=True)
class FrameStatistics:
    """Frame-level detection statistics and grouped detection results."""

    frame_id: Optional[str]
    frame_size: Tuple[int, int]
    summary: PredictionSummary
    grouped_detections: Mapping[str, Tuple[Detection, ...]]


def _safe_numpy_array(value: Any, dtype: Union[type, np.dtype]) -> np.ndarray:
    """Convert a value to a NumPy array with a target dtype."""
    if isinstance(value, np.ndarray):
        return value.astype(dtype, copy=False)
    if hasattr(value, "cpu") and callable(value.cpu):
        try:
            value = value.cpu()
        except Exception:
            pass
    return np.asarray(value, dtype=dtype)


def _extract_image_size(result: Any) -> Tuple[int, int]:
    """Extract image width and height from a Ultralytics result object."""
    candidates = (
        getattr(result, "orig_shape", None),
        getattr(result, "orig_size", None),
        getattr(result, "shape", None),
        getattr(result, "imgsz", None),
        getattr(result, "size", None),
        getattr(result, "image", None),
        getattr(result, "orig_img", None),
        getattr(result, "im", None),
    )

    for candidate in candidates:
        if candidate is None:
            continue
        if isinstance(candidate, (tuple, list, np.ndarray)):
            if len(candidate) >= 2:
                height = int(candidate[0])
                width = int(candidate[1])
                return width, height
        if hasattr(candidate, "shape"):
            shape = tuple(getattr(candidate, "shape"))
            if len(shape) >= 2:
                height, width = int(shape[0]), int(shape[1])
                return width, height

    raise ValueError("Unable to extract image size from prediction result.")


def _extract_class_names(result: Any) -> Tuple[str, ...]:
    """Extract class names from a Ultralytics result object."""
    names = getattr(result, "names", None)
    if names is None:
        model = getattr(result, "model", None)
        names = getattr(model, "names", None) if model is not None else None

    if isinstance(names, Mapping):
        return tuple(str(names[key]) for key in sorted(names.keys()))
    if isinstance(names, (list, tuple)):
        return tuple(str(name) for name in names)

    return tuple()


def _extract_boxes(result: Any) -> np.ndarray:
    """Extract xyxy boxes from a Ultralytics result object."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        raise ValueError("Prediction result has no boxes attribute.")

    xyxy = getattr(boxes, "xyxy", None)
    if xyxy is not None:
        return _safe_numpy_array(xyxy, float).reshape(-1, 4)

    data = getattr(boxes, "data", None)
    if data is not None:
        return _safe_numpy_array(data[:, :4], float).reshape(-1, 4)

    if isinstance(boxes, (list, tuple)):
        extracted = []
        for box in boxes:
            xyxy_box = getattr(box, "xyxy", None)
            if xyxy_box is not None:
                extracted.append(_safe_numpy_array(xyxy_box, float).reshape(4))
        if extracted:
            return np.stack(extracted, axis=0)
    raise ValueError("Unable to extract bounding boxes from prediction result.")


def _extract_confidences(result: Any) -> np.ndarray:
    """Extract detection confidences from a Ultralytics result object."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return np.empty((0,), dtype=float)

    confidence = getattr(boxes, "conf", None)
    if confidence is not None:
        return _safe_numpy_array(confidence, float).reshape(-1)

    if isinstance(boxes, (list, tuple)):
        confidences = []
        for box in boxes:
            conf_value = getattr(box, "conf", None)
            if conf_value is not None:
                confidences.append(float(conf_value))
        if confidences:
            return np.asarray(confidences, dtype=float)
    return np.empty((0,), dtype=float)


def _extract_class_ids(result: Any) -> np.ndarray:
    """Extract predicted class ids from a Ultralytics result object."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return np.empty((0,), dtype=int)

    class_ids = getattr(boxes, "cls", None)
    if class_ids is not None:
        return _safe_numpy_array(class_ids, int).reshape(-1)

    if isinstance(boxes, (list, tuple)):
        ids = []
        for box in boxes:
            class_id = getattr(box, "cls", None)
            if class_id is not None:
                ids.append(int(class_id))
        if ids:
            return np.asarray(ids, dtype=int)
    return np.empty((0,), dtype=int)


def _normalize_box(
    box: BoundingBox, image_size: Tuple[int, int]
) -> Tuple[float, float, float, float]:
    """Return normalized bounding box coordinates for the given image size."""
    width, height = image_size
    return box.normalized(width, height)


def validate_iou_threshold(value: float) -> float:
    """Validate that IoU threshold is in the valid range [0.0, 1.0]."""
    if not isinstance(value, (int, float)):
        raise TypeError("IoU threshold must be a numeric value.")
    threshold = float(value)
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("IoU threshold must be between 0.0 and 1.0.")
    return threshold


def filter_by_confidence(
    detections: Sequence[Detection], threshold: float
) -> List[Detection]:
    """Return detections whose confidence is greater than or equal to threshold."""
    threshold = float(threshold)
    return [det for det in detections if det.confidence >= threshold]


def filter_by_class(
    detections: Sequence[Detection],
    allowed_classes: Optional[Sequence[Union[int, str]]] = None,
) -> List[Detection]:
    """Return detections whose class id or name matches allowed_classes."""
    if allowed_classes is None:
        return list(detections)

    allowed_ids = {item for item in allowed_classes if isinstance(item, int)}
    allowed_names = {
        str(item).lower()
        for item in allowed_classes
        if not isinstance(item, int)
    }

    filtered = []
    for detection in detections:
        if detection.class_id in allowed_ids:
            filtered.append(detection)
            continue
        if detection.class_name.lower() in allowed_names:
            filtered.append(detection)
    return filtered


def sort_detections(
    detections: Sequence[Detection], descending: bool = True
) -> List[Detection]:
    """Return detections sorted by confidence."""
    return sorted(
        detections,
        key=lambda detection: detection.confidence,
        reverse=descending,
    )


def group_by_class(
    detections: Sequence[Detection],
) -> Dict[str, Tuple[Detection, ...]]:
    """Group detections by class name."""
    grouped: Dict[str, List[Detection]] = defaultdict(list)
    for detection in detections:
        grouped[detection.class_name].append(detection)
    return {
        class_name: tuple(sorted(items, key=lambda det: det.confidence, reverse=True))
        for class_name, items in grouped.items()
    }


def compute_statistics(
    detections: Sequence[Detection],
) -> PredictionSummary:
    """Compute summary metrics for the provided detections."""
    total_detections = len(detections)
    confidences = [d.confidence for d in detections]
    class_counts = Counter(d.class_name for d in detections)
    fire_detections = sum(
        count
        for name, count in class_counts.items()
        if "fire" in name.lower()
    )
    smoke_detections = sum(
        count
        for name, count in class_counts.items()
        if "smoke" in name.lower()
    )

    if confidences:
        min_confidence = float(min(confidences))
        max_confidence = float(max(confidences))
        average_confidence = float(sum(confidences) / len(confidences))
    else:
        min_confidence = 0.0
        max_confidence = 0.0
        average_confidence = 0.0

    return PredictionSummary(
        total_detections=total_detections,
        fire_detections=fire_detections,
        smoke_detections=smoke_detections,
        min_confidence=min_confidence,
        max_confidence=max_confidence,
        average_confidence=average_confidence,
        class_counts=dict(class_counts),
    )


def build_frame_statistics(
    detections: Sequence[Detection],
    frame_size: Tuple[int, int],
    frame_id: Optional[str] = None,
) -> FrameStatistics:
    """Build frame-level statistics for a list of detections."""
    summary = compute_statistics(detections)
    grouped = group_by_class(detections)
    return FrameStatistics(
        frame_id=frame_id,
        frame_size=frame_size,
        summary=summary,
        grouped_detections=grouped,
    )


def _build_detection(
    class_id: int,
    class_name: str,
    confidence: float,
    box: np.ndarray,
    image_size: Tuple[int, int],
    source: Optional[str] = None,
) -> Detection:
    """Create a Detection object from raw values."""
    if box.shape != (4,):
        raise ValueError("Bounding box must contain four values.")
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
    normalized_bbox = _normalize_box(bbox, image_size)
    return Detection(
        class_id=int(class_id),
        class_name=str(class_name),
        confidence=float(confidence),
        bbox=bbox,
        normalized_bbox=normalized_bbox,
        image_size=image_size,
        source=source,
    )


def _build_allowed_class_ids(
    allowed_classes: Optional[Sequence[Union[int, str]]],
    class_names: Tuple[str, ...],
) -> Optional[set]:
    """Resolve allowed class identifiers to a set of integers."""
    if allowed_classes is None:
        return None

    allowed_ids = set()
    lower_names = {name.lower(): index for index, name in enumerate(class_names)}
    for item in allowed_classes:
        if isinstance(item, int):
            allowed_ids.add(item)
        else:
            normalized = str(item).lower()
            if normalized in lower_names:
                allowed_ids.add(lower_names[normalized])
    return allowed_ids


def extract_detections_from_result(
    result: Any,
    confidence_threshold: float = 0.0,
    allowed_classes: Optional[Sequence[Union[int, str]]] = None,
    iou_threshold: Optional[float] = None,
    logger: Optional[logging.Logger] = None,
    source: Optional[str] = None,
) -> List[Detection]:
    """Convert a single Ultralytics result into Detection objects."""
    logger = logger or logging.getLogger(__name__)
    confidence_threshold = float(confidence_threshold)
    if iou_threshold is not None:
        validate_iou_threshold(iou_threshold)

    class_names = _extract_class_names(result)
    use_class_names = class_names if class_names else tuple()
    allowed_ids = _build_allowed_class_ids(allowed_classes, use_class_names)
    image_size = _extract_image_size(result)

    try:
        boxes = _extract_boxes(result)
        confidences = _extract_confidences(result)
        class_ids = _extract_class_ids(result)
    except Exception as exc:
        logger.warning("Malformed prediction result ignored: %s", exc)
        return []

    num_detections = min(len(boxes), len(confidences), len(class_ids))
    if num_detections == 0:
        return []

    if len(boxes) != num_detections or len(confidences) != num_detections or len(class_ids) != num_detections:
        logger.debug(
            "Mismatched prediction lengths: boxes=%s conf=%s classes=%s",
            len(boxes),
            len(confidences),
            len(class_ids),
        )

    detections: List[Detection] = []
    for index in range(num_detections):
        confidence = float(confidences[index])
        if confidence < confidence_threshold:
            continue

        class_id = int(class_ids[index])
        class_name = (
            use_class_names[class_id]
            if 0 <= class_id < len(use_class_names)
            else str(class_id)
        )

        if allowed_ids is not None and class_id not in allowed_ids:
            continue

        try:
            detection = _build_detection(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                box=boxes[index],
                image_size=image_size,
                source=source,
            )
            detections.append(detection)
        except Exception as exc:
            logger.warning("Skipping invalid detection at index %s: %s", index, exc)

    return sort_detections(detections)


def extract_detections_from_results(
    results: Iterable[Any],
    confidence_threshold: float = 0.0,
    allowed_classes: Optional[Sequence[Union[int, str]]] = None,
    iou_threshold: Optional[float] = None,
    logger: Optional[logging.Logger] = None,
    source_prefix: Optional[str] = None,
) -> List[Detection]:
    """Convert an iterable of Ultralytics result objects into Detection objects."""
    detections: List[Detection] = []
    for frame_index, result in enumerate(results):
        source = (
            f"{source_prefix}:{frame_index}"
            if source_prefix is not None
            else None
        )
        frame_detections = extract_detections_from_result(
            result=result,
            confidence_threshold=confidence_threshold,
            allowed_classes=allowed_classes,
            iou_threshold=iou_threshold,
            logger=logger,
            source=source,
        )
        detections.extend(frame_detections)
    return sort_detections(detections)
