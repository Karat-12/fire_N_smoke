from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from hazard_analysis import HazardAnalyzer, HazardAnalysisResult
from hazard_classifier import HazardClassifier, apply_hazard_classifier
from json_output import PredictionMetadata, serialize_prediction
from postprocess import Detection, extract_detections_from_result, _extract_image_size
from utils import (
    create_logger,
    get_device,
    is_supported_image_file,
    is_supported_video_file,
    load_image,
    resolve_path,
    validate_image_size,
    validate_model_path,
)


@dataclass
class PredictorConfig:
    """Configuration for the YOLO predictor."""

    model_path: Path
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    device: torch.device = field(default_factory=get_device)
    image_size: Tuple[int, int] = (640, 640)
    verbose: bool = False
    max_det: int = 1000
    agnostic_nms: bool = False
    stream: bool = False
    half_precision: bool = True


def _normalize_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    """Resolve user-provided device hint to a torch device."""
    if device is None or str(device).lower() in {"auto", "cuda", "gpu"}:
        return get_device(prefer_cuda=True)
    if str(device).lower() in {"cpu"}:
        return torch.device("cpu")
    try:
        return torch.device(str(device))
    except Exception:
        return get_device(prefer_cuda=True)


class Predictor:
    """Central inference engine for Ultralytics YOLO models."""

    def __init__(
        self,
        model_path: Union[str, Path],
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: Optional[Union[str, torch.device]] = None,
        image_size: Union[int, Sequence[int]] = 640,
        verbose: bool = False,
        max_det: int = 1000,
        agnostic_nms: bool = False,
        stream: bool = False,
        half_precision: Optional[bool] = None,
    ) -> None:
        self.model_path = resolve_path(model_path)
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.device = _normalize_device(device)
        self.image_size = validate_image_size(image_size)
        self.verbose = verbose
        self.max_det = int(max_det)
        self.agnostic_nms = bool(agnostic_nms)
        self.stream = bool(stream)
        self.half_precision = self.device.type == "cuda" if half_precision is None else bool(half_precision)
        self.logger = create_logger(
            name="predictor",
            level=logging.DEBUG if verbose else logging.INFO,
            console=True,
        )
        self.model: Optional[YOLO] = None
        self.hazard_classifier: Optional[HazardClassifier] = None
        self.hazard_classifier_path = self._resolve_hazard_classifier_path()
        self.logger.debug(
            "Initialized Predictor(model_path=%s, device=%s, image_size=%s, conf=%.2f, iou=%.2f)",
            self.model_path,
            self.device,
            self.image_size,
            self.confidence_threshold,
            self.iou_threshold,
        )

    def _resolve_hazard_classifier_path(self) -> Optional[Path]:
        """Resolve the optional trained second-stage classifier path."""
        candidate_paths = [
            (Path(__file__).resolve().parents[1] / "models" / "hazard_classifier.pkl"),
            (Path(__file__).resolve().parents[1] / "outputs" / "hazard_model" / "hazard_classifier.pkl"),
            Path.cwd() / "models" / "hazard_classifier.pkl",
            Path.cwd() / "outputs" / "hazard_model" / "hazard_classifier.pkl",
        ]
        for candidate in candidate_paths:
            if candidate.exists():
                return candidate
        return None

    def load_hazard_classifier(self) -> Optional[HazardClassifier]:
        """Load the optional hazard classifier if it is available in the project."""
        if self.hazard_classifier is not None:
            return self.hazard_classifier
        if self.hazard_classifier_path is None:
            return None
        try:
            self.hazard_classifier = HazardClassifier.load(self.hazard_classifier_path)
            self.logger.info("Loaded hazard classifier from %s", self.hazard_classifier_path)
        except Exception as exc:
            self.logger.debug("Unable to load hazard classifier from %s: %s", self.hazard_classifier_path, exc)
            self.hazard_classifier = None
        return self.hazard_classifier

    def validate_model(self) -> Path:
        """Validate the configured model path exists and is supported."""
        validate_model_path(self.model_path)
        return self.model_path

    def validate_input(
        self,
        source: Union[str, Path, np.ndarray],
        allow_stream: bool = False,
    ) -> None:
        """Validate that the provided input source is supported."""
        if isinstance(source, np.ndarray):
            if source.ndim != 3 or source.shape[2] not in {1, 3, 4}:
                raise ValueError("Input frame must be an HxWxC image with 1, 3, or 4 channels.")
            return

        path = Path(source)
        if path.exists():
            if path.is_file():
                if is_supported_image_file(path) or is_supported_video_file(path):
                    return
                raise ValueError(f"Unsupported file type: {path.suffix.lower()}")
            if path.is_dir():
                return
            raise ValueError(f"Unsupported source path: {path}")

        if allow_stream and isinstance(source, (int, str)):
            return

        raise FileNotFoundError(f"Source not found: {source}")

    def load_model(self) -> YOLO:
        """Load the YOLO model into memory once."""
        if self.model is not None:
            return self.model

        self.validate_model()
        self.logger.info("Loading YOLO model from %s", self.model_path)
        model = YOLO(str(self.model_path))
        if hasattr(model, "to"):
            try:
                model.to(self.device)
            except Exception as exc:
                self.logger.warning("Unable to move model to device %s: %s", self.device, exc)
        if self.device.type == "cuda" and self.half_precision:
            try:
                if hasattr(model, "half"):
                    model.half()
            except Exception as exc:
                self.logger.warning("Unable to set half precision: %s", exc)
        self.model = model
        self.logger.info("Model loaded on %s", self.device)
        return self.model

    def warmup(self, batches: int = 1) -> None:
        """Warm up the model with a small dummy inference pass."""
        model = self.load_model()
        dummy = np.zeros((self.image_size[1], self.image_size[0], 3), dtype=np.uint8)
        self.logger.debug("Warming up model with %s batches", batches)
        for _ in range(max(1, batches)):
            try:
                self._infer(model, dummy)
            except Exception as exc:
                self.logger.debug("Warmup pass failed: %s", exc)
                break

    def close(self) -> None:
        """Release the model and free resources."""
        if self.model is None:
            return
        if hasattr(self.model, "close"):
            try:
                self.model.close()
            except Exception as exc:
                self.logger.debug("Error closing model: %s", exc)
        self.model = None
        self.logger.info("Predictor closed")

    def get_model_info(self) -> Dict[str, Any]:
        """Return metadata about the loaded model."""
        model = self.load_model()
        info: Dict[str, Any] = {
            "model_path": str(self.model_path),
            "device": str(self.device),
            "image_size": {"width": self.image_size[0], "height": self.image_size[1]},
            "max_det": self.max_det,
            "agnostic_nms": self.agnostic_nms,
            "stream": self.stream,
        }
        if hasattr(model, "model"):
            backend = getattr(model, "model")
            if hasattr(backend, "yaml"):
                info["model_version"] = getattr(backend, "yaml")
        return info

    def get_class_names(self) -> Tuple[str, ...]:
        """Return the class names associated with the loaded model."""
        model = self.load_model()
        names = getattr(model, "names", None)
        if isinstance(names, dict):
            return tuple(str(names[key]) for key in sorted(names.keys()))
        if isinstance(names, (list, tuple)):
            return tuple(str(name) for name in names)
        return tuple()

    def _infer(self, model: YOLO, source: Any, batch_size: Optional[int] = None) -> Any:
        """Run the model inference call with configured parameters."""
        kwargs: Dict[str, Any] = {
            "source": source,
            "imgsz": self.image_size,
            "conf": self.confidence_threshold,
            "iou": self.iou_threshold,
            "max_det": self.max_det,
            "agnostic_nms": self.agnostic_nms,
            "device": str(self.device),
            "stream": self.stream,
            "verbose": self.verbose,
        }
        if batch_size is not None:
            kwargs["batch"] = int(batch_size)
        if hasattr(model, "predict"):
            return model.predict(**kwargs)
        return model(**kwargs)

    def _build_prediction_metadata(
        self,
        inference_time_ms: float,
        source: Optional[str],
    ) -> PredictionMetadata:
        """Build metadata for serialized JSON output."""
        return PredictionMetadata(
            model_name=self.model_path.stem,
            model_version=str(self.get_model_info().get("model_version", "")) or None,
            inference_time_ms=inference_time_ms,
            device=str(self.device),
            image_size={"width": self.image_size[0], "height": self.image_size[1]},
            extra={"source": source} if source is not None else {},
        )

    def _result_to_detections(
        self,
        result: Any,
        source: Optional[str] = None,
        frame_id: Optional[str] = None,
    ) -> List[Detection]:
        """Convert a single Ultralytics result object to postprocessed detections."""
        return extract_detections_from_result(
            result=result,
            confidence_threshold=self.confidence_threshold,
            allowed_classes=None,
            iou_threshold=self.iou_threshold,
            logger=self.logger,
            source=source,
        )

    def _build_output(
        self,
        results: Sequence[Any],
        sources: Sequence[Optional[str]],
        frame_ids: Sequence[str],
        image_paths: Sequence[Optional[Union[str, Path]]],
        return_raw: bool,
        return_detections: bool,
        return_json: bool,
        inference_time_ms: float = 0.0,
    ) -> Union[Any, Dict[str, Any], List[Any]]:
        """Assemble outputs for one or more predicted frames."""
        outputs: List[Dict[str, Any]] = []
        hazard_analyzer = HazardAnalyzer()
        hazard_classifier = self.load_hazard_classifier()

        for index, result in enumerate(results):
            source = sources[index]
            frame_id = frame_ids[index]
            image_path = image_paths[index] if index < len(image_paths) else None
            detections = self._result_to_detections(result, source=source, frame_id=frame_id)
            metadata = self._build_prediction_metadata(
                inference_time_ms=inference_time_ms,
                source=source,
            )
            
            # Determine actual image size and perform hazard analysis if applicable
            hazard_results = None
            actual_image_size = self.image_size
            
            if image_path is not None and detections:
                try:
                    image = load_image(image_path)
                    actual_image_size = (image.shape[1], image.shape[0])  # width, height
                    hazard_results = [hazard_analyzer.analyze_detection(det, image) for det in detections]
                    if hazard_classifier is not None:
                        hazard_results = [apply_hazard_classifier(result, hazard_classifier) for result in hazard_results]
                except Exception as exc:
                    self.logger.debug("Hazard analysis failed for %s: %s", image_path, exc)
                    hazard_results = None
            else:
                # For video/webcam frames, try to extract original dimensions from result
                try:
                    actual_image_size = _extract_image_size(result)
                except Exception:
                    actual_image_size = self.image_size
            
            frame_json = serialize_prediction(
                detections=detections,
                frame_id=frame_id,
                source=source,
                image_size=actual_image_size,
                metadata=metadata,
                timestamp=None,
                hazard_analysis_results=hazard_results,
            )
            outputs.append(
                {
                    "raw": result,
                    "detections": detections,
                    "json": frame_json,
                    "hazard_results": hazard_results,
                }
            )

        if len(outputs) == 1:
            output = outputs[0]
            selected = {
                key: value
                for key, value in output.items()
                if (key == "raw" and return_raw)
                or (key == "detections" and return_detections)
                or (key == "json" and return_json)
            }
            if len(selected) == 1:
                return next(iter(selected.values()))
            return selected

        aggregated: Dict[str, List[Any]] = {"raw": [], "detections": [], "json": []}
        for entry in outputs:
            if return_raw:
                aggregated["raw"].append(entry["raw"])
            if return_detections:
                aggregated["detections"].append(entry["detections"])
            if return_json:
                aggregated["json"].append(entry["json"])
        return {key: value for key, value in aggregated.items() if value}

    def predict_image(
        self,
        image_path: Union[str, Path],
        return_raw: bool = False,
        return_detections: bool = True,
        return_json: bool = False,
        source: Optional[str] = None,
        frame_id: Optional[str] = None,
    ) -> Any:
        """Predict a single image and return requested result types."""
        path = resolve_path(image_path)
        self.validate_input(path)
        model = self.load_model()
        self.logger.info("Predicting image %s", path)
        start = torch.cuda.Event(enable_timing=True) if self.device.type == "cuda" else None
        end = torch.cuda.Event(enable_timing=True) if self.device.type == "cuda" else None
        start_time = time.perf_counter()
        results = self._infer(model, str(path))
        elapsed = (time.perf_counter() - start_time) * 1000.0
        self.logger.debug(
            "Image inference completed in %.2f ms for %s", elapsed, path
        )
        frame_id = frame_id or path.stem
        return self._build_output(
            results if isinstance(results, (list, tuple)) else [results],
            [source],
            [frame_id],
            [path],
            return_raw,
            return_detections,
            return_json,
            inference_time_ms=elapsed,
        )

    def predict_images(
        self,
        image_paths: Sequence[Union[str, Path]],
        return_raw: bool = False,
        return_detections: bool = True,
        return_json: bool = False,
        source_prefix: Optional[str] = None,
    ) -> Any:
        """Predict a batch of images and return requested result types."""
        paths = [resolve_path(path) for path in image_paths]
        for path in paths:
            self.validate_input(path)
        model = self.load_model()
        self.logger.info("Predicting %d images", len(paths))
        sources = [source_prefix or str(path) for path in paths]
        frame_ids = [path.stem for path in paths]
        start_time = time.perf_counter()
        results = self._infer(model, [str(path) for path in paths])
        elapsed = (time.perf_counter() - start_time) * 1000.0
        self.logger.debug("Batch inference completed in %.2f ms for %d images", elapsed, len(paths))
        results_list = list(results) if isinstance(results, Iterable) else [results]
        return self._build_output(
            results_list,
            sources,
            frame_ids,
            paths,
            return_raw,
            return_detections,
            return_json,
            inference_time_ms=elapsed,
        )

    def predict_folder(
        self,
        folder_path: Union[str, Path],
        return_raw: bool = False,
        return_detections: bool = True,
        return_json: bool = False,
        recursive: bool = False,
    ) -> Any:
        """Predict all supported images in a folder."""
        folder = resolve_path(folder_path)
        if not folder.exists() or not folder.is_dir():
            raise FileNotFoundError(f"Folder not found: {folder}")
        image_files = sorted(
            p for p in folder.rglob("*") if is_supported_image_file(p)
        ) if recursive else sorted(
            p for p in folder.iterdir() if p.is_file() and is_supported_image_file(p)
        )
        if not image_files:
            raise ValueError(f"No supported images found in folder: {folder}")
        return self.predict_images(
            image_files,
            return_raw=return_raw,
            return_detections=return_detections,
            return_json=return_json,
            source_prefix=str(folder),
        )

    def predict_video(
        self,
        video_path: Union[str, Path],
        return_raw: bool = False,
        return_detections: bool = True,
        return_json: bool = False,
        source: Optional[str] = None,
    ) -> Any:
        """Predict a video file as a single stream."""
        path = resolve_path(video_path)
        self.validate_input(path)
        if not is_supported_video_file(path):
            raise ValueError(f"Unsupported video file: {path.suffix.lower()}")
        model = self.load_model()
        self.logger.info("Predicting video %s", path)
        start_time = time.perf_counter()
        results = self._infer(model, str(path))
        elapsed = (time.perf_counter() - start_time) * 1000.0
        self.logger.debug("Video inference completed in %.2f ms for %s", elapsed, path)
        results_list = list(results) if isinstance(results, Iterable) else [results]
        frame_ids = [f"{path.stem}_{index:06d}" for index in range(len(results_list))]
        sources = [source or str(path)] * len(results_list)
        image_paths = [None] * len(results_list)  # No individual image paths for video frames
        return self._build_output(
            results_list,
            sources,
            frame_ids,
            image_paths,
            return_raw,
            return_detections,
            return_json,
            inference_time_ms=elapsed,
        )

    def predict_webcam(
        self,
        camera_index: Union[int, str] = 0,
        return_raw: bool = False,
        return_detections: bool = True,
        return_json: bool = False,
        source: Optional[str] = None,
    ) -> Any:
        """Predict a webcam stream by camera index."""
        source_id = int(camera_index) if isinstance(camera_index, str) and camera_index.isdigit() else camera_index
        capture = cv2.VideoCapture(source_id)
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open webcam source: {source_id}")
        capture.release()
        model = self.load_model()
        self.logger.info("Predicting webcam stream %s", source_id)
        start_time = time.perf_counter()
        results = self._infer(model, source_id)
        elapsed = (time.perf_counter() - start_time) * 1000.0
        self.logger.debug("Webcam inference completed in %.2f ms for source %s", elapsed, source_id)
        results_list = list(results) if isinstance(results, Iterable) else [results]
        frame_ids = [f"webcam_{index:06d}" for index in range(len(results_list))]
        sources = [source or f"webcam_{source_id}"] * len(results_list)
        image_paths = [None] * len(results_list)  # No stored images for webcam frames
        return self._build_output(
            results_list,
            sources,
            frame_ids,
            image_paths,
            return_raw,
            return_detections,
            return_json,
            inference_time_ms=elapsed,
        )

    def predict_frame(
        self,
        frame: np.ndarray,
        return_raw: bool = False,
        return_detections: bool = True,
        return_json: bool = False,
        source: Optional[str] = None,
        frame_id: Optional[str] = None,
    ) -> Any:
        """Predict a single in-memory frame from a video or camera source."""
        if not isinstance(frame, np.ndarray):
            raise TypeError("Frame must be a numpy array.")
        self.validate_input(frame)
        model = self.load_model()
        self.logger.info("Predicting frame %s", frame_id or "<frame>")
        start_time = time.perf_counter()
        results = self._infer(model, frame)
        elapsed = (time.perf_counter() - start_time) * 1000.0
        self.logger.debug("Frame inference completed in %.2f ms", elapsed)
        frame_id = frame_id or "frame_000000"
        return self._build_output(
            results if isinstance(results, (list, tuple)) else [results],
            [source],
            [frame_id],
            [None],  # No stored image path for in-memory frames
            return_raw,
            return_detections,
            return_json,
            inference_time_ms=elapsed,
        )
