from __future__ import annotations

import json
import logging
import os
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TypeVar, Union

import cv2
import numpy as np
import torch
import yaml
from rich.console import Console

SUPPORTED_IMAGE_EXTENSIONS: Tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
)
SUPPORTED_VIDEO_EXTENSIONS: Tuple[str, ...] = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".wmv",
    ".flv",
    ".webm",
)


T = TypeVar("T")


@dataclass(frozen=True)
class DeviceInfo:
    """Hardware device metadata for inference and reporting."""

    device: torch.device
    is_cuda: bool
    gpu_count: int
    gpu_names: List[str] = field(default_factory=list)
    total_memory_bytes: Dict[str, int] = field(default_factory=dict)
    current_memory_bytes: Dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ImageValidationResult:
    """Result from validating an image file."""

    valid: bool
    reason: Optional[str] = None
    shape: Optional[Tuple[int, int, int]] = None


@dataclass
class Timer:
    """Simple timer to measure elapsed time."""

    name: str = "timer"
    start_time: float = field(init=False, default=0.0)
    end_time: float = field(init=False, default=0.0)

    def __enter__(self) -> Timer:
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.end_time = time.perf_counter()

    @property
    def elapsed(self) -> float:
        """Elapsed time in seconds."""
        if self.end_time and self.start_time:
            return self.end_time - self.start_time
        return time.perf_counter() - self.start_time


def create_logger(
    name: str = "fire_smoke",
    level: int = logging.INFO,
    log_file_path: Optional[Union[str, Path]] = None,
    console: bool = True,
    file_mode: str = "a",
) -> logging.Logger:
    """Create a configured logger with optional file output."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        "%Y-%m-%d %H:%M:%S",
    )

    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file_path is not None:
        file_path = Path(log_file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(file_path, mode=file_mode, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    if not logger.handlers:
        logger.addHandler(logging.NullHandler())

    return logger


def get_project_root(
    start_path: Optional[Union[str, Path]] = None,
    markers: Optional[Iterable[str]] = None,
) -> Path:
    """Detect the project root directory by searching for marker files or directories."""
    start = Path(start_path) if start_path else Path(__file__).resolve()
    current = start.resolve() if start.exists() else Path.cwd().resolve()

    if current.is_file():
        current = current.parent

    default_markers = {"requirements.txt", "pyproject.toml", "README.md", ".git", "config"}
    marker_set = set(markers) if markers else default_markers

    for directory in [current] + list(current.parents):
        if any((directory / marker).exists() for marker in marker_set):
            return directory

    return current


def resolve_path(
    path_value: Union[str, Path], root: Optional[Union[str, Path]] = None
) -> Path:
    """Resolve a filesystem path relative to a given root or cwd."""
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        base = Path(root).resolve() if root is not None else Path.cwd().resolve()
        path = base.joinpath(path)
    return path.resolve()


def ensure_directory(path_value: Union[str, Path]) -> Path:
    """Create a directory and all parents if they do not already exist."""
    directory = resolve_path(path_value)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def validate_file_exists(
    path_value: Union[str, Path], must_be_file: bool = True
) -> Path:
    """Validate that a path exists and optionally that it is a file."""
    path = resolve_path(path_value)
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")
    if must_be_file and not path.is_file():
        raise FileNotFoundError(f"Expected a file path, got a directory: {path}")
    return path


def is_supported_image_file(path_value: Union[str, Path]) -> bool:
    """Return True when the path has a supported image extension."""
    path = Path(path_value)
    return path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def is_supported_video_file(path_value: Union[str, Path]) -> bool:
    """Return True when the path has a supported video extension."""
    path = Path(path_value)
    return path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return the most appropriate torch device for the environment."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_gpu_info() -> DeviceInfo:
    """Collect GPU metadata when CUDA is available."""
    if not torch.cuda.is_available():
        return DeviceInfo(
            device=torch.device("cpu"),
            is_cuda=False,
            gpu_count=0,
        )

    gpu_count = torch.cuda.device_count()
    names: List[str] = []
    total_memory: Dict[str, int] = {}
    current_memory: Dict[str, int] = {}

    for index in range(gpu_count):
        device_name = torch.cuda.get_device_name(index)
        names.append(device_name)
        properties = torch.cuda.get_device_properties(index)
        total_memory[device_name] = int(properties.total_memory)
        current_memory[device_name] = int(torch.cuda.memory_allocated(index))

    return DeviceInfo(
        device=torch.device("cuda"),
        is_cuda=True,
        gpu_count=gpu_count,
        gpu_names=names,
        total_memory_bytes=total_memory,
        current_memory_bytes=current_memory,
    )


def load_image(path_value: Union[str, Path]) -> np.ndarray:
    """Load an image with OpenCV and convert it to RGB format."""
    path = validate_file_exists(path_value)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image file: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def validate_image(
    path_value: Union[str, Path],
    min_height: int = 1,
    min_width: int = 1,
    require_channels: int = 3,
) -> ImageValidationResult:
    """Validate that an image file can be loaded and meets minimum dimensions."""
    path = Path(path_value)
    if not path.exists():
        return ImageValidationResult(valid=False, reason=f"File not found: {path}")

    if not is_supported_image_file(path):
        return ImageValidationResult(
            valid=False,
            reason=f"Unsupported image extension: {path.suffix.lower()}",
        )

    try:
        image = load_image(path)
    except Exception as exc:
        return ImageValidationResult(valid=False, reason=str(exc))

    if image.ndim != 3 or image.shape[2] != require_channels:
        return ImageValidationResult(
            valid=False,
            reason=f"Expected {require_channels} channels, got shape {image.shape}",
            shape=tuple(image.shape) if image.ndim == 3 else None,
        )

    height, width = image.shape[:2]
    if width < min_width or height < min_height:
        return ImageValidationResult(
            valid=False,
            reason=f"Image is too small: {width}x{height}, minimum is {min_width}x{min_height}",
            shape=(height, width, image.shape[2]),
        )

    return ImageValidationResult(valid=True, shape=(height, width, image.shape[2]))


@contextmanager
def timer(name: str = "timer") -> Timer:
    """Context manager that measures elapsed time for a block."""
    t = Timer(name=name)
    t.__enter__()
    try:
        yield t
    finally:
        t.__exit__(None, None, None)


def measure_execution_time(
    func: Callable[..., T], *args: Any, **kwargs: Any
) -> Tuple[T, float]:
    """Execute a function and return its result together with the elapsed time."""
    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - start
    return result, elapsed


def initialize_seed(seed: int, use_torch: bool = True) -> None:
    """Seed all Python, NumPy, and optionally Torch random number generators."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if use_torch:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def save_json(
    data: Any,
    path_value: Union[str, Path],
    indent: int = 2,
    sort_keys: bool = True,
    ensure_ascii: bool = False,
) -> Path:
    """Save a Python object to a JSON file."""
    path = resolve_path(path_value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii)
    return path


def load_json(path_value: Union[str, Path]) -> Any:
    """Load JSON data from a file."""
    path = validate_file_exists(path_value)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_yaml(path_value: Union[str, Path]) -> Any:
    """Load YAML data from a file."""
    path = validate_file_exists(path_value)
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_yaml(
    data: Any,
    path_value: Union[str, Path],
    default_flow_style: bool = False,
    sort_keys: bool = True,
) -> Path:
    """Save Python data to a YAML file."""
    path = resolve_path(path_value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, default_flow_style=default_flow_style, sort_keys=sort_keys)
    return path


def get_rich_console(force_terminal: bool = False, width: Optional[int] = None) -> Console:
    """Create a Rich console instance for formatted output."""
    return Console(force_terminal=force_terminal, width=width)


def validate_model_path(
    path_value: Union[str, Path],
    root: Optional[Union[str, Path]] = None,
    supported_extensions: Optional[Sequence[str]] = None,
) -> Path:
    """Validate that a model path exists and has an accepted extension."""
    supported = tuple(
        ext.lower()
        for ext in (
            supported_extensions
            if supported_extensions is not None
            else (".pt", ".pth", ".onnx", ".yaml", ".engine", ".tflite")
        )
    )
    path = resolve_path(path_value, root)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    if path.suffix.lower() not in supported:
        raise ValueError(
            f"Unsupported model extension '{path.suffix.lower()}'. Supported: {supported}"
        )
    return path


def validate_confidence_threshold(value: float) -> float:
    """Validate a confidence threshold is in the valid range [0.0, 1.0]."""
    if not isinstance(value, (float, int)):
        raise TypeError("Confidence threshold must be numeric.")
    threshold = float(value)
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("Confidence threshold must be between 0.0 and 1.0.")
    return threshold


def validate_iou_threshold(value: float) -> float:
    """Validate an IoU threshold is in the valid range [0.0, 1.0]."""
    if not isinstance(value, (float, int)):
        raise TypeError("IoU threshold must be numeric.")
    threshold = float(value)
    if threshold < 0.0 or threshold > 1.0:
        raise ValueError("IoU threshold must be between 0.0 and 1.0.")
    return threshold


def validate_image_size(size: Union[int, Sequence[int]]) -> Tuple[int, int]:
    """Validate a YOLO image size as either a scalar or a two-item sequence."""
    if isinstance(size, int):
        if size <= 0:
            raise ValueError("Image size must be a positive integer.")
        return size, size

    if isinstance(size, Sequence):
        if len(size) != 2:
            raise ValueError("Image size must be a scalar or a sequence of two integers.")
        width, height = size
        if not isinstance(width, int) or not isinstance(height, int):
            raise TypeError("Image size dimensions must be integers.")
        if width <= 0 or height <= 0:
            raise ValueError("Image size dimensions must be positive.")
        return width, height

    raise TypeError("Image size must be an int or a sequence of two ints.")
