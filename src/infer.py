from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

try:
    from predictor import Predictor
    from utils import (
        ensure_directory,
        is_supported_image_file,
        is_supported_video_file,
        resolve_path,
        save_json,
        validate_file_exists,
        validate_image_size,
        validate_model_path,
    )
    from json_output import merge_frame_results
except ImportError:
    from src.predictor import Predictor
    from src.utils import (
        ensure_directory,
        is_supported_image_file,
        is_supported_video_file,
        resolve_path,
        save_json,
        validate_file_exists,
        validate_image_size,
        validate_model_path,
    )
    from src.json_output import merge_frame_results


def parse_image_size(value: str) -> Tuple[int, int]:
    """Parse an image size argument into a width/height tuple."""
    candidate = value.strip().lower()
    if "x" in candidate:
        parts = candidate.split("x")
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(
                "Image size must be a single integer or WIDTHxHEIGHT."
            )
        width, height = parts
        try:
            return validate_image_size((int(width), int(height)))
        except Exception as error:
            raise argparse.ArgumentTypeError(str(error))
    try:
        return validate_image_size(int(candidate))
    except Exception as error:
        raise argparse.ArgumentTypeError(str(error))


def parse_webcam_source(value: Optional[str]) -> Union[int, str]:
    """Convert webcam argument to an integer camera index or string device."""
    if value is None:
        return 0
    if value.isdigit():
        return int(value)
    return value


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser for the inference entry point."""
    parser = argparse.ArgumentParser(
        description="Fire & Smoke Detection inference entry point."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to the trained YOLO model file.",
    )
    parser.add_argument(
        "--image",
        action="append",
        help="Path to an image file. Pass multiple times for batch inference.",
    )
    parser.add_argument(
        "--folder",
        help="Path to a folder containing supported image files.",
    )
    parser.add_argument(
        "--video",
        help="Path to a video file to run inference on.",
    )
    parser.add_argument(
        "--webcam",
        nargs="?",
        const="0",
        help="Webcam index or device string for live inference.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Directory to save JSON, annotated images, and video output.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Minimum confidence threshold for predictions.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="Non-max suppression IoU threshold.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Computation device: auto, cpu, cuda, or specific device index.",
    )
    parser.add_argument(
        "--imgsz",
        type=parse_image_size,
        default="640",
        help="Image size for inference. Accepts scalar or WIDTHxHEIGHT.",
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        help="Save prediction results as JSON files.",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Save annotated images for image and folder sources.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Save annotated video for video, webcam, and batch image sources.",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Display annotated frames during inference.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging output.",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=1000,
        help="Maximum number of detections per image.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use streaming mode for video and webcam prediction.",
    )
    return parser


def configure_logger(verbose: bool) -> logging.Logger:
    """Configure a basic logger for the CLI."""
    logger = logging.getLogger("infer")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers.clear()
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def validate_source_selection(args: argparse.Namespace) -> None:
    """Validate that exactly one input source is provided."""
    source_count = 0
    if args.image is not None:
        source_count += 1
    if args.folder is not None:
        source_count += 1
    if args.video is not None:
        source_count += 1
    if args.webcam is not None:
        source_count += 1
    if source_count != 1:
        raise ValueError(
            "Please provide exactly one input source: --image, --folder, --video, or --webcam."
        )


def determine_source_name(args: argparse.Namespace) -> str:
    """Derive a stable name from the selected input source."""
    if args.video is not None:
        return Path(args.video).stem
    if args.folder is not None:
        return Path(args.folder).stem
    if args.image is not None:
        if len(args.image) == 1:
            return Path(args.image[0]).stem
        return "image_batch"
    if args.webcam is not None:
        source = parse_webcam_source(args.webcam)
        return f"webcam_{source}"
    return "prediction"


def validate_paths(args: argparse.Namespace, logger: logging.Logger) -> None:
    """Validate CLI paths and supported inputs before running inference."""
    validate_model_path(args.model)
    if args.image is not None:
        for image_path in args.image:
            validate_file_exists(image_path)
            if not is_supported_image_file(image_path):
                raise ValueError(
                    f"Unsupported image extension: {Path(image_path).suffix.lower()}"
                )
    if args.folder is not None:
        folder = resolve_path(args.folder)
        if not folder.exists() or not folder.is_dir():
            raise FileNotFoundError(f"Folder not found: {folder}")
    if args.video is not None:
        validate_file_exists(args.video)
        if not is_supported_video_file(args.video):
            raise ValueError(
                f"Unsupported video extension: {Path(args.video).suffix.lower()}"
            )
    if args.output is not None:
        ensure_directory(args.output)
    logger.debug("Input paths validated successfully.")


def normalize_prediction_output(output: Any) -> List[Dict[str, Any]]:
    """Normalize predictor output into a list of raw/json pairs."""
    if isinstance(output, dict):
        raw_data = output.get("raw")
        json_data = output.get("json")
        if isinstance(raw_data, list) and isinstance(json_data, list):
            return [
                {"raw": raw_item, "json": json_item}
                for raw_item, json_item in zip(raw_data, json_data)
            ]
        return [{"raw": raw_data, "json": json_data}]
    if isinstance(output, list):
        return output
    return [{"raw": output, "json": None}]


def safe_plot_result(result: Any) -> Optional[Any]:
    """Return an annotated image from a YOLO result object if possible."""
    if hasattr(result, "plot"):
        try:
            return result.plot()
        except Exception:
            pass
    if hasattr(result, "orig_img"):
        return getattr(result, "orig_img")
    if hasattr(result, "orig_imgs"):
        imgs = getattr(result, "orig_imgs")
        if isinstance(imgs, (list, tuple)) and imgs:
            return imgs[0]
    return None


def save_annotated_image(
    frame_id: str,
    result: Any,
    output_dir: Path,
    logger: logging.Logger,
) -> Optional[Path]:
    """Save a single annotated image file from a raw result object."""
    annotated = safe_plot_result(result)
    if annotated is None:
        logger.debug("Unable to generate annotated image for frame %s", frame_id)
        return None
    image_path = output_dir / f"{frame_id}.jpg"
    ensure_directory(output_dir)
    try:
        cv2.imwrite(str(image_path), annotated)
        return image_path
    except Exception as error:
        logger.warning("Failed to write annotated image %s: %s", image_path, error)
        return None


def build_video_writer(
    first_frame: Any, output_path: Path, fps: float, logger: logging.Logger
) -> Optional[cv2.VideoWriter]:
    """Create a video writer for annotated frame output."""
    if first_frame is None or not hasattr(first_frame, "shape"):
        logger.debug("No valid frame available to build video writer.")
        return None
    height, width = first_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        logger.warning("Unable to open video writer at %s", output_path)
        return None
    return writer


def probe_video_fps(video_source: Union[str, Path]) -> float:
    """Probe a video source to obtain its frame rate."""
    capture = cv2.VideoCapture(str(video_source))
    if not capture.isOpened():
        return 30.0
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if fps is None or fps <= 0:
        return 30.0
    return float(fps)


def save_video_output(
    entries: List[Dict[str, Any]],
    output_dir: Path,
    source_name: str,
    fps: float,
    logger: logging.Logger,
) -> Optional[Path]:
    """Save a sequence of annotated frames as a single video file."""
    if not entries:
        return None
    ensure_directory(output_dir)
    video_path = output_dir / f"{source_name}.mp4"
    first_frame = safe_plot_result(entries[0]["raw"])
    writer = build_video_writer(first_frame, video_path, fps, logger)
    if writer is None:
        return None
    try:
        if first_frame is not None:
            writer.write(first_frame)
        for entry in entries[1:]:
            frame_image = safe_plot_result(entry["raw"])
            if frame_image is not None:
                writer.write(frame_image)
    finally:
        writer.release()
    return video_path


def save_json_results(
    entries: List[Dict[str, Any]], output_dir: Path, source_name: str
) -> Optional[Path]:
    """Save JSON prediction output for one or more frames."""
    if not entries:
        return None
    json_root = ensure_directory(output_dir / "json")
    if len(entries) == 1 and entries[0]["json"] is not None:
        file_path = json_root / f"{entries[0]['json'].frame_id}.json"
        save_json(entries[0]["json"].to_dict(), file_path)
        return file_path
    merged = merge_frame_results(
        [entry["json"] for entry in entries if entry["json"] is not None]
    )
    file_path = json_root / f"{source_name}.json"
    save_json(merged, file_path)
    return file_path


def prepare_output_directory(base_output: Optional[str]) -> Path:
    """Create and return the root output directory for all saved files."""
    if base_output is None:
        return ensure_directory(Path.cwd() / "outputs" / "inference")
    return ensure_directory(resolve_path(base_output))


def build_summary_table(
    entries: List[Dict[str, Any]],
    elapsed_seconds: float,
    source_name: str,
) -> Table:
    """Build a rich summary table from prediction outputs."""
    total_frames = len(entries)
    total_detections = 0
    total_fire = 0
    total_smoke = 0
    total_inference_ms = 0.0
    for entry in entries:
        frame_json = entry.get("json")
        if frame_json is None:
            continue
        total_detections += getattr(frame_json, "total_detections", 0)
        total_fire += getattr(frame_json, "fire_count", 0)
        total_smoke += getattr(frame_json, "smoke_count", 0)
        total_inference_ms += getattr(frame_json.metadata, "inference_time_ms", 0.0) or 0.0

    average_inference_ms = (
        total_inference_ms / total_frames if total_frames else 0.0
    )
    fps = total_frames / elapsed_seconds if elapsed_seconds > 0 else 0.0

    table = Table(title="Inference Summary", expand=True)
    table.add_column("Metric", style="bold", no_wrap=True)
    table.add_column("Value", overflow="fold")
    table.add_row("Source", source_name)
    table.add_row("Total frames", str(total_frames))
    table.add_row("Total detections", str(total_detections))
    table.add_row("Fire detections", str(total_fire))
    table.add_row("Smoke detections", str(total_smoke))
    table.add_row("Total time (s)", f"{elapsed_seconds:.3f}")
    table.add_row("Average inference time (ms)", f"{average_inference_ms:.2f}")
    table.add_row("Average FPS", f"{fps:.2f}")
    return table


def run_inference(args: argparse.Namespace, logger: logging.Logger) -> None:
    """Run a prediction session using the configured predictor and CLI arguments."""
    validate_source_selection(args)
    validate_paths(args, logger)
    output_dir = prepare_output_directory(args.output)
    source_name = determine_source_name(args)

    predictor = Predictor(
        model_path=args.model,
        confidence_threshold=args.confidence,
        iou_threshold=args.iou,
        device=args.device,
        image_size=args.imgsz,
        verbose=args.verbose,
        max_det=args.max_det,
        stream=args.stream,
    )
    logger.info("Loading model and preparing inference pipeline.")
    predictor.load_model()

    prediction_result: Any
    active_source: str

    if args.image is not None:
        image_paths = [resolve_path(path) for path in args.image]
        if len(image_paths) == 1:
            active_source = str(image_paths[0])
            prediction_result = predictor.predict_image(
                image_paths[0],
                return_raw=True,
                return_json=True,
            )
        else:
            active_source = "image_batch"
            prediction_result = predictor.predict_images(
                image_paths,
                return_raw=True,
                return_json=True,
            )
    elif args.folder is not None:
        folder_path = resolve_path(args.folder)
        active_source = str(folder_path)
        prediction_result = predictor.predict_folder(
            folder_path,
            return_raw=True,
            return_json=True,
        )
    elif args.video is not None:
        video_path = resolve_path(args.video)
        active_source = str(video_path)
        prediction_result = predictor.predict_video(
            video_path,
            return_raw=True,
            return_json=True,
            source=str(video_path),
        )
    else:
        webcam_source = parse_webcam_source(args.webcam)
        active_source = f"webcam_{webcam_source}"
        prediction_result = predictor.predict_webcam(
            webcam_source,
            return_raw=True,
            return_json=True,
            source=str(webcam_source),
        )

    entries = normalize_prediction_output(prediction_result)
    logger.info(
        "Prediction complete: %d frames processed from %s",
        len(entries),
        active_source,
    )

    start_write = time.perf_counter()
    if args.save_json:
        json_path = save_json_results(entries, output_dir, source_name)
        if json_path is not None:
            logger.info("Saved JSON output to %s", json_path)

    if args.save_images:
        images_dir = ensure_directory(output_dir / "images")
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=Console(),
        ) as progress:
            task = progress.add_task("Saving annotated images", total=len(entries))
            for entry in entries:
                frame_json = entry.get("json")
                frame_id = getattr(frame_json, "frame_id", str(progress.task_id))
                save_annotated_image(frame_id, entry["raw"], images_dir, logger)
                progress.advance(task)
        logger.info("Annotated images saved to %s", images_dir)

    video_path: Optional[Path] = None
    if args.save_video:
        video_dir = ensure_directory(output_dir / "video")
        fps = probe_video_fps(args.video) if args.video is not None else 30.0
        video_path = save_video_output(entries, video_dir, source_name, fps, logger)
        if video_path is not None:
            logger.info("Annotated video saved to %s", video_path)

    if args.display:
        window_name = "Fire & Smoke Detection"
        for entry in entries:
            frame = safe_plot_result(entry["raw"])
            if frame is None:
                continue
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()

    total_write = time.perf_counter() - start_write
    logger.debug("Output serialization and saving completed in %.3f seconds.", total_write)

    console = Console()
    table = build_summary_table(entries, total_write, active_source)
    console.print(Panel(table, title="Inference Results"))


def main() -> None:
    """Entry point for running the inference CLI."""
    parser = build_parser()
    args = parser.parse_args()
    logger = configure_logger(args.verbose)
    try:
        run_inference(args, logger)
    except Exception as error:
        logger.error("Inference failed: %s", error)
        Console().print(f"[bold red]ERROR[/bold red] {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
