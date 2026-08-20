from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for entry in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from json_output import save_json_output
from predictor import Predictor
from utils import ensure_directory, is_supported_image_file, validate_model_path


DESCRIPTION = "Manual integration test for the trained Fire & Smoke YOLO model."


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for manual inference testing."""
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument(
        "--image",
        nargs="+",
        required=True,
        help="One or more image paths to run inference on.",
    )
    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "models" / "best.pt"),
        help="Path to the trained YOLO model file.",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "outputs" / "test_inference"),
        help="Directory where annotated images and JSON outputs will be saved.",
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
        help="Non-maximum suppression IoU threshold.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Computation device: auto, cpu, cuda, or a device index.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size used by the YOLO model.",
    )
    return parser.parse_args()


def resolve_image_path(image_value: str) -> Path:
    """Resolve an image path relative to the current working directory."""
    path = Path(image_value).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path


def format_hazard_analysis_features(hazard_data: Optional[dict[str, Any]]) -> str:
    """Format hazard analysis features for display."""
    if hazard_data is None:
        return "  [Hazard analysis not performed]"
    
    lines = []
    
    # HSV features
    hsv = hazard_data.get("hsv", {})
    lines.append("    HSV:")
    lines.append(f"      mean_hue={hsv.get('mean_hue', 0):.2f}, mean_saturation={hsv.get('mean_saturation', 0):.3f}, mean_value={hsv.get('mean_value', 0):.3f}")
    lines.append(f"      hue_p05={hsv.get('hue_p05', 0):.2f}, hue_p95={hsv.get('hue_p95', 0):.2f}")
    lines.append(f"      saturation_p05={hsv.get('saturation_p05', 0):.3f}, saturation_p95={hsv.get('saturation_p95', 0):.3f}")
    lines.append(f"      value_p05={hsv.get('value_p05', 0):.3f}, value_p95={hsv.get('value_p95', 0):.3f}")
    lines.append(f"      high_saturation_ratio={hsv.get('high_saturation_ratio', 0):.3f}, high_value_ratio={hsv.get('high_value_ratio', 0):.3f}")
    
    # Intensity features
    intensity = hazard_data.get("intensity", {})
    lines.append("    Intensity:")
    lines.append(f"      mean_brightness={intensity.get('mean_brightness', 0):.3f}, max_brightness={intensity.get('max_brightness', 0):.3f}, p95_brightness={intensity.get('p95_brightness', 0):.3f}")
    lines.append(f"      bright_pixel_ratio={intensity.get('bright_pixel_ratio', 0):.3f}")
    lines.append(f"      normalized_mean_brightness={intensity.get('normalized_mean_brightness', 0):.3f}")
    lines.append(f"      normalized_max_brightness={intensity.get('normalized_max_brightness', 0):.3f}")
    lines.append(f"      normalized_p95_brightness={intensity.get('normalized_p95_brightness', 0):.3f}")
    
    # Region features
    region = hazard_data.get("region", {})
    lines.append("    Region:")
    lines.append(f"      width={region.get('width', 0):.1f}, height={region.get('height', 0):.1f}, area={region.get('area', 0):.1f}")
    lines.append(f"      normalized_area={region.get('normalized_area', 0):.6f}, aspect_ratio={region.get('aspect_ratio', 0):.3f}")
    
    # Final hazard decision
    lines.append(f"    Final hazard decision: {hazard_data.get('final_decision', 'UNKNOWN')}")
    lines.append(f"    Decision reason: {hazard_data.get('decision_reason', 'Unknown')}")
    
    return "\n".join(lines)


def print_detection_summary(image_path: Path, frame_json: Optional[Any]) -> None:
    """Print a detailed summary with detections and hazard analysis features."""
    print(f"Image: {image_path}")
    
    if frame_json is None:
        print("  No structured output available.")
        return
    
    detections = frame_json.detections if hasattr(frame_json, 'detections') else []
    if not detections:
        print("  No detections.")
        return

    print(f"  Number of detections: {len(detections)}")
    for index, detection_json in enumerate(detections, 1):
        detection_dict = detection_json.to_dict() if hasattr(detection_json, 'to_dict') else detection_json
        
        bbox = detection_dict.get('bounding_box', {})
        class_name = detection_dict.get('class_name', 'unknown')
        confidence = detection_dict.get('confidence', 0.0)
        
        print(f"  {index}. {class_name} | confidence={confidence:.3f} | "
              f"bbox=(x1={bbox.get('x1', 0):.1f}, y1={bbox.get('y1', 0):.1f}, x2={bbox.get('x2', 0):.1f}, y2={bbox.get('y2', 0):.1f})")
        
        # Print hazard analysis features if available
        hazard_analysis = detection_dict.get('hazard_analysis')
        if hazard_analysis:
            print(format_hazard_analysis_features(hazard_analysis))


def save_annotated_image(raw_result: Any, output_path: Path) -> None:
    """Save an annotated image generated by the existing YOLO result object."""
    annotated = None
    if hasattr(raw_result, "plot"):
        try:
            annotated = raw_result.plot()
        except Exception:
            annotated = None

    if annotated is None and hasattr(raw_result, "orig_img"):
        annotated = getattr(raw_result, "orig_img")

    if annotated is None:
        raise RuntimeError("Unable to generate an annotated image from the prediction result.")

    if not cv2.imwrite(str(output_path), annotated):
        raise RuntimeError(f"Failed to write annotated image to {output_path}")


def main() -> None:
    args = parse_args()

    try:
        model_path = validate_model_path(args.model)
    except Exception as exc:
        print(f"[ERROR] Unable to use model {args.model}: {exc}")
        return

    output_dir = ensure_directory(args.output)
    predictor = Predictor(
        model_path=model_path,
        confidence_threshold=args.confidence,
        iou_threshold=args.iou,
        device=args.device,
        image_size=args.imgsz,
        verbose=False,
    )

    print(f"Model: {model_path}")
    print(f"Output directory: {output_dir}")

    for image_value in args.image:
        image_path = resolve_image_path(image_value)
        if not image_path.exists() or not image_path.is_file():
            print(f"[SKIP] Missing or invalid image path: {image_path}")
            continue

        if not is_supported_image_file(image_path):
            print(f"[SKIP] Unsupported image extension: {image_path}")
            continue

        print("-" * 72)
        try:
            inference_output = predictor.predict_image(
                image_path,
                return_raw=True,
                return_detections=True,
                return_json=True,
            )
        except Exception as exc:
            print(f"[ERROR] Inference failed for {image_path}: {exc}")
            continue

        detections = inference_output.get("detections", []) if isinstance(inference_output, dict) else []
        raw_result = inference_output.get("raw") if isinstance(inference_output, dict) else None
        frame_json = inference_output.get("json") if isinstance(inference_output, dict) else None

        print_detection_summary(image_path, frame_json)

        annotated_path = output_dir / f"{image_path.stem}_annotated.jpg"
        json_path = output_dir / f"{image_path.stem}.json"

        try:
            save_annotated_image(raw_result, annotated_path)
            print(f"  Annotated image saved: {annotated_path}")
        except Exception as exc:
            print(f"  Annotated image save failed: {exc}")

        if frame_json is not None:
            try:
                save_json_output(frame_json.to_dict(), json_path)
                print(f"  JSON output saved: {json_path}")
            except Exception as exc:
                print(f"  JSON output save failed: {exc}")
        else:
            print("  Structured JSON output unavailable.")

    print("-" * 72)
    print("Manual usage: python tests/test_inference.py --image path/to/image.jpg")
    print("Reused modules: src.predictor.Predictor, src.json_output.save_json_output, src.utils.ensure_directory/is_supported_image_file")
    print(f"Outputs are saved under: {output_dir}")


if __name__ == "__main__":
    main()
