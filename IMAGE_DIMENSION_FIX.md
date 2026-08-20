# Image Dimension Fix - Summary Report

## Issue Fixed

Previously, `FrameJSON` was using `self.image_size` (the configured YOLO inference size, e.g., 640x640) instead of the actual original image dimensions. This caused dimension mismatches when images had different native resolutions.

## Files Modified

### src/predictor.py

**Line 16 (Import section):**
```python
from postprocess import Detection, extract_detections_from_result, _extract_image_size
```
- Added import of `_extract_image_size` function

**Lines 267-292 (_build_output method - loop body):**
Changed from:
```python
# Load image and perform hazard analysis if image path is available
hazard_results = None
if image_path is not None and detections:
    try:
        image = load_image(image_path)
        hazard_results = [hazard_analyzer.analyze_detection(det, image) for det in detections]
    except Exception as exc:
        self.logger.debug("Hazard analysis failed for %s: %s", image_path, exc)
        hazard_results = None

frame_json = serialize_prediction(
    detections=detections,
    frame_id=frame_id,
    source=source,
    image_size=self.image_size,  # ❌ WRONG: Uses inference size
    ...
)
```

To:
```python
# Determine actual image size and perform hazard analysis if applicable
hazard_results = None
actual_image_size = self.image_size

if image_path is not None and detections:
    try:
        image = load_image(image_path)
        actual_image_size = (image.shape[1], image.shape[0])  # width, height
        hazard_results = [hazard_analyzer.analyze_detection(det, image) for det in detections]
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
    image_size=actual_image_size,  # ✅ CORRECT: Uses actual image dimensions
    ...
)
```

## Actual Dimensions Now Passed to FrameJSON

### For Image Inference (`predict_image`, `predict_images`, `predict_folder`):
- **Source**: Loaded actual image file using `load_image(image_path)`
- **Dimensions**: `(image.shape[1], image.shape[0])` = actual file dimensions
- **Example**: 1920x1080 image → FrameJSON gets (1920, 1080)

### For Video Inference (`predict_video`):
- **Source**: YOLO result object
- **Dimensions**: `_extract_image_size(result)` = original frame dimensions from video metadata
- **Example**: 1280x720 video → FrameJSON gets (1280, 720)

### For Webcam Inference (`predict_webcam`):
- **Source**: YOLO result object
- **Dimensions**: `_extract_image_size(result)` = original camera frame dimensions
- **Example**: 640x480 webcam → FrameJSON gets (640, 480)

### For In-Memory Frames (`predict_frame`):
- **Source**: YOLO result object
- **Dimensions**: `_extract_image_size(result)` = frame array dimensions
- **Example**: 800x600 array → FrameJSON gets (800, 600)

### Fallback (error cases):
- **Dimensions**: `self.image_size` = configured inference size (e.g., 640x640)

## Additional Context

### Metadata vs. Frame Dimensions
- **metadata.image_size** (in FrameJSON): Remains `self.image_size` = the YOLO inference configuration size
  - This correctly documents what the model was configured for
- **frame.image_size** (in FrameJSON): Now uses `actual_image_size` = the original input image dimensions
  - This correctly describes the actual input being processed

### Detection Consistency
- **Detection.image_size**: Already uses correct original dimensions (extracted via `_extract_image_size(result)`)
- **FrameJSON.image_size**: Now matches Detection.image_size values
- **Normalization**: All normalized bounding box coordinates use correct original dimensions

## Testing Impact
- No changes to YOLO inference behavior
- No changes to hazard analysis calculations
- No changes to model weights or dataset
- FrameJSON now correctly reports actual input dimensions
- JSON output is backward compatible (new accuracy is transparent to consumers)

## Lines Changed

| File | Line Range | Change |
|------|-----------|--------|
| src/predictor.py | 16 | Added `_extract_image_size` import |
| src/predictor.py | 267-292 | Logic for computing `actual_image_size` and passing to `serialize_prediction()` |

Total: 2 locations modified in 1 file
