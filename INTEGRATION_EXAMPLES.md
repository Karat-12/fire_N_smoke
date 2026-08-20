# Hazard Analysis Integration Examples

## Terminal Output Example

```
------------------------------------------------------------------------
Image: /path/to/fire_image.jpg
  Number of detections: 2
  1. fire | confidence=0.897 | bbox=(x1=120.5, y1=95.3, x2=285.7, y2=210.8)
    HSV:
      mean_hue=12.34, mean_saturation=0.845, mean_value=0.723
      hue_p05=8.12, hue_p95=18.56
      saturation_p05=0.612, saturation_p95=0.961
      value_p05=0.456, value_p95=0.987
      high_saturation_ratio=0.742, high_value_ratio=0.613
    Intensity:
      mean_brightness=0.512, max_brightness=0.995, p95_brightness=0.891
      bright_pixel_ratio=0.684
      normalized_mean_brightness=0.512
      normalized_max_brightness=0.995
      normalized_p95_brightness=0.891
    Region:
      width=165.2, height=115.5, area=19076.6
      normalized_area=0.046, aspect_ratio=1.431
    Final hazard decision: unknown
    Decision reason: Feature-based hazard classification is not implemented or calibrated yet; the final decision remains unknown until multi-signal scoring is added.
  2. smoke | confidence=0.742 | bbox=(x1=310.2, y1=140.1, x2=420.8, y2=195.3)
    HSV:
      mean_hue=45.67, mean_saturation=0.234, mean_value=0.567
      hue_p05=35.23, hue_p95=52.89
      saturation_p05=0.089, saturation_p95=0.512
      value_p05=0.234, value_p95=0.823
      high_saturation_ratio=0.156, high_value_ratio=0.445
    Intensity:
      mean_brightness=0.412, max_brightness=0.854, p95_brightness=0.756
      bright_pixel_ratio=0.389
      normalized_mean_brightness=0.412
      normalized_max_brightness=0.854
      normalized_p95_brightness=0.756
    Region:
      width=110.6, height=55.2, area=6101.1
      normalized_area=0.015, aspect_ratio=2.004
    Final hazard decision: unknown
    Decision reason: Feature-based hazard classification is not implemented or calibrated yet; the final decision remains unknown until multi-signal scoring is added.
  Annotated image saved: /path/to/outputs/fire_image_annotated.jpg
  JSON output saved: /path/to/outputs/fire_image.json
------------------------------------------------------------------------
```

## JSON Output Example

```json
{
  "frame_id": "fire_image",
  "timestamp": "2026-08-13T14:23:45.123Z",
  "source": "/path/to/fire_image.jpg",
  "image_size": {
    "width": 640,
    "height": 480
  },
  "detections": [
    {
      "class_id": 0,
      "class_name": "fire",
      "confidence": 0.897,
      "bounding_box": {
        "x1": 120.5,
        "y1": 95.3,
        "x2": 285.7,
        "y2": 210.8
      },
      "normalized_bounding_box": {
        "x1": 0.188,
        "y1": 0.198,
        "x2": 0.446,
        "y2": 0.439
      },
      "hazard_analysis": {
        "hsv": {
          "mean_hue": 12.34,
          "mean_saturation": 0.845,
          "mean_value": 0.723,
          "hue_p05": 8.12,
          "hue_p95": 18.56,
          "saturation_p05": 0.612,
          "saturation_p95": 0.961,
          "value_p05": 0.456,
          "value_p95": 0.987,
          "high_saturation_ratio": 0.742,
          "high_value_ratio": 0.613
        },
        "intensity": {
          "mean_brightness": 0.512,
          "max_brightness": 0.995,
          "p95_brightness": 0.891,
          "bright_pixel_ratio": 0.684,
          "normalized_mean_brightness": 0.512,
          "normalized_max_brightness": 0.995,
          "normalized_p95_brightness": 0.891
        },
        "region": {
          "width": 165.2,
          "height": 115.5,
          "area": 19076.6,
          "normalized_area": 0.046,
          "aspect_ratio": 1.431
        },
        "final_decision": "unknown",
        "decision_reason": "Feature-based hazard classification is not implemented or calibrated yet; the final decision remains unknown until multi-signal scoring is added.",
        "analysis_version": "hazard-v1",
        "notes": [
          "HSV and brightness values are measured as features only; they are not interpreted as direct hazard rules.",
          "Final hazardous/non-hazardous classification remains for future calibration."
        ]
      }
    },
    {
      "class_id": 1,
      "class_name": "smoke",
      "confidence": 0.742,
      "bounding_box": {
        "x1": 310.2,
        "y1": 140.1,
        "x2": 420.8,
        "y2": 195.3
      },
      "normalized_bounding_box": {
        "x1": 0.485,
        "y1": 0.292,
        "x2": 0.657,
        "y2": 0.407
      },
      "hazard_analysis": {
        "hsv": {
          "mean_hue": 45.67,
          "mean_saturation": 0.234,
          "mean_value": 0.567,
          "hue_p05": 35.23,
          "hue_p95": 52.89,
          "saturation_p05": 0.089,
          "saturation_p95": 0.512,
          "value_p05": 0.234,
          "value_p95": 0.823,
          "high_saturation_ratio": 0.156,
          "high_value_ratio": 0.445
        },
        "intensity": {
          "mean_brightness": 0.412,
          "max_brightness": 0.854,
          "p95_brightness": 0.756,
          "bright_pixel_ratio": 0.389,
          "normalized_mean_brightness": 0.412,
          "normalized_max_brightness": 0.854,
          "normalized_p95_brightness": 0.756
        },
        "region": {
          "width": 110.6,
          "height": 55.2,
          "area": 6101.1,
          "normalized_area": 0.015,
          "aspect_ratio": 2.004
        },
        "final_decision": "unknown",
        "decision_reason": "Feature-based hazard classification is not implemented or calibrated yet; the final decision remains unknown until multi-signal scoring is added.",
        "analysis_version": "hazard-v1",
        "notes": [
          "HSV and brightness values are measured as features only; they are not interpreted as direct hazard rules.",
          "Final hazardous/non-hazardous classification remains for future calibration."
        ]
      }
    }
  ],
  "summary": {
    "total_detections": 2,
    "fire_count": 1,
    "smoke_count": 1
  },
  "metadata": {
    "model_name": "best",
    "model_version": "yolo11n",
    "inference_time_ms": 45.23,
    "device": "cuda:0",
    "image_size": {
      "width": 640,
      "height": 480
    }
  }
}
```

## Command to Run

```bash
python tests/test_inference.py --image /path/to/fire_image.jpg --model models/best.pt --output outputs/test_inference
```

Or with multiple images:

```bash
python tests/test_inference.py --image /path/to/image1.jpg /path/to/image2.jpg --model models/best.pt --output outputs/test_inference --confidence 0.25 --iou 0.45
```

## Output Files Generated

- `outputs/test_inference/{image_name}_annotated.jpg` - Image with YOLO detection boxes
- `outputs/test_inference/{image_name}.json` - Full JSON output with hazard analysis features
- Console/terminal output showing structured detection summaries with hazard features

## Key Notes

1. **Final Hazard Decision** is always "unknown" - this is intentional and indicates that hazard scoring is not yet implemented
2. **HSV Features** are measured from the actual image pixels within each detection box
3. **Intensity Features** are normalized brightness statistics (0-1 range)
4. **Region Features** include geometric properties and relative size to image
5. All values are **features only** - not yet used in any classification decision
6. Terminal output is human-readable with all metrics displayed for each detection
7. JSON output is fully backward compatible - existing fields unchanged, hazard_analysis is new optional field
