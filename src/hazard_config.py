from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class HazardAnalysisConfig:
    """Thresholds and calibration settings for visual hazard analysis.

    These values are intentionally descriptive and configurable. They are not
    hazard rules by themselves; they simply define how we summarize detection
    regions before any future scoring layer is introduced.
    """

    hsv_high_saturation: float = 0.60
    hsv_high_value: float = 0.75

    brightness_percentile: float = 0.95
    saturation_percentile: float = 0.95
    hue_percentile_lower: float = 0.05
    hue_percentile_upper: float = 0.95

    min_bbox_width: float = 0.0
    min_bbox_height: float = 0.0

    decision_unimplemented_reason: str = (
        "Feature-based hazard classification is not implemented or calibrated yet; "
        "the final decision remains unknown until multi-signal scoring is added."
    )

    metadata: dict[str, object] = field(default_factory=dict)


DEFAULT_HAZARD_ANALYSIS_CONFIG = HazardAnalysisConfig()
