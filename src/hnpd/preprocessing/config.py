"""Configuration for the Adaptive Preprocessing Decision Engine.

Defines the decision thresholds, the operation registry and the pipeline
order used by the preprocessing decision engine.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Project root = <project>/src/hnpd/preprocessing/config.py -> 3 levels up
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Directory preprocessing outputs are written into
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "preprocessing"

# Full path of the preprocessing report
REPORT_PATH = OUTPUT_DIR / "preprocessing_report.json"

# Full path of the final optimized image
OPTIMIZED_IMAGE_PATH = OUTPUT_DIR / "optimized_image.png"

# ---------------------------------------------------------------------------
# Decision thresholds (driven by the Step-1 quality metrics)
# ---------------------------------------------------------------------------

# Median filter is applied when the estimated noise sigma exceeds this.
# Calibrated: clean scans ~1-4, gaussian sigma>=20 or 5%+ salt-pepper >=15.
NOISE_HIGH_THRESHOLD = 15.0

# CLAHE is applied when the grayscale contrast (std) drops below this.
CONTRAST_LOW_THRESHOLD = 20.0

# Sharpening is applied when the blur score (variance of Laplacian) indicates
# a MILD blur: below this value but still above a severe-blur cutoff.
BLUR_MILD_MAX = 150.0
BLUR_SEVERE_MIN = 30.0

# Deskew is applied when |skew_angle| exceeds this value (degrees).
SKEW_MAX = 2.0

# Brightness enhancement is applied when mean brightness is very low.
BRIGHTNESS_LOW_THRESHOLD = 60.0

# ---------------------------------------------------------------------------
# Preprocessing operation parameters
# ---------------------------------------------------------------------------

MEDIAN_FILTER_KSIZE = 5

CLAHE_CLIP_LIMIT = 2.0
CLAHE_GRID_SIZE = (8, 8)

SHARPEN_SIGMA = 1.0
SHARPEN_STRENGTH = 1.5

DESKEW_BORDER_VALUE = 255

BRIGHTNESS_GAMMA = 0.65

# ---------------------------------------------------------------------------
# Decision rules
#
# Each rule links a detected problem to a preprocessing operation. The
# engine evaluates the quality metrics against the thresholds above.
# ---------------------------------------------------------------------------

DECISION_RULES = {
    "median_filter": {
        "problem": "High Noise",
        "metric": "noise_level",
        "condition": lambda v: v > NOISE_HIGH_THRESHOLD,
        "format_kwargs": {"threshold": NOISE_HIGH_THRESHOLD},
        "reason_applied": (
            "Noise level is high (sigma = {value:.1f} > {threshold:.0f}), so a "
            "median filter is applied to suppress image noise."
        ),
        "reason_skipped": (
            "Noise level is not high (sigma = {value:.1f} <= {threshold:.0f}), "
            "so no median filter is required."
        ),
    },
    "clahe": {
        "problem": "Low Contrast",
        "metric": "contrast",
        "condition": lambda v: v < CONTRAST_LOW_THRESHOLD,
        "format_kwargs": {"threshold": CONTRAST_LOW_THRESHOLD},
        "reason_applied": (
            "Contrast is low (std = {value:.1f} < {threshold:.0f}), so CLAHE is "
            "applied to enhance local contrast."
        ),
        "reason_skipped": (
            "Contrast is not low (std = {value:.1f} >= {threshold:.0f}), so "
            "CLAHE is not required."
        ),
    },
    "sharpen": {
        "problem": "Mild Blur",
        "metric": "blur_score",
        "condition": lambda v: BLUR_SEVERE_MIN <= v < BLUR_MILD_MAX,
        "format_kwargs": {"low": BLUR_SEVERE_MIN, "high": BLUR_MILD_MAX},
        "reason_applied": (
            "Blur is mild (blur score = {value:.1f} in [{low:.0f}, {high:.0f})), "
            "so sharpening is applied to recover edge detail."
        ),
        "reason_skipped": (
            "Blur is not mild (blur score = {value:.1f} outside [{low:.0f}, "
            "{high:.0f})), so no sharpening is required."
        ),
    },
    "deskew": {
        "problem": "Skewed Document",
        "metric": "skew_angle",
        "condition": lambda v: abs(v) > SKEW_MAX,
        "format_kwargs": {"threshold": SKEW_MAX},
        "reason_applied": (
            "Document is skewed (|skew angle| = {abs_value:.2f} deg > "
            "{threshold:.0f} deg), so the image is deskewed."
        ),
        "reason_skipped": (
            "Document is not skewed (|skew angle| = {abs_value:.2f} deg <= "
            "{threshold:.0f} deg), so no deskewing is required."
        ),
    },
    "brightness_enhance": {
        "problem": "Very Low Brightness",
        "metric": "brightness",
        "condition": lambda v: v < BRIGHTNESS_LOW_THRESHOLD,
        "format_kwargs": {"threshold": BRIGHTNESS_LOW_THRESHOLD},
        "reason_applied": (
            "Brightness is very low (mean = {value:.1f} < {threshold:.0f}), so "
            "brightness enhancement is applied."
        ),
        "reason_skipped": (
            "Brightness is not very low (mean = {value:.1f} >= {threshold:.0f}), "
            "so no brightness enhancement is required."
        ),
    },
}

# ---------------------------------------------------------------------------
# Pipeline order: the order in which applied operations are executed.
# Denoising and deskewing happen first, followed by contrast enhancement,
# sharpening and finally brightness correction.
# ---------------------------------------------------------------------------

PIPELINE_ORDER = [
    "median_filter",
    "deskew",
    "clahe",
    "sharpen",
    "brightness_enhance",
]
