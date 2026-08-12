"""Configuration for the Image Quality Analyzer.

Central place for paths and quality thresholds/interpretation ranges.
Values below are sensible defaults and can be tuned.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Project root = <project>/src/hnpd/quality/config.py -> 3 levels up
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Directory the quality report is written into
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "quality"

# Full path of the quality report
REPORT_PATH = OUTPUT_DIR / "quality_report.json"

# Dataset metadata and image root (used only for convenience in the UI)
DATASET_ROOT = PROJECT_ROOT / "HANDWRITTEN FORM DATASET"
DEFAULT_DATASET_JSON = DATASET_ROOT / "iam_dataset.json"

# Image formats the analyzer can read
SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

# ---------------------------------------------------------------------------
# Metric interpretation ranges
#
# Each metric is labelled based on its value. A list of (label, lower, upper)
# tuples; the FIRST matching interval wins. `None` means an open bound.
# ---------------------------------------------------------------------------

# Blur score = variance of the Laplacian (higher => sharper).
# Calibrated on 2480px handwritten scans: clean pages ~180-780, blurred ~1.
BLUR_RANGES = [
    ("Sharp", 500.0, None),
    ("Adequate", 150.0, 500.0),
    ("Soft", 30.0, 150.0),
    ("Blurry", None, 30.0),
]

# Noise level = estimated Gaussian noise sigma (Immerkær). Lower is cleaner.
# Calibrated: clean scans ~1-4, noisy scans >=15.
NOISE_RANGES = [
    ("Low", None, 10.0),
    ("Moderate", 10.0, 15.0),
    ("High", 15.0, None),
]

# Contrast = standard deviation of grayscale intensity (0-255 scale).
# White-background handwriting pages land around ~20-30.
CONTRAST_RANGES = [
    ("High", 60.0, None),
    ("Moderate", 20.0, 60.0),
    ("Low", None, 20.0),
]

# Brightness = mean grayscale intensity (0-255 scale).
# Clean scans on white paper sit around ~240.
BRIGHTNESS_RANGES = [
    ("Overexposed", 250.0, None),
    ("Normal", 40.0, 250.0),
    ("Too Dark", None, 40.0),
]

# Skew angle in degrees (|angle| <= 0 means perfectly straight)
SKEW_RANGES = [
    ("Negligible", None, 1.0),
    ("Mild", 1.0, 5.0),
    ("Significant", 5.0, None),
]

METRIC_RANGES = {
    "blur_score": BLUR_RANGES,
    "noise_level": NOISE_RANGES,
    "contrast": CONTRAST_RANGES,
    "brightness": BRIGHTNESS_RANGES,
    "skew_angle": SKEW_RANGES,
}
