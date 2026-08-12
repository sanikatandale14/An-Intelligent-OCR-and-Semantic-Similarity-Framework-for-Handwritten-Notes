"""Image Quality Analyzer.

Phase 1 - Step 1: evaluates the quality of an uploaded handwritten image
BEFORE preprocessing. This module only ANALYZES the image and produces
metrics. It does NOT preprocess and does NOT run OCR.
"""

from .analyzer import analyze_image, build_report, save_report
from .config import REPORT_PATH
from .metrics import (
    brightness,
    contrast,
    estimate_noise,
    skew_angle,
    variance_of_laplacian,
)

__all__ = [
    "analyze_image",
    "build_report",
    "save_report",
    "REPORT_PATH",
    "variance_of_laplacian",
    "estimate_noise",
    "contrast",
    "brightness",
    "skew_angle",
]
