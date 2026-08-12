"""Overall image quality score.

Derives a single quality score (0-100) and a grade from the five quality
metrics computed by the Image Quality Analyzer. Each metric is mapped onto a
0-100 sub-score via piecewise-linear interpolation and combined with a
weighted average.

Used by the OCR engine selector (Phase 1 - Step 3).
"""

from __future__ import annotations

import numpy as np

__all__ = ["compute_quality_score", "score_to_grade", "GRADES"]

GRADES = ["POOR", "FAIR", "GOOD", "EXCELLENT"]

# Piecewise-linear breakpoints (metric_value, sub_score) per metric.
# Between breakpoints the sub-score is interpolated linearly.
_BLUR_BREAKPOINTS = [(0.0, 0.0), (30.0, 30.0), (150.0, 60.0), (500.0, 100.0)]
_NOISE_BREAKPOINTS = [
    (0.0, 100.0),
    (10.0, 90.0),
    (15.0, 60.0),
    (30.0, 30.0),
    (60.0, 0.0),
]
_CONTRAST_BREAKPOINTS = [(0.0, 0.0), (10.0, 30.0), (20.0, 60.0), (60.0, 100.0)]
_BRIGHTNESS_BREAKPOINTS = [(0.0, 0.0), (60.0, 100.0), (245.0, 100.0), (255.0, 30.0)]
_SKEW_BREAKPOINTS = [
    (0.0, 100.0),
    (1.0, 95.0),
    (2.0, 80.0),
    (5.0, 50.0),
    (10.0, 20.0),
    (45.0, 0.0),
]

_METRIC_BREAKPOINTS = {
    "blur_score": _BLUR_BREAKPOINTS,
    "noise_level": _NOISE_BREAKPOINTS,
    "contrast": _CONTRAST_BREAKPOINTS,
    "brightness": _BRIGHTNESS_BREAKPOINTS,
    "skew_angle": _SKEW_BREAKPOINTS,
}

# Weights applied to each metric sub-score.
_METRIC_WEIGHTS = {
    "blur_score": 0.25,
    "noise_level": 0.20,
    "contrast": 0.20,
    "brightness": 0.15,
    "skew_angle": 0.20,
}

# Grade boundaries (score, grade), evaluated top-down.
_GRADE_BOUNDARIES = [
    (80.0, "EXCELLENT"),
    (60.0, "GOOD"),
    (40.0, "FAIR"),
]

# Severely degraded ranges. When ANY metric falls inside one of these ranges
# the image is too damaged for fast classical OCR, so the grade is capped at
# FAIR and the adaptive OCR engine selector (Phase 1 - Step 3) routes the
# image to the robust neural engine (EasyOCR). Lower bound = max value,
# upper bound = min value; `None` means an open bound.
_SEVERE_RANGES = {
    "blur_score": (30.0, None),    # below 30 => Blurry
    "noise_level": (None, 15.0),   # above 15 => High noise
    "contrast": (10.0, None),      # below 10 => very low contrast
    "brightness": (40.0, None),    # below 40 => Too Dark
    "skew_angle": (None, 5.0),     # above 5  => Significant skew
}


def _interpolate(value: float, breakpoints: list) -> float:
    """Piecewise-linear interpolation of ``value`` over ``breakpoints``."""
    x0, y0 = breakpoints[0]
    if value <= x0:
        return y0
    for x1, y1 in breakpoints[1:]:
        if value <= x1:
            if x1 == x0:
                return y1
            return y0 + (y1 - y0) * (value - x0) / (x1 - x0)
        x0, y0 = x1, y1
    return y0


def _severe_metrics(metrics: dict) -> list:
    """Return metric names that are severely degraded."""
    severe: list = []
    for name, (lower, upper) in _SEVERE_RANGES.items():
        value = abs(float(metrics[name]))
        if lower is not None and value < lower:
            severe.append(name)
        elif upper is not None and value > upper:
            severe.append(name)
    return severe


def compute_quality_score(metrics: dict) -> dict:
    """Compute the overall quality score and per-metric breakdown.

    Returns ``{"score": 0-100, "grade": str, "breakdown": {metric: score}}``.
    When any metric is severely degraded, the grade is capped at FAIR so the
    OCR engine selector routes the image to EasyOCR.
    """
    breakdown: dict = {}
    for metric, weight in _METRIC_WEIGHTS.items():
        value = float(metrics[metric])
        breakdown[metric] = {
            "value": round(value, 4),
            "sub_score": round(_interpolate(abs(value), _METRIC_BREAKPOINTS[metric]), 2),
            "weight": weight,
        }

    score = float(
        np.sum([b["sub_score"] * b["weight"] for b in breakdown.values()])
    )
    grade = score_to_grade(score)

    severe = _severe_metrics(metrics)
    severity_cap = {
        "applied": len(severe) > 0,
        "metrics": severe,
    }
    if severe:
        grade = "FAIR"

    return {
        "score": round(score, 2),
        "grade": grade,
        "breakdown": breakdown,
        "severity_cap": severity_cap,
    }


def score_to_grade(score: float) -> str:
    """Map a 0-100 score to POOR/FAIR/GOOD/EXCELLENT."""
    for boundary, grade in _GRADE_BOUNDARIES:
        if score >= boundary:
            return grade
    return GRADES[0]
