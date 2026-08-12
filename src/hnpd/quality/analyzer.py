"""Image Quality Analyzer orchestration.

Loads an image, computes the five quality metrics and writes the report to
``outputs/quality/quality_report.json``.

This module ONLY analyzes image quality. It performs no preprocessing
(denoising, binarization, deskewing, enhancement, ...) and no OCR.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import config
from .metrics import (
    brightness,
    contrast,
    estimate_noise,
    skew_angle,
    variance_of_laplacian,
)

__all__ = ["load_image", "analyze_image", "build_report", "save_report"]

_METRIC_FUNCS = {
    "blur_score": variance_of_laplacian,
    "noise_level": estimate_noise,
    "contrast": contrast,
    "brightness": brightness,
    "skew_angle": skew_angle,
}


def load_image(image_source):
    """Load an image from a file path or from a BGR ``numpy.ndarray``.

    Returns ``(image, source_path)`` where ``source_path`` is a
    ``pathlib.Path`` or ``None`` for in-memory images.
    """
    if isinstance(image_source, np.ndarray):
        return image_source, None

    path = Path(image_source)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.suffix.lower() not in config.SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported image format '{path.suffix}'. "
            f"Supported: {sorted(config.SUPPORTED_FORMATS)}"
        )
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode image: {path}")
    return image, path


def _interpret(metric_name: str, value: float) -> str:
    """Label a metric value using the threshold ranges from config."""
    for label, lower, upper in config.METRIC_RANGES[metric_name]:
        if lower is None and upper is None:
            return label
        if lower is None:
            if value <= upper:
                return label
        elif upper is None:
            if value >= lower:
                return label
        elif lower <= value <= upper:
            return label
    return "Unknown"


def _round_metrics(metrics: dict) -> dict:
    return {name: round(value, 4) for name, value in metrics.items()}


def build_report(image: np.ndarray, source_path=None) -> dict:
    """Compute all quality metrics and assemble the report dictionary."""
    if image.ndim == 2:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    metrics = {name: func(gray) for name, func in _METRIC_FUNCS.items()}

    filename = Path(source_path).name if source_path else "uploaded_image"
    source = str(source_path) if source_path else "in-memory (upload)"

    return {
        "phase": "Phase 1 - Step 1",
        "module": "Image Quality Analyzer",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "image": {
            "filename": filename,
            "source": source,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "channels": int(image.shape[2]) if image.ndim == 3 else 1,
        },
        "metrics": _round_metrics(metrics),
        "interpretation": {
            name: _interpret(name, metrics[name]) for name in metrics
        },
    }


def save_report(report: dict, output_path=None) -> str:
    """Write the report to ``outputs/quality/quality_report.json``."""
    path = Path(output_path) if output_path else config.REPORT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    return str(path)


def analyze_image(image_source, output_path=None) -> dict:
    """Run the full analysis pipeline.

    Accepts a file path or an in-memory BGR image. Returns the report and
    saves it to ``output_path`` (default: ``outputs/quality/quality_report.json``).
    """
    image, source_path = load_image(image_source)
    report = build_report(image, source_path)
    save_report(report, output_path)
    return report
