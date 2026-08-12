"""Preprocessing orchestration.

Runs the quality analysis (Phase 1 - Step 1), feeds the metrics into the
adaptive decision engine (Phase 1 - Step 2), applies only the selected
preprocessing operations and saves
``outputs/preprocessing/preprocessing_report.json``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

import cv2
import numpy as np

from ..quality.analyzer import analyze_image, load_image
from . import config
from .decision_engine import decide_operations
from .operations import (
    apply_brightness_enhancement,
    apply_clahe,
    apply_deskew,
    apply_median_filter,
    apply_sharpening,
)

__all__ = ["Preprocessor", "run_preprocessing"]

_OPERATION_FUNCS = {
    "median_filter": lambda img, m: apply_median_filter(img),
    "clahe": lambda img, m: apply_clahe(img),
    "sharpen": lambda img, m: apply_sharpening(img),
    "deskew": lambda img, m: apply_deskew(img, angle=float(m["skew_angle"])),
    "brightness_enhance": lambda img, m: apply_brightness_enhancement(img),
}


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


class Preprocessor:
    """Adaptive preprocessing decision engine + pipeline executor."""

    def __init__(self, decision=None, operation_funcs=None):
        self.decision = decision if decision is not None else decide_operations
        self.operation_funcs = (
            operation_funcs if operation_funcs is not None else _OPERATION_FUNCS
        )

    def process(self, image: np.ndarray, metrics: dict) -> tuple:
        """Evaluate the metrics, apply the decided operations and report.

        Returns ``(report, optimized_image)``.
        """
        decision = self.decision(metrics)

        optimized = image.copy()
        applied_records: list[dict] = []

        for operation in config.PIPELINE_ORDER:
            applied = next(
                (
                    d
                    for d in decision["applied_operations"]
                    if d["operation"] == operation
                ),
                None,
            )
            if applied is None:
                continue
            optimized = self.operation_funcs[operation](optimized, metrics)
            applied_records.append(
                {
                    "operation": operation,
                    "problem": applied["problem"],
                    "reason": applied["reason"],
                }
            )

        report = {
            "phase": "Phase 1 - Step 2",
            "module": "Adaptive Preprocessing Decision Engine",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "quality_metrics": {k: _round(v) for k, v in metrics.items()},
            "preprocessing_required": decision["preprocessing_required"],
            "detected_problems": decision["detected_problems"],
            "applied_operations": applied_records,
            "skipped_operations": [
                {
                    "operation": d["operation"],
                    "problem": d["problem"],
                    "reason": d["reason"],
                }
                for d in decision["skipped_operations"]
            ],
            "optimized_image": {
                "width": int(optimized.shape[1]),
                "height": int(optimized.shape[0]),
                "channels": int(optimized.shape[2]) if optimized.ndim == 3 else 1,
            },
            "report_path": str(config.REPORT_PATH),
        }
        return report, optimized

    def save(self, report: dict, image: np.ndarray) -> tuple:
        """Save the optimized image and the report to disk.

        Returns ``(image_path, report_path)``.
        """
        config.OPTIMIZED_IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(config.OPTIMIZED_IMAGE_PATH), image)
        with open(config.REPORT_PATH, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        return str(config.OPTIMIZED_IMAGE_PATH), str(config.REPORT_PATH)


def run_preprocessing(image_source, metrics: dict | None = None) -> dict:
    """Run the full preprocessing pipeline.

    Accepts a file path or an in-memory BGR image. When ``metrics`` is
    ``None``, the quality analyzer (Phase 1 - Step 1) is run first to obtain
    them. The optimized image and the report are saved to
    ``outputs/preprocessing/``.

    Returns the report dict. The optimized image is attached under the key
    ``"_optimized_image"`` for the UI.
    """
    image, source_path = load_image(image_source)

    if metrics is None:
        quality_report = analyze_image(image)
        metrics = cast(dict, quality_report["metrics"])
    assert metrics is not None

    processor = Preprocessor()
    report, optimized = processor.process(image, metrics)

    report["source_image"] = {
        "filename": Path(source_path).name if source_path else "uploaded_image",
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "channels": int(image.shape[2]) if image.ndim == 3 else 1,
    }

    image_path, report_path = processor.save(report, optimized)
    report["optimized_image"]["path"] = image_path
    report["report_path"] = report_path
    report["_optimized_image"] = optimized
    return report
