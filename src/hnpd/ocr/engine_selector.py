"""OCR engine selector.

Chooses the best OCR engine for a given image based on its overall quality
grade computed by the Image Quality Analyzer (Phase 1 - Step 1):

- GOOD / EXCELLENT  -> Tesseract (fast classical OCR)
- FAIR / POOR       -> EasyOCR  (robust neural OCR)

Every selection is returned with a human-readable reason so the UI can
explain why a particular engine was chosen.
"""

from __future__ import annotations

from ..quality.score import compute_quality_score
from . import config

__all__ = ["EngineSelector", "select_engine"]

_REASON_TEMPLATES = {
    "tesseract": (
        "Image quality grade is {grade} (score {score:.1f}), which is high "
        "enough for the fast classical engine. Tesseract is selected."
    ),
    "easyocr": (
        "Image quality grade is {grade} (score {score:.1f}), below the GOOD "
        "threshold, and {severe} metric(s) are severely degraded. The robust "
        "neural engine EasyOCR is selected."
    ),
}


class EngineSelector:
    """Selects an OCR engine from the Step-1 quality metrics."""

    def __init__(self, tesseract_grades: set | None = None):
        self.tesseract_grades = (
            tesseract_grades if tesseract_grades is not None else config.TESSERACT_GRADES
        )

    def select(self, metrics: dict) -> dict:
        """Choose the OCR engine and explain why.

        Returns ``{"engine", "grade", "score", "reason", "quality"}``.
        """
        quality = compute_quality_score(metrics)
        grade = quality["grade"]

        if grade in self.tesseract_grades:
            engine = "tesseract"
        else:
            engine = "easyocr"

        severe = quality["severity_cap"]["metrics"]
        reason = _REASON_TEMPLATES[engine].format(
            grade=grade,
            score=quality["score"],
            severe=len(severe),
        )

        return {
            "engine": engine,
            "grade": grade,
            "score": quality["score"],
            "reason": reason,
            "quality": quality,
        }


def select_engine(metrics: dict) -> dict:
    """Convenience wrapper around :class:`EngineSelector`."""
    return EngineSelector().select(metrics)
