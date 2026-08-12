"""Adaptive Preprocessing Decision Engine.

Phase 1 - Step 2: analyzes the quality metrics produced by the Image Quality
Analyzer (Phase 1 - Step 1) and decides which preprocessing operations are
required. Operations are applied ONLY when the corresponding problem is
detected; otherwise they are skipped.
"""

from .preprocessor import Preprocessor, run_preprocessing
from .decision_engine import DecisionEngine, decide_operations
from .operations import (
    apply_brightness_enhancement,
    apply_clahe,
    apply_deskew,
    apply_median_filter,
    apply_sharpening,
)

__all__ = [
    "Preprocessor",
    "run_preprocessing",
    "DecisionEngine",
    "decide_operations",
    "apply_median_filter",
    "apply_clahe",
    "apply_sharpening",
    "apply_deskew",
    "apply_brightness_enhancement",
]
