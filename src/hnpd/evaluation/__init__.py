"""OCR Accuracy Evaluation.

Phase 1 - Step 4: compares the Intelligent Adaptive OCR output with the IAM
dataset transcriptions, computes CER/WER + accuracy + average confidence and
writes ``outputs/evaluation/evaluation.csv`` and ``summary_report.json``.
"""

from .charts import generate_charts
from .config import (
    CHARTS_DIR,
    EVALUATION_CSV,
    OUTPUT_DIR,
    SUMMARY_REPORT,
)
from .evaluator import OCREvaluator, run_evaluation
from .metrics import (
    character_error_rate,
    compute_metrics,
    levenshtein,
    normalize_text,
    word_error_rate,
)

__all__ = [
    "run_evaluation",
    "OCREvaluator",
    "generate_charts",
    "compute_metrics",
    "character_error_rate",
    "word_error_rate",
    "levenshtein",
    "normalize_text",
    "OUTPUT_DIR",
    "EVALUATION_CSV",
    "SUMMARY_REPORT",
    "CHARTS_DIR",
]
