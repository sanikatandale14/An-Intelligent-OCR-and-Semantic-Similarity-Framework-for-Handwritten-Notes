"""Configuration for the OCR Accuracy Evaluation (Phase 1 - Step 4).

Central place for the evaluation output paths and the evaluation defaults
used to compare OCR output against the IAM dataset transcriptions.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Project root = <project>/src/hnpd/evaluation/config.py -> 3 levels up
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Directory evaluation outputs are written into
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evaluation"

# Per-sample evaluation results (CSV)
EVALUATION_CSV = OUTPUT_DIR / "evaluation.csv"

# Aggregate + per-sample evaluation results (JSON)
SUMMARY_REPORT = OUTPUT_DIR / "summary_report.json"

# Directory the evaluation charts are written into
CHARTS_DIR = OUTPUT_DIR / "charts"

# ---------------------------------------------------------------------------
# Evaluation defaults
# ---------------------------------------------------------------------------

# Number of dataset samples evaluated by default.
DEFAULT_SAMPLE_SIZE = 30

# Random seed used to sample the dataset (deterministic + reproducible).
DEFAULT_SEED = 42

# Engine used for the confidence scale (normalized to 0-100 for aggregation).
# EasyOCR reports 0-1, Tesseract reports 0-100.
CONFIDENCE_SCALE = "0-100 (%)"
