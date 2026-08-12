"""Configuration for the Intelligent Adaptive OCR engine (Phase 1 - Step 3).

Central place for the OCR output paths, the Tesseract binary location and the
engine-selection thresholds used to pick between Tesseract and EasyOCR.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Project root = <project>/src/hnpd/ocr/config.py -> 3 levels up
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Directory OCR outputs are written into
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ocr"

# Full path of the OCR report
REPORT_PATH = OUTPUT_DIR / "ocr_report.json"

# Append-only log; one JSON line per OCR execution
LOG_PATH = OUTPUT_DIR / "ocr_log.jsonl"

# ---------------------------------------------------------------------------
# Tesseract OCR
# ---------------------------------------------------------------------------

# Absolute path of the Tesseract binary (installed system-wide).
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Tesseract language packs used for recognition.
TESSERACT_LANG = "eng"

# Extra Tesseract config flags (empty = engine defaults).
TESSERACT_CONFIG = ""

# ---------------------------------------------------------------------------
# EasyOCR
# ---------------------------------------------------------------------------

# Recognition languages (EasyOCR codes).
EASYOCR_LANGS = ["en"]

# EasyOCR is CPU-only in this environment (torch CPU build).
EASYOCR_GPU = False

# ---------------------------------------------------------------------------
# Engine selection
# ---------------------------------------------------------------------------

# Grades that route to the fast classical engine (Tesseract). Every other
# grade (FAIR/POOR) routes to the robust neural engine (EasyOCR).
TESSERACT_GRADES = {"GOOD", "EXCELLENT"}
