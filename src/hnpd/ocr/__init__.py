"""Intelligent Adaptive OCR engine.

Phase 1 - Step 3: automatically selects the best OCR engine for a handwritten
image based on its quality grade, runs the selected engine (Tesseract or
EasyOCR) and logs every execution.

Heavy engines (Tesseract, EasyOCR/torch) are imported lazily so that loading
this package does not slow down the rest of the application.
"""

from .config import LOG_PATH, REPORT_PATH
from .engine_selector import EngineSelector, select_engine
from .ocr_runner import OCRRunner, append_log, run_ocr

__all__ = [
    "run_ocr",
    "OCRRunner",
    "EngineSelector",
    "select_engine",
    "append_log",
    "REPORT_PATH",
    "LOG_PATH",
]
