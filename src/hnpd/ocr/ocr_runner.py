"""Intelligent Adaptive OCR orchestration (Phase 1 - Step 3).

Runs the full adaptive OCR pipeline:

1. Quality analysis  (Phase 1 - Step 1) - unless metrics are supplied
2. Adaptive preprocessing (Phase 1 - Step 2) - optional
3. Engine selection (Tesseract vs EasyOCR) from the quality grade
4. OCR execution with timing + confidence
5. Report written to ``outputs/ocr/ocr_report.json`` and every execution
   appended to the OCR log ``outputs/ocr/ocr_log.jsonl``
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..preprocessing.preprocessor import run_preprocessing
from ..quality.analyzer import analyze_image, load_image
from . import config
from .easyocr_engine import easyocr_engine
from .engine_selector import select_engine
from .tesseract_engine import tesseract_engine

__all__ = ["OCRRunner", "run_ocr", "append_log"]

_ENGINE_RUNNERS = {
    "tesseract": tesseract_engine,
    "easyocr": easyocr_engine,
}


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


class OCRRunner:
    """Executes the adaptive OCR pipeline for a single image."""

    def __init__(self, engine_runners=None, selector=None):
        self.engine_runners = (
            engine_runners if engine_runners is not None else _ENGINE_RUNNERS
        )
        self.selector = selector if selector is not None else select_engine

    def process(
        self,
        image: np.ndarray,
        metrics: dict | None = None,
        optimize: bool = True,
    ) -> dict:
        """Select an engine, run OCR and return the assembled report.

        ``optimize`` runs the adaptive preprocessing pipeline first so that
        OCR receives the best possible image.
        """
        source = {
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "channels": int(image.shape[2]) if image.ndim == 3 else 1,
        }

        if metrics is None:
            quality_report = analyze_image(image)
            metrics = dict(quality_report["metrics"])

        preprocessing_block = None
        ocr_image = image
        if optimize:
            preprocessing_report = run_preprocessing(image, metrics)
            ocr_image = preprocessing_report["_optimized_image"]
            preprocessing_block = {
                "applied": bool(preprocessing_report["applied_operations"]),
                "detected_problems": preprocessing_report["detected_problems"],
                "operations": [
                    {
                        "operation": op["operation"],
                        "problem": op["problem"],
                    }
                    for op in preprocessing_report["applied_operations"]
                ],
            }

        selection = self.selector(metrics)
        runner = self.engine_runners[selection["engine"]]
        result = runner(ocr_image)

        if result.get("engine") == "tesseract" and (
            not str(result.get("text", "")).strip()
            or int(result.get("word_count", 0) or 0) < 3
        ):
            fallback_result = easyocr_engine(ocr_image)
            if int(fallback_result.get("word_count", 0) or 0) > int(result.get("word_count", 0) or 0):
                result = {
                    **fallback_result,
                    "fallback_used": True,
                }
                selection["engine"] = "easyocr"
                selection["reason"] = (
                    "The selected Tesseract pass produced little usable text, so "
                    "EasyOCR was used as a fallback."
                )

        report = {
            "phase": "Phase 1 - Step 3",
            "module": "Intelligent Adaptive OCR",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_image": source,
            "quality": {
                "score": selection["score"],
                "grade": selection["grade"],
                "severe_metrics": selection["quality"]["severity_cap"]["metrics"],
            },
            "engine_selection": {
                "selected_engine": selection["engine"],
                "criteria": f"Quality grade is {selection['grade']}",
                "reason": selection["reason"],
            },
            "preprocessing": preprocessing_block,
            "ocr": {
                "engine": result["engine"],
                "processing_time": result["processing_time"],
                "confidence": result["confidence"],
                "confidence_scale": "0-100" if result["engine"] == "tesseract" else "0-1",
                "word_count": result["word_count"],
                "language": (
                    config.TESSERACT_LANG
                    if result["engine"] == "tesseract"
                    else ",".join(config.EASYOCR_LANGS)
                ),
                "text": result["text"],
            },
            "report_path": str(config.REPORT_PATH),
            "log_path": str(config.LOG_PATH),
        }
        report["_ocr_image"] = ocr_image
        return report

    def save(self, report: dict) -> str:
        """Write the report and append the execution log line."""
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        serializable = dict(report)
        serializable.pop("_ocr_image", None)
        with open(config.REPORT_PATH, "w", encoding="utf-8") as handle:
            json.dump(serializable, handle, indent=2, ensure_ascii=False)
        append_log(report)
        return str(config.REPORT_PATH)


def append_log(report: dict) -> None:
    """Append one JSON line per OCR execution to the log file."""
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_entry = {
        "timestamp": report["generated_at"],
        "quality_grade": report["quality"]["grade"],
        "quality_score": report["quality"]["score"],
        "selected_engine": report["engine_selection"]["selected_engine"],
        "confidence": report["ocr"]["confidence"],
        "processing_time_seconds": report["ocr"]["processing_time"],
        "word_count": report["ocr"]["word_count"],
        "preprocessing_applied": bool(report["preprocessing"]["applied"]),
        "text_length": len(report["ocr"]["text"]),
    }
    with open(config.LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


def run_ocr(
    image_source,
    metrics: dict | None = None,
    optimize: bool = True,
) -> dict:
    """Run the full adaptive OCR pipeline.

    Accepts a file path or an in-memory BGR image. Returns the report dict;
    the image OCR ran on is attached under the key ``"_ocr_image"`` for the
    UI. The report is saved to ``outputs/ocr/ocr_report.json`` and each
    execution is appended to ``outputs/ocr/ocr_log.jsonl``.
    """
    image, source_path = load_image(image_source)

    runner = OCRRunner()
    report = runner.process(image, metrics, optimize=optimize)

    report["source_image"]["filename"] = (
        Path(source_path).name if source_path else "uploaded_image"
    )
    report["source_image"]["source"] = (
        str(source_path) if source_path else "in-memory (upload)"
    )

    report_path = runner.save(report)
    report["report_path"] = report_path
    return report
