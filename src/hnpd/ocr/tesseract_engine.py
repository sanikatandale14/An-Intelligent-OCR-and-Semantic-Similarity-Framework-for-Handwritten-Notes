"""Tesseract OCR engine wrapper.

Runs the classical Tesseract engine on an image via ``pytesseract`` and
reports the extracted text, the mean word confidence and the processing time.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from . import config

__all__ = ["run_tesseract_ocr", "tesseract_engine", "_select_best_result"]

ENGINE_NAME = "tesseract"


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _normalize_gray(image: np.ndarray) -> np.ndarray:
    gray = _to_gray(image).astype(np.uint8)
    return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _build_candidate_images(image: np.ndarray) -> list[np.ndarray]:
    """Create a small set of OCR-friendly variants from one image."""
    gray = _normalize_gray(image)
    candidates = [gray]

    if gray.size:
        resized = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        candidates.append(resized)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        candidates.append(clahe.apply(gray))

        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        candidates.append(binary)

    return candidates


def _data_to_text(data: dict) -> str:
    """Reconstruct line-structured text from a Tesseract ``image_to_data`` dict.

    Words are grouped by (block, paragraph, line) and joined with newlines so
    the line structure of the document is preserved.
    """
    lines: dict = {}
    for index, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (
            data["block_num"][index],
            data["par_num"][index],
            data["line_num"][index],
        )
        lines.setdefault(key, []).append(word)

    return "\n".join(" ".join(lines[key]) for key in sorted(lines))


def _result_score(result: dict) -> tuple:
    word_count = int(result.get("word_count", 0) or 0)
    confidence = float(result.get("confidence", -1.0) or -1.0)
    text_length = len(str(result.get("text", "")))
    return (word_count, confidence, text_length)


def _select_best_result(results: list[dict]) -> dict:
    """Choose the most informative OCR result from multiple candidates."""
    if not results:
        return {}
    return max(results, key=_result_score)


def run_tesseract_ocr(
    image: np.ndarray,
    lang: str | None = None,
    config_str: str | None = None,
) -> dict:
    """Run Tesseract OCR on a BGR or grayscale image.

    Returns ``{"engine", "text", "confidence", "processing_time", "word_count"}``.
    ``confidence`` is the mean per-word confidence (0-100) or ``None`` when
    Tesseract found no words.
    """
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD

    lang = lang or config.TESSERACT_LANG
    config_str = config_str if config_str is not None else config.TESSERACT_CONFIG

    results: list[dict] = []
    last_error: str | None = None
    for candidate_image in _build_candidate_images(image):
        start = time.perf_counter()
        try:
            data = pytesseract.image_to_data(
                candidate_image,
                lang=lang,
                config=config_str,
                output_type=pytesseract.Output.DICT,
            )
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            continue
        elapsed = time.perf_counter() - start

        text = _data_to_text(data)
        confidences = [
            float(conf)
            for conf in data["conf"]
            if str(conf).strip() not in ("", "-1")
        ]
        confidence = round(float(np.mean(confidences)), 2) if confidences else None
        results.append(
            {
                "engine": ENGINE_NAME,
                "text": text,
                "confidence": confidence,
                "processing_time": round(elapsed, 3),
                "word_count": len([w for w in data["text"] if w.strip()]),
            }
        )

    if not results:
        return {
            "engine": ENGINE_NAME,
            "text": "",
            "confidence": None,
            "processing_time": 0.0,
            "word_count": 0,
            "error": last_error or "Tesseract could not process the image.",
        }

    best = _select_best_result(results)
    best.setdefault("error", None)
    return best


def tesseract_engine(image: np.ndarray) -> dict:
    """Runs Tesseract OCR with the configured language and flags."""
    return run_tesseract_ocr(image)
