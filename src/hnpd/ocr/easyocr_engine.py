"""EasyOCR engine wrapper.

Runs the neural OCR engine on an image and reports the extracted text, the
mean word confidence and the processing time.

``easyocr`` (and its torch dependency) is imported lazily so that loading the
OCR module does not slow down the rest of the application.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from . import config

__all__ = ["run_easyocr_ocr", "easyocr_engine", "get_reader"]

ENGINE_NAME = "easyocr"

_reader = None


def get_reader():
    """Return a lazily-initialised, cached EasyOCR reader."""
    global _reader
    if _reader is None:
        import easyocr

        _reader = easyocr.Reader(
            config.EASYOCR_LANGS,
            gpu=config.EASYOCR_GPU,
            verbose=False,
        )
    return _reader


def _to_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def run_easyocr_ocr(
    image: np.ndarray,
    langs: list | None = None,
    gpu: bool | None = None,
) -> dict:
    """Run EasyOCR on a BGR or grayscale image.

    Returns ``{"engine", "text", "confidence", "processing_time", "word_count"}``.
    ``confidence`` is the mean per-word confidence (0-1) or ``None`` when
    EasyOCR found no words.
    """
    reader = get_reader()
    rgb = _to_rgb(image)

    start = time.perf_counter()
    results = reader.readtext(rgb)
    elapsed = time.perf_counter() - start

    text = "\n".join(result[1] for result in results)
    confidence = (
        round(float(np.mean([result[2] for result in results])), 4)
        if results
        else None
    )

    return {
        "engine": ENGINE_NAME,
        "text": text,
        "confidence": confidence,
        "processing_time": round(elapsed, 3),
        "word_count": len(results),
    }


def easyocr_engine(image: np.ndarray) -> dict:
    """Runs EasyOCR with the configured languages and device."""
    return run_easyocr_ocr(image)
