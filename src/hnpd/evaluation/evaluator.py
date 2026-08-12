"""OCR Accuracy Evaluation orchestration (Phase 1 - Step 4).

Evaluates the Intelligent Adaptive OCR system against the IAM handwritten
dataset that ships with the project:

1. Samples ``sample_size`` records from ``iam_dataset.json`` (seeded for
   reproducibility).
2. Runs the full adaptive OCR pipeline (quality analysis -> adaptive
   preprocessing -> engine selection -> OCR) on every sample image.
3. Compares the OCR output with the provided transcription using CER/WER
   and derives Character/Word accuracy + the average OCR confidence.
4. Writes ``outputs/evaluation/evaluation.csv`` and
   ``outputs/evaluation/summary_report.json``.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ..ocr.ocr_runner import OCRRunner
from ..quality import config as quality_config
from ..quality.analyzer import build_report, load_image
from ..quality.score import compute_quality_score
from . import config
from .metrics import compute_metrics

__all__ = ["OCREvaluator", "run_evaluation"]

_CSV_COLUMNS = [
    "image",
    "engine",
    "quality_grade",
    "quality_score",
    "ocr_confidence_pct",
    "processing_time_seconds",
    "reference_words",
    "hypothesis_words",
    "wer",
    "word_accuracy",
    "cer",
    "char_accuracy",
    "reference_chars",
    "ocr_chars",
]


def _normalized_confidence(confidence, engine: str) -> float | None:
    """Convert engine confidence to a 0-100 percentage for aggregation."""
    if confidence is None:
        return None
    value = float(confidence)
    if engine == "easyocr":
        return round(value * 100.0, 2)
    return round(value, 2)


class OCREvaluator:
    """Runs the OCR pipeline over dataset samples and computes accuracy."""

    def __init__(self, runner: OCRRunner | None = None):
        self.runner = runner if runner is not None else OCRRunner()

    def _evaluate_image(self, image_path: Path) -> dict:
        """Run the adaptive OCR pipeline on one image and return its row."""
        image, _ = load_image(image_path)

        quality_report = build_report(image)
        metrics = dict(quality_report["metrics"])
        quality = compute_quality_score(metrics)

        report = self.runner.process(image, metrics, optimize=True)
        ocr = report["ocr"]

        confidence_pct = _normalized_confidence(ocr["confidence"], ocr["engine"])

        return {
            "image": str(image_path),
            "engine": ocr["engine"],
            "quality_grade": quality["grade"],
            "quality_score": round(float(quality["score"]), 2),
            "ocr_confidence_pct": confidence_pct,
            "processing_time_seconds": round(float(ocr["processing_time"]), 4),
            "ocr_text": ocr["text"] or "",
            "hypothesis_words": int(ocr["word_count"]),
        }

    def evaluate(
        self,
        sample_size: int | None = None,
        seed: int = config.DEFAULT_SEED,
    ) -> dict:
        """Evaluate the OCR system over a (sampled) subset of the dataset."""
        records = self._load_records()
        sample = self._sample_records(records, sample_size, seed)

        per_sample: list[dict] = []
        for record in sample:
            row = self._evaluate_image(
                quality_config.DATASET_ROOT / record["image"]
            )
            row["image"] = record["image"]
            row["ground_truth"] = record["text"]

            metrics_row = compute_metrics(record["text"], row["ocr_text"])
            row.update(
                {
                    "reference_words": metrics_row["reference_words"],
                    "wer": metrics_row["wer"],
                    "word_accuracy": metrics_row["word_accuracy"],
                    "cer": metrics_row["cer"],
                    "char_accuracy": metrics_row["character_accuracy"],
                    "reference_chars": metrics_row["reference_chars"],
                    "ocr_chars": len(
                        "".join(str(row["ocr_text"]).split())
                    ),
                    "cer_errors": metrics_row["cer_errors"],
                    "wer_errors": metrics_row["wer_errors"],
                }
            )
            per_sample.append(row)

        report = self._build_report(per_sample, records, sample_size, seed)
        self.save(report)
        return report

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_records(self) -> list[dict]:
        if not quality_config.DEFAULT_DATASET_JSON.exists():
            raise FileNotFoundError(
                f"IAM dataset metadata not found: {quality_config.DEFAULT_DATASET_JSON}"
            )
        with open(quality_config.DEFAULT_DATASET_JSON, encoding="utf-8") as handle:
            return json.load(handle)

    def _sample_records(
        self,
        records: list[dict],
        sample_size: int | None,
        seed: int,
    ) -> list[dict]:
        available = [
            rec
            for rec in records
            if (quality_config.DATASET_ROOT / rec["image"]).exists()
        ]
        if not available:
            raise ValueError("No usable dataset records found.")
        if sample_size and 0 < sample_size < len(available):
            return random.Random(seed).sample(available, sample_size)
        return available

    def _build_report(
        self,
        per_sample: list[dict],
        records: list[dict],
        sample_size: int | None,
        seed: int,
    ) -> dict:
        summary = self._aggregate(per_sample)
        return {
            "phase": "Phase 1 - Step 4",
            "module": "OCR Accuracy Evaluation",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "dataset": {
                "json_path": str(quality_config.DEFAULT_DATASET_JSON),
                "total_records": len(records),
                "evaluated_samples": len(per_sample),
                "sample_size": sample_size,
                "seed": seed,
            },
            "summary": summary,
            "per_sample": per_sample,
            "evaluation_csv": str(config.EVALUATION_CSV),
            "summary_report": str(config.SUMMARY_REPORT),
            "charts_dir": str(config.CHARTS_DIR),
        }

    @staticmethod
    def _aggregate(per_sample: list[dict]) -> dict:
        total_ref_chars = sum(row["reference_chars"] for row in per_sample)
        total_ref_words = sum(row["reference_words"] for row in per_sample)
        total_cer_errors = sum(row["cer_errors"] for row in per_sample)
        total_wer_errors = sum(row["wer_errors"] for row in per_sample)

        cer = total_cer_errors / total_ref_chars if total_ref_chars else 0.0
        wer = total_wer_errors / total_ref_words if total_ref_words else 0.0

        confidences = [
            row["ocr_confidence_pct"]
            for row in per_sample
            if row["ocr_confidence_pct"] is not None
        ]
        average_confidence = (
            round(sum(confidences) / len(confidences), 2) if confidences else None
        )

        engines = Counter(row["engine"] for row in per_sample)
        grades = Counter(row["quality_grade"] for row in per_sample)

        mean_cer = sum(row["cer"] for row in per_sample) / len(per_sample)
        mean_wer = sum(row["wer"] for row in per_sample) / len(per_sample)

        return {
            "samples_evaluated": len(per_sample),
            "character_error_rate": round(cer, 6),
            "word_error_rate": round(wer, 6),
            "character_accuracy": round(1.0 - cer, 6),
            "word_accuracy": round(1.0 - wer, 6),
            "average_ocr_confidence": average_confidence,
            "confidence_scale": config.CONFIDENCE_SCALE,
            "mean_per_sample_cer": round(mean_cer, 6),
            "mean_per_sample_wer": round(mean_wer, 6),
            "total_reference_chars": int(total_ref_chars),
            "total_cer_errors": int(total_cer_errors),
            "total_reference_words": int(total_ref_words),
            "total_wer_errors": int(total_wer_errors),
            "engine_distribution": dict(engines),
            "grade_distribution": dict(grades),
        }

    def save(self, report: dict) -> tuple:
        """Write the CSV and the summary report to disk."""
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        with open(config.EVALUATION_CSV, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=_CSV_COLUMNS)
            writer.writeheader()
            for row in report["per_sample"]:
                writer.writerow({column: row.get(column) for column in _CSV_COLUMNS})

        with open(config.SUMMARY_REPORT, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)

        return str(config.EVALUATION_CSV), str(config.SUMMARY_REPORT)


def run_evaluation(
    sample_size: int | None = None,
    seed: int = config.DEFAULT_SEED,
    runner: OCRRunner | None = None,
) -> dict:
    """Run the full OCR evaluation pipeline.

    Accepts an optional ``sample_size`` (``None`` = evaluate every record)
    and a ``seed``. Returns the report dict; also writes
    ``outputs/evaluation/evaluation.csv`` and ``summary_report.json``.
    """
    return OCREvaluator(runner=runner).evaluate(sample_size=sample_size, seed=seed)
