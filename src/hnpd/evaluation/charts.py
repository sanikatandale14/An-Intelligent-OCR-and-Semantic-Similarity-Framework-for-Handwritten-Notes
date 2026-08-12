"""Chart generation for the OCR evaluation (Phase 1 - Step 4).

Builds the evaluation charts with matplotlib, saves them as PNGs into
``outputs/evaluation/charts/`` and returns the figures so the Streamlit UI
can render them inline.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from . import config

__all__ = ["generate_charts", "plot_summary_metrics"]

_PERCENT = 100.0


def _pct(value: float | None) -> float:
    return (value or 0.0) * _PERCENT


def plot_summary_metrics(summary: dict):
    """Bar chart of the aggregate evaluation metrics (as percentages)."""
    labels = [
        "Character\nError Rate",
        "Word\nError Rate",
        "Character\nAccuracy",
        "Word\nAccuracy",
        "Avg OCR\nConfidence",
    ]
    values = [
        _pct(summary["character_error_rate"]),
        _pct(summary["word_error_rate"]),
        _pct(summary["character_accuracy"]),
        _pct(summary["word_accuracy"]),
        summary["average_ocr_confidence"] or 0.0,
    ]
    colors = ["#d62728", "#d62728", "#2ca02c", "#2ca02c", "#1f77b4"]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor="white", width=0.6)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Percent (%)")
    ax.set_title("OCR Evaluation - Aggregate Metrics")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    fig.tight_layout()
    return fig


def plot_error_distribution(per_sample: list[dict]):
    """Histograms of per-sample CER and WER."""
    cers = [_pct(row["cer"]) for row in per_sample]
    wers = [_pct(row["wer"]) for row in per_sample]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, data, title, color in (
        (axes[0], cers, "Per-Sample Character Error Rate", "#d62728"),
        (axes[1], wers, "Per-Sample Word Error Rate", "#ff7f0e"),
    ):
        ax.hist(data, bins=min(20, max(5, len(data) // 2)), color=color, alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel("Error rate (%)")
        ax.set_ylabel("Samples")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.suptitle("Error Rate Distribution", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_confidence_distribution(per_sample: list[dict]):
    """Histogram of the per-sample OCR confidence (0-100)."""
    confidences = [
        row["ocr_confidence_pct"]
        for row in per_sample
        if row["ocr_confidence_pct"] is not None
    ]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    if confidences:
        ax.hist(confidences, bins=min(20, max(5, len(confidences) // 2)), color="#1f77b4", alpha=0.85)
        ax.set_xlabel("OCR confidence (%)")
        ax.set_ylabel("Samples")
        ax.set_xlim(0, 100)
    ax.set_title("OCR Confidence Distribution")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def plot_per_sample_cer(per_sample: list[dict]):
    """Sorted bar chart of per-sample character error rates."""
    ordered = sorted(per_sample, key=lambda row: row["cer"])
    labels = [row["image"].split("/")[-1] for row in ordered]
    values = [_pct(row["cer"]) for row in ordered]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(range(len(values)), values, color="#9467bd", alpha=0.85)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel("Character error rate (%)")
    ax.set_xlabel("Sample image (sorted by CER)")
    ax.set_title("Per-Sample Character Error Rate")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


_CHART_BUILDERS = {
    "summary_metrics.png": plot_summary_metrics,
    "error_distribution.png": plot_error_distribution,
    "confidence_distribution.png": plot_confidence_distribution,
    "per_sample_cer.png": plot_per_sample_cer,
}


def generate_charts(report: dict) -> dict:
    """Generate every chart from an evaluation report.

    Returns ``{"<chart file name>": "<absolute path>"}``.
    """
    config.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    per_sample = report["per_sample"]
    summary = report["summary"]

    paths: dict = {}
    for filename, builder in _CHART_BUILDERS.items():
        fig = (
            builder(summary)
            if filename == "summary_metrics.png"
            else builder(per_sample)
        )
        path = config.CHARTS_DIR / filename
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        paths[filename] = str(path)
    return paths
