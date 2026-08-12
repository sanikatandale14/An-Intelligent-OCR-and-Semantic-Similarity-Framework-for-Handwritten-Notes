"""String-similarity metrics for OCR evaluation (Phase 1 - Step 4).

Computes the standard OCR accuracy metrics by comparing the OCR output
(hypothesis) with the IAM dataset transcription (reference):

- Character Error Rate (CER): character-level Levenshtein distance ratio
- Word Error Rate (WER): word-level Levenshtein distance ratio
- Character Accuracy: 1 - CER
- Word Accuracy: 1 - WER

Both texts are normalized before comparison: lowercased, punctuation
stripped and whitespace collapsed so that formatting differences do not
inflate the error rates.
"""

from __future__ import annotations

import re

__all__ = [
    "normalize_text",
    "tokenize_words",
    "levenshtein",
    "character_error_rate",
    "word_error_rate",
    "compute_metrics",
]

# Keeps letters/digits/whitespace; everything else becomes a space.
_PUNCT_RE = re.compile(r"[^\w\s]|_", flags=re.UNICODE)
# Collapses any run of whitespace to a single space.
_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace."""
    if text is None:
        return ""
    normalized = _PUNCT_RE.sub(" ", str(text))
    normalized = _WS_RE.sub(" ", normalized).strip()
    return normalized


def tokenize_words(text: str) -> list[str]:
    """Split normalized text into words."""
    normalized = normalize_text(text)
    return normalized.split() if normalized else []


def levenshtein(reference: list, hypothesis: list) -> int:
    """Levenshtein edit distance between two sequences.

    Uses the two-row dynamic-programming variant (memory efficient).
    """
    ref_len = len(reference)
    hyp_len = len(hypothesis)

    if ref_len == 0:
        return hyp_len
    if hyp_len == 0:
        return ref_len

    previous = list(range(hyp_len + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i] + [0] * hyp_len
        for j, hyp_char in enumerate(hypothesis, start=1):
            cost = 0 if ref_char == hyp_char else 1
            current[j] = min(
                current[j - 1] + 1,          # insertion
                previous[j] + 1,             # deletion
                previous[j - 1] + cost,      # substitution
            )
        previous = current
    return previous[hyp_len]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """CER = character-level edit distance / number of reference characters."""
    ref_chars = list(normalize_text(reference))
    hyp_chars = list(normalize_text(hypothesis))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return levenshtein(ref_chars, hyp_chars) / len(ref_chars)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER = word-level edit distance / number of reference words."""
    ref_words = tokenize_words(reference)
    hyp_words = tokenize_words(hypothesis)
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return levenshtein(ref_words, hyp_words) / len(ref_words)


def compute_metrics(reference: str, hypothesis: str) -> dict:
    """Compute all evaluation metrics for one sample.

    Returns a dict with the error rates, the accuracies and the raw error
    counts + reference lengths needed for pooled aggregation.
    """
    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)

    ref_chars = list(ref_norm)
    hyp_chars = list(hyp_norm)
    ref_words = tokenize_words(reference)
    hyp_words = tokenize_words(hypothesis)

    cer_errors = levenshtein(ref_chars, hyp_chars)
    wer_errors = levenshtein(ref_words, hyp_words)

    cer = cer_errors / len(ref_chars) if ref_chars else (0.0 if not hyp_chars else 1.0)
    wer = wer_errors / len(ref_words) if ref_words else (0.0 if not hyp_words else 1.0)

    return {
        "cer": round(cer, 6),
        "wer": round(wer, 6),
        "character_accuracy": round(1.0 - cer, 6),
        "word_accuracy": round(1.0 - wer, 6),
        "cer_errors": int(cer_errors),
        "reference_chars": len(ref_chars),
        "wer_errors": int(wer_errors),
        "reference_words": len(ref_words),
    }
