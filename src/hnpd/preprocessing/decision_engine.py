"""Adaptive preprocessing decision engine.

Evaluates the quality metrics from the Image Quality Analyzer and decides
which preprocessing operations are required. Every candidate operation is
either APPLIED (a problem was detected) or SKIPPED (no problem), each with a
human-readable reason.
"""

from __future__ import annotations

from . import config

__all__ = ["DecisionEngine", "decide_operations"]


def _reason_kwargs(rule: dict, value: float) -> dict:
    """Format kwargs available to a rule's reason templates."""
    return {"value": value, "abs_value": abs(value), **rule["format_kwargs"]}


class DecisionEngine:
    """Applies the decision rules to a set of quality metrics."""

    def __init__(self, rules: dict | None = None):
        self.rules = rules if rules is not None else config.DECISION_RULES

    def decide(self, metrics: dict) -> dict:
        """Evaluate every rule and return the full decision.

        Returns a dict with:
        - ``detected_problems``: list of problem labels
        - ``applied_operations``: list of {operation, problem, reason}
        - ``skipped_operations``: list of {operation, problem, reason}
        - ``preprocessing_required``: whether any operation was applied
        """
        decisions: list[dict] = []
        detected_problems: list[str] = []

        for operation, rule in self.rules.items():
            value = metrics.get(rule["metric"])
            if value is None:
                continue

            triggered = bool(rule["condition"](value))
            template = rule["reason_applied" if triggered else "reason_skipped"]
            reason = template.format(**_reason_kwargs(rule, value))

            decision = {
                "operation": operation,
                "problem": rule["problem"],
                "applied": triggered,
                "reason": reason,
            }
            decisions.append(decision)
            if triggered:
                detected_problems.append(rule["problem"])

        return {
            "detected_problems": detected_problems,
            "applied_operations": [
                d for d in decisions if d["applied"]
            ],
            "skipped_operations": [
                d for d in decisions if not d["applied"]
            ],
            "preprocessing_required": len(detected_problems) > 0,
        }


def decide_operations(metrics: dict) -> dict:
    """Convenience wrapper around :class:`DecisionEngine`."""
    return DecisionEngine().decide(metrics)
