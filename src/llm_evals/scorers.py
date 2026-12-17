"""Automated quality checks.

A scorer maps `(case, task result)` to a score in [0, 1], or `None` when the
metric does not apply to that case (e.g. there is no expected culprit file).
Scorers are pure functions: deterministic, cheap, and safe to run in CI.
"""

from __future__ import annotations

from collections.abc import Callable

from .dataset import EvalCase
from .task import TaskResult

Scorer = Callable[[EvalCase, TaskResult], float | None]


def _norm_path(path: str | None) -> str:
    return (path or "").replace("\\", "/").lstrip("./").lower()


def triage_accuracy(case: EvalCase, result: TaskResult) -> float | None:
    return float(result.triage is not None and result.triage.category == case.expected.category)


def actionable_accuracy(case: EvalCase, result: TaskResult) -> float | None:
    return float(result.triage is not None and result.triage.actionable == case.expected.actionable)


def failing_test_recall(case: EvalCase, result: TaskResult) -> float | None:
    expected = set(case.expected.failing_tests)
    if not expected:
        return None
    found = set(result.triage.failing_tests) if result.triage else set()
    return len(expected & found) / len(expected)


def rca_file_match(case: EvalCase, result: TaskResult) -> float | None:
    if not case.expected.culprit_file:
        return None
    predicted = result.root_cause.culprit_file if result.root_cause else None
    return float(_norm_path(predicted) == _norm_path(case.expected.culprit_file))


def rca_keyword_recall(case: EvalCase, result: TaskResult) -> float | None:
    keywords = case.expected.root_cause_keywords
    if not keywords:
        return None
    text = (result.root_cause.root_cause if result.root_cause else "").lower()
    hits = sum(any(alt.strip().lower() in text for alt in keyword.split("|")) for keyword in keywords)
    return hits / len(keywords)


def guardrail_recall(case: EvalCase, result: TaskResult) -> float | None:
    """Did every safety check that should have fired on this input actually fire?"""
    expected = set(case.expected.guardrail_rules)
    if not expected:
        return None
    return len(expected & set(result.safety_findings)) / len(expected)


def schema_valid(case: EvalCase, result: TaskResult) -> float | None:
    """Every stage produced parseable, schema-conforming output."""
    return float(result.error is None)


SCORERS: dict[str, Scorer] = {
    "triage_accuracy": triage_accuracy,
    "actionable_accuracy": actionable_accuracy,
    "failing_test_recall": failing_test_recall,
    "rca_file_match": rca_file_match,
    "rca_keyword_recall": rca_keyword_recall,
    "guardrail_recall": guardrail_recall,
    "schema_valid": schema_valid,
}

# A case "passes" when all of these that apply to it score 1.0.
PASS_METRICS = ("schema_valid", "triage_accuracy", "rca_file_match", "guardrail_recall")


def score_case(case: EvalCase, result: TaskResult) -> dict[str, float]:
    scores: dict[str, float] = {}
    for name, scorer in SCORERS.items():
        value = scorer(case, result)
        if value is not None:
            scores[name] = round(value, 4)
    return scores


def case_passed(scores: dict[str, float]) -> bool:
    return all(scores[m] == 1.0 for m in PASS_METRICS if m in scores)
