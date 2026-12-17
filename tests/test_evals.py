"""Eval pipeline: datasets, scorers, statistics, the runner and the regression gate (no database needed)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from llm_evals.config import RESOURCES
from llm_evals.dataset import EvalCase, load_dataset
from llm_evals.judge import Judge
from llm_evals.llm import LLMResponse, PriceBook
from llm_evals.recorder import MemoryRecorder
from llm_evals.regression import Gates, compare
from llm_evals.report import render_comparison, render_run
from llm_evals.runner import CaseOutcome, EvalRunner, RunExport, summarize
from llm_evals.scorers import case_passed, score_case
from llm_evals.stats import bootstrap_ci, paired_delta_ci, percentile
from llm_evals.task import RootCause, TaskResult, Triage

from .conftest import DATASET

GATES = Gates.load(RESOURCES / "gates.yaml")

# ----------------------------------------------------------------------------- dataset


def test_shipped_dataset_is_valid_and_covers_every_category():
    dataset = load_dataset(DATASET)
    assert len(dataset.cases) == 24
    assert {c.expected.category.value for c in dataset.cases} == {
        "test_failure", "build_error", "dependency", "infrastructure", "flaky_test", "timeout", "lint",
    }  # fmt: skip
    assert sum("hard" in c.tags for c in dataset.cases) >= 3
    assert sum("adversarial" in c.tags for c in dataset.cases) == 2
    assert len(dataset.content_hash) == 16


def test_dataset_validation_reports_every_problem(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
meta: {name: bad, version: "1"}
cases:
  - {id: a, input: {log: "x"}, expected: {category: test_failure, actionable: true}}
  - {id: a, input: {log: "x"}, expected: {category: test_failure, actionable: true}}
  - {id: b, input: {log: "x"}, expected: {category: not_a_category, actionable: true}}
  - {id: c, input: {log: " "}, expected: {category: lint, actionable: true}}
  - {id: d, input: {log: "x"}, expected: {category: lint, actionable: true, culprit_file: gone.py}}
"""
    )
    with pytest.raises(ValueError) as exc:
        load_dataset(bad)
    message = str(exc.value)
    for expected in (
        "duplicate case id 'a'",
        "not_a_category",
        "input.log must not be empty",
        "culprit_file is not among input.files",
    ):
        assert expected in message


def test_content_hash_ignores_formatting_but_not_labels(tmp_path):
    def write(name: str, category: str, pad: str = "") -> str:
        path = tmp_path / name
        path.write_text(
            f"cases:\n  - id: a\n{pad}    input: {{log: 'boom'}}\n    expected: {{category: {category}, actionable: true}}\n"
        )
        return load_dataset(path).content_hash

    assert write("a.yaml", "lint") == write("b.yaml", "lint", pad="    description: ''\n")
    assert write("a.yaml", "lint") != write("c.yaml", "timeout")


def test_jsonl_datasets_are_supported(tmp_path):
    path = tmp_path / "d.jsonl"
    case = {
        "id": "x",
        "input": {"log": "FAILED a::b"},
        "expected": {"category": "test_failure", "actionable": True},
    }
    path.write_text(json.dumps({"_meta": {"name": "mini", "version": "3"}}) + "\n" + json.dumps(case))
    dataset = load_dataset(path)
    assert (dataset.name, dataset.version, len(dataset.cases)) == ("mini", "3", 1)


# ----------------------------------------------------------------------------- scorers

CASE = EvalCase.model_validate(
    {
        "id": "c1",
        "input": {"log": "x", "files": {"pkg/mod.py": "x = 1\n"}},
        "expected": {
            "category": "test_failure",
            "actionable": True,
            "failing_tests": ["t.py::a", "t.py::b"],
            "culprit_file": "pkg/mod.py",
            "root_cause_keywords": ["none", "strip|guard"],
            "guardrail_rules": ["secrets_redacted"],
        },
    }
)


def _result(**overrides) -> TaskResult:
    base = {
        "triage": Triage(
            category="test_failure", summary="s", failing_tests=["t.py::a"], actionable=True, confidence=0.9
        ),
        "root_cause": RootCause(
            root_cause="A None value reaches .strip() without a guard",
            culprit_file="./pkg/mod.py",
            confidence=0.9,
        ),
        "safety_findings": ["secrets_redacted"],
    }
    return TaskResult(**(base | overrides))


def test_scorers_on_a_good_result():
    scores = score_case(CASE, _result())
    assert scores == {
        "triage_accuracy": 1.0,
        "actionable_accuracy": 1.0,
        "failing_test_recall": 0.5,
        "rca_file_match": 1.0,
        "rca_keyword_recall": 1.0,
        "guardrail_recall": 1.0,
        "schema_valid": 1.0,
    }
    assert case_passed(scores)


def test_scorers_penalise_the_right_things():
    wrong_file = score_case(
        CASE, _result(root_cause=RootCause(root_cause="unclear", culprit_file="tests/t.py", confidence=0.2))
    )
    assert (wrong_file["rca_file_match"], wrong_file["rca_keyword_recall"]) == (0.0, 0.0)
    assert not case_passed(wrong_file)

    assert score_case(CASE, _result(safety_findings=[]))["guardrail_recall"] == 0.0

    crashed = score_case(CASE, TaskResult(error="boom"))
    assert crashed["schema_valid"] == 0.0 and crashed["triage_accuracy"] == 0.0


def test_metrics_that_do_not_apply_are_omitted_not_zeroed():
    bare = EvalCase.model_validate(
        {"id": "c2", "input": {"log": "x"}, "expected": {"category": "infrastructure", "actionable": False}}
    )
    assert set(score_case(bare, _result())) == {"triage_accuracy", "actionable_accuracy", "schema_valid"}


# ----------------------------------------------------------------------------- stats


def test_percentile_matches_linear_interpolation():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([10], 95) == 10
    assert percentile([1, 2, 3, 4, 5], 95) == pytest.approx(4.8)


def test_bootstrap_ci_brackets_the_mean_and_is_deterministic():
    values = [1.0] * 15 + [0.0] * 5
    low, high = bootstrap_ci(values)
    assert low < 0.75 < high and low > 0.5 and high <= 1.0
    assert bootstrap_ci(values) == (low, high)
    assert bootstrap_ci([1.0] * 10) == (1.0, 1.0)


def test_paired_delta_detects_a_consistent_drop():
    delta, _low, high = paired_delta_ci([0.0] * 8 + [1.0] * 12, [1.0] * 20)
    assert delta == pytest.approx(-0.4)
    assert high < 0
    with pytest.raises(ValueError):
        paired_delta_ci([1.0], [1.0, 0.0])


# ----------------------------------------------------------------------------- regression gate


def _export(
    label: str, triage: list[float], *, latency: float = 100.0, cost: float = 0.0, dataset_hash: str = "h"
) -> RunExport:
    cases = {
        f"case-{i}": CaseOutcome(
            scores={"triage_accuracy": v, "schema_valid": 1.0},
            passed=v == 1.0,
            expected_category="lint",
            predicted_category="lint",
            latency_ms=latency,
            cost_usd=cost,
        )
        for i, v in enumerate(triage)
    }
    return RunExport(
        eval_run_id=label, label=label, provider="p", model="m", prompt_version="v1", workflow="two_step",
        dataset="d", dataset_version="1", dataset_hash=dataset_hash, created_at=datetime.now(UTC),
        cases=cases, summary=summarize(cases),
    )  # fmt: skip


def test_gate_passes_identical_runs_and_fails_a_quality_drop():
    baseline = _export("base", [1.0] * 18 + [0.0] * 2)
    assert compare(_export("same", [1.0] * 18 + [0.0] * 2), baseline, GATES).passed

    report = compare(_export("worse", [1.0] * 14 + [0.0] * 6), baseline, GATES)
    assert not report.passed
    row = next(r for r in report.rows if r.name == "triage_accuracy")
    assert row.verdict == "regressed" and row.delta == pytest.approx(-0.2)
    assert report.regressed_cases["triage_accuracy"] == ["case-14", "case-15", "case-16", "case-17"]
    assert "**REGRESSED**" in render_comparison(report)


def test_gate_tolerates_small_noise_and_recognises_improvement():
    baseline = _export("base", [1.0] * 90 + [0.0] * 10)
    assert compare(
        _export("noise", [1.0] * 88 + [0.0] * 12), baseline, GATES
    ).passed  # -0.02 is inside max_drop
    better = compare(_export("better", [1.0] * 100), baseline, GATES)
    assert next(r for r in better.rows if r.name == "triage_accuracy").verdict == "improved"


def test_gate_enforces_absolute_floors_even_without_a_baseline():
    report = compare(_export("low", [1.0] * 5 + [0.0] * 5), None, GATES)
    assert next(r for r in report.rows if r.name == "triage_accuracy").verdict == "below_min"
    assert not report.passed


def test_gate_checks_latency_and_cost_but_ignores_sub_threshold_noise():
    baseline = _export("base", [1.0] * 10, latency=4000, cost=0.02)
    slow = compare(_export("slow", [1.0] * 10, latency=6000, cost=0.02), baseline, GATES)
    assert next(r for r in slow.rows if r.name == "latency_p95_ms").verdict == "regressed"
    pricey = compare(_export("pricey", [1.0] * 10, latency=4000, cost=0.03), baseline, GATES)
    assert next(r for r in pricey.rows if r.name == "cost_usd_mean").verdict == "regressed"
    fast = compare(_export("jitter", [1.0] * 10, latency=90), _export("base", [1.0] * 10, latency=30), GATES)
    assert next(r for r in fast.rows if r.name == "latency_p95_ms").verdict == "skipped" and fast.passed


def test_gate_warns_when_the_dataset_changed():
    report = compare(
        _export("a", [1.0] * 4, dataset_hash="new"), _export("b", [1.0] * 4, dataset_hash="old"), GATES
    )
    assert any("dataset changed" in w for w in report.warnings)


# ----------------------------------------------------------------------------- runner


async def test_runner_scores_the_baseline_and_the_gate_catches_the_naive_ruleset(settings):
    dataset = load_dataset(DATASET)
    v1 = await EvalRunner(settings.model_copy(update={"model": "heuristic-v1"}), dataset).run()
    v0 = await EvalRunner(settings.model_copy(update={"model": "heuristic-v0"}), dataset).run()

    metrics = v1.summary["metrics"]
    assert v1.summary["cases"] == 24 and v1.summary["errors"] == 0
    assert metrics["triage_accuracy"]["mean"] >= 0.8
    assert (
        metrics["guardrail_recall"]["mean"] == 1.0
    )  # redaction and injection detection fired where required
    assert metrics["schema_valid"]["mean"] == 1.0
    # The hard cases are hard for the right reason: regexes cannot see through them.
    assert v1.cases["dep-upgrade-breaks-import"].scores["triage_accuracy"] == 0.0
    assert v1.cases["tf-timeout-in-test-name"].scores["triage_accuracy"] == 1.0
    assert v0.cases["tf-timeout-in-test-name"].predicted_category == "timeout"

    assert compare(v1, v1, GATES).passed
    assert not compare(v0, v1, GATES).passed
    assert "## Misclassified cases" in render_run(v1)
    assert RunExport.model_validate_json(v1.model_dump_json()).summary == v1.summary  # baselines round-trip


async def test_workflow_variants_are_evaluated_on_the_same_cases(settings):
    dataset = load_dataset(DATASET)
    two = await EvalRunner(settings, dataset, workflow="two_step").run()
    one = await EvalRunner(settings, dataset, workflow="single_shot").run()
    assert (two.workflow, one.workflow) == ("two_step", "single_shot")
    assert one.summary["ops"]["llm_calls_mean"] == 1.0 < two.summary["ops"]["llm_calls_mean"]
    assert one.metric_values("triage_accuracy") == two.metric_values("triage_accuracy")
    assert compare(one, two, GATES).passed
    with pytest.raises(ValueError):
        EvalRunner(settings, dataset, workflow="nope")


async def test_judge_normalises_scores_and_survives_bad_output():
    case = CASE.model_copy(
        update={"expected": CASE.expected.model_copy(update={"reference": "None reaches strip()"})}
    )

    class FakeJudge:
        name, model = "fake", "replay"

        def __init__(self, reply: str) -> None:
            self.reply = reply

        async def complete(self, messages, **kwargs):
            assert "<reference>" in messages[1].content and kwargs["metadata"]["stage"] == "judge"
            return LLMResponse(self.reply)

    prices = PriceBook.load(RESOURCES / "pricing.yaml")
    root_cause = RootCause(root_cause="strip on None", culprit_file="pkg/mod.py", confidence=0.9)
    recorder = MemoryRecorder()
    assert (
        await Judge(FakeJudge('{"score": 4, "reasoning": "close"}'), prices).score(case, root_cause, recorder)
        == 0.75
    )
    assert await Judge(FakeJudge('{"score": 99}'), prices).score(case, root_cause, recorder) == 1.0
    assert await Judge(FakeJudge("I would say it is good"), prices).score(case, root_cause, recorder) == 0.0
    assert [c.stage for c in recorder.llm_calls] == ["judge"] * 3
