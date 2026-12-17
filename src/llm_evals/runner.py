"""Eval runner: execute the triage pipeline over a dataset and score every case.

One eval run fixes a (provider, model, prompt version, workflow) combination.
Results are returned as a `RunExport` (portable JSON) and, when a database is
configured, persisted to `eval_runs` / `eval_results` / `eval_scores` with
per-call instrumentation in `llm_calls`.
"""

from __future__ import annotations

import asyncio
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from .config import Settings
from .dataset import Dataset, EvalCase
from .db import models as m
from .db.models import new_id
from .judge import Judge
from .llm import LLMProvider, PriceBook, TrackedLLM, make_provider
from .prompts import PromptRegistry
from .recorder import Budget, DbRecorder, MemoryRecorder, RunContext
from .scorers import case_passed, score_case
from .stats import bootstrap_ci, mean, percentile
from .task import WORKFLOWS, TaskResult, TriagePipeline


class CaseOutcome(BaseModel):
    scores: dict[str, float]
    passed: bool
    tags: list[str] = Field(default_factory=list)
    difficulty: str = "medium"
    expected_category: str
    predicted_category: str | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    error: str | None = None


class RunExport(BaseModel):
    """A complete, portable record of one eval run. Baselines are committed in this format."""

    eval_run_id: str
    label: str
    provider: str
    model: str
    prompt_version: str
    workflow: str
    dataset: str
    dataset_version: str
    dataset_hash: str
    git_sha: str | None = None
    created_at: datetime
    cases: dict[str, CaseOutcome]
    summary: dict[str, Any] = Field(default_factory=dict)

    def metric_values(self, metric: str) -> dict[str, float]:
        return {cid: c.scores[metric] for cid, c in self.cases.items() if metric in c.scores}


def summarize(cases: dict[str, CaseOutcome]) -> dict[str, Any]:
    metric_names = sorted({name for c in cases.values() for name in c.scores})
    metrics: dict[str, Any] = {}
    for name in metric_names:
        values = [c.scores[name] for c in cases.values() if name in c.scores]
        low, high = bootstrap_ci(values)
        metrics[name] = {
            "mean": round(mean(values), 4),
            "ci_low": round(low, 4),
            "ci_high": round(high, 4),
            "n": len(values),
        }
    latencies = [c.latency_ms for c in cases.values()]
    confusion: dict[str, dict[str, int]] = {}
    for c in cases.values():
        row = confusion.setdefault(c.expected_category, {})
        predicted = c.predicted_category or "(none)"
        row[predicted] = row.get(predicted, 0) + 1
    return {
        "cases": len(cases),
        "passed": sum(c.passed for c in cases.values()),
        "pass_rate": round(mean([float(c.passed) for c in cases.values()]), 4),
        "errors": sum(c.error is not None for c in cases.values()),
        "metrics": metrics,
        "ops": {
            "latency_p50_ms": round(percentile(latencies, 50), 2),
            "latency_p95_ms": round(percentile(latencies, 95), 2),
            "cost_usd_total": round(sum(c.cost_usd for c in cases.values()), 6),
            "cost_usd_mean": round(mean([c.cost_usd for c in cases.values()]), 6),
            "tokens_total": sum(c.input_tokens + c.output_tokens for c in cases.values()),
            "llm_calls_mean": round(mean([float(c.llm_calls) for c in cases.values()]), 2),
        },
        "confusion": confusion,
    }


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None


class EvalRunner:
    def __init__(
        self,
        settings: Settings,
        dataset: Dataset,
        *,
        workflow: str | None = None,
        label: str | None = None,
        sessions: Callable[[], Session] | None = None,
        provider_factory: Callable[[EvalCase], LLMProvider] | None = None,
        judge: Judge | None = None,
        concurrency: int = 4,
    ) -> None:
        workflow = workflow or settings.workflow
        if workflow not in WORKFLOWS:
            raise ValueError(f"workflow must be one of {WORKFLOWS}")
        self.settings = settings
        self.dataset = dataset
        self.workflow = workflow
        self.sessions = sessions
        self.judge = judge
        self.concurrency = max(1, concurrency)
        self.prices = PriceBook.load(settings.pricing_file)
        self.prompts = PromptRegistry(settings.prompts_dir)
        self._provider_factory = provider_factory or (lambda case: make_provider(settings))
        self.eval_run_id = new_id()
        probe = self._provider_factory(dataset.cases[0])
        self.provider_name, self.model = probe.name, probe.model
        self.label = label or f"{self.provider_name}/{self.model}/{settings.prompt_version}/{workflow}"

    # ------------------------------------------------------------------ run

    async def run(self, *, baseline: bool = False) -> RunExport:
        self._start(baseline)
        semaphore = asyncio.Semaphore(self.concurrency)

        async def one(case: EvalCase) -> tuple[str, CaseOutcome]:
            async with semaphore:
                return case.id, await self._run_case(case)

        outcomes = dict(await asyncio.gather(*(one(c) for c in self.dataset.cases)))
        export = RunExport(
            eval_run_id=self.eval_run_id,
            label=self.label,
            provider=self.provider_name,
            model=self.model,
            prompt_version=self.settings.prompt_version,
            workflow=self.workflow,
            dataset=self.dataset.name,
            dataset_version=self.dataset.version,
            dataset_hash=self.dataset.content_hash,
            git_sha=git_sha(),
            created_at=datetime.now(UTC),
            cases=outcomes,
            summary=summarize(outcomes),
        )
        self._finish(export)
        return export

    async def _run_case(self, case: EvalCase) -> CaseOutcome:
        recorder: MemoryRecorder = (
            DbRecorder(self.sessions, eval_run_id=self.eval_run_id, case_id=case.id)
            if self.sessions
            else MemoryRecorder()
        )
        ctx = RunContext(
            run_id=f"{self.eval_run_id}:{case.id}",
            recorder=recorder,
            budget=Budget(self.settings.max_llm_calls, self.settings.max_cost_usd),
            prompt_version=self.settings.prompt_version,
        )
        llm = TrackedLLM(
            self._provider_factory(case),
            ctx,
            self.prices,
            max_retries=self.settings.llm_max_retries,
            timeout_s=self.settings.llm_timeout_s,
        )
        started = time.perf_counter()
        try:
            result = await TriagePipeline(llm, self.prompts, ctx, self.settings).run(
                case.input, self.workflow
            )
        except Exception as exc:  # a crash in one case must not take down the run
            result = TaskResult(error=f"{type(exc).__name__}: {exc}")
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        scores = score_case(case, result)
        totals = (
            recorder.totals()
        )  # taken before judging, so judge calls do not count against the system under test
        if self.judge is not None and case.expected.reference and result.root_cause is not None:
            scores["rca_judge"] = await self.judge.score(case, result.root_cause, recorder)
        outcome = CaseOutcome(
            scores=scores,
            passed=case_passed(scores),
            tags=case.tags,
            difficulty=case.difficulty,
            expected_category=case.expected.category.value,
            predicted_category=result.triage.category.value if result.triage else None,
            latency_ms=latency_ms,
            cost_usd=totals["cost_usd"],
            input_tokens=totals["input_tokens"],
            output_tokens=totals["output_tokens"],
            llm_calls=totals["llm_calls"],
            error=result.error,
        )
        self._persist_case(case, outcome, result)
        return outcome

    # ------------------------------------------------------------------ persistence

    def _start(self, baseline: bool) -> None:
        if not self.sessions:
            return
        d = self.dataset
        with self.sessions() as s:
            dataset_row = s.scalar(
                select(m.EvalDataset).where(
                    m.EvalDataset.name == d.name,
                    m.EvalDataset.version == d.version,
                    m.EvalDataset.content_hash == d.content_hash,
                )
            )
            if dataset_row is None:
                dataset_row = m.EvalDataset(
                    name=d.name, version=d.version, content_hash=d.content_hash, n_cases=len(d.cases)
                )
                s.add(dataset_row)
                s.flush()
            s.add(
                m.EvalRun(
                    id=self.eval_run_id,
                    dataset_id=dataset_row.id,
                    label=self.label,
                    provider=self.provider_name,
                    model=self.model,
                    prompt_version=self.settings.prompt_version,
                    workflow=self.workflow,
                    git_sha=git_sha(),
                    is_baseline=baseline,
                )
            )
            s.commit()

    def _persist_case(self, case: EvalCase, outcome: CaseOutcome, result: TaskResult) -> None:
        if not self.sessions:
            return
        with self.sessions() as s:
            s.add(
                m.EvalResult(
                    eval_run_id=self.eval_run_id,
                    case_id=case.id,
                    tags=case.tags,
                    passed=outcome.passed,
                    error=outcome.error,
                    latency_ms=outcome.latency_ms,
                    cost_usd=outcome.cost_usd,
                    input_tokens=outcome.input_tokens,
                    output_tokens=outcome.output_tokens,
                    llm_calls=outcome.llm_calls,
                    output=result.model_dump(mode="json"),
                )
            )
            s.add_all(
                m.EvalScore(eval_run_id=self.eval_run_id, case_id=case.id, metric=name, value=value)
                for name, value in outcome.scores.items()
            )
            s.commit()

    def _finish(self, export: RunExport) -> None:
        if not self.sessions:
            return
        with self.sessions() as s:
            s.execute(
                update(m.EvalRun)
                .where(m.EvalRun.id == self.eval_run_id)
                .values(status="completed", finished_at=datetime.now(UTC), summary=export.summary)
            )
            s.commit()


def load_export(sessions: Callable[[], Session], ref: str) -> RunExport:
    """Rebuild a `RunExport` from the database. `ref` is a run id (prefix) or `baseline` for the latest baseline."""
    with sessions() as s:
        query = select(m.EvalRun).order_by(m.EvalRun.started_at.desc())
        runs = [r for r in s.scalars(query) if (r.is_baseline if ref == "baseline" else r.id.startswith(ref))]
        if not runs or (ref != "baseline" and len(runs) > 1):
            raise LookupError(f"no unique eval run matches {ref!r}")
        run = runs[0]
        dataset = s.get(m.EvalDataset, run.dataset_id)
        assert dataset is not None
        scores: dict[str, dict[str, float]] = {}
        for row in s.scalars(select(m.EvalScore).where(m.EvalScore.eval_run_id == run.id)):
            scores.setdefault(row.case_id, {})[row.metric] = row.value
        cases = {}
        for r in s.scalars(select(m.EvalResult).where(m.EvalResult.eval_run_id == run.id)):
            triage = (r.output or {}).get("triage") or {}
            cases[r.case_id] = CaseOutcome(
                scores=scores.get(r.case_id, {}),
                passed=r.passed,
                tags=r.tags,
                expected_category="",
                predicted_category=triage.get("category"),
                latency_ms=r.latency_ms,
                cost_usd=r.cost_usd,
                input_tokens=r.input_tokens,
                output_tokens=r.output_tokens,
                llm_calls=r.llm_calls,
                error=r.error,
            )
        return RunExport(
            eval_run_id=run.id,
            label=run.label,
            provider=run.provider,
            model=run.model,
            prompt_version=run.prompt_version,
            workflow=run.workflow,
            dataset=dataset.name,
            dataset_version=dataset.version,
            dataset_hash=dataset.content_hash,
            git_sha=run.git_sha,
            created_at=run.started_at,
            cases=cases,
            summary=run.summary or summarize(cases),
        )
