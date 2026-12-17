"""Regression testing between two eval runs.

`compare()` answers one question for a pull request that touches a prompt, a
model or the workflow: *did quality, latency or cost get worse than the
baseline by more than we tolerate?* The answer is a `GateReport` whose
`passed` flag becomes the CI exit code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from .runner import RunExport
from .stats import mean, paired_delta_ci

Verdict = Literal["pass", "improved", "regressed", "below_min", "new", "skipped"]


class MetricGate(BaseModel):
    min: float | None = None
    max_drop: float | None = None


class OpsGate(BaseModel):
    max_increase_pct: float
    ignore_below: float = 0.0


class Gates(BaseModel):
    metrics: dict[str, MetricGate] = Field(default_factory=dict)
    operational: dict[str, OpsGate] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Gates:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()) or {})


class GateRow(BaseModel):
    name: str
    kind: Literal["quality", "operational"]
    baseline: float | None
    candidate: float
    delta: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n: int = 0
    verdict: Verdict
    note: str = ""

    @property
    def failed(self) -> bool:
        return self.verdict in ("regressed", "below_min")


class GateReport(BaseModel):
    candidate_label: str
    baseline_label: str | None
    rows: list[GateRow]
    regressed_cases: dict[str, list[str]] = Field(default_factory=dict)  # metric -> case ids that got worse
    warnings: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not any(r.failed for r in self.rows)


def compare(candidate: RunExport, baseline: RunExport | None, gates: Gates) -> GateReport:
    report = GateReport(
        candidate_label=candidate.label, baseline_label=baseline.label if baseline else None, rows=[]
    )
    if baseline and baseline.dataset_hash != candidate.dataset_hash:
        report.warnings.append(
            f"dataset changed ({baseline.dataset_hash} -> {candidate.dataset_hash}); "
            "deltas cover only the cases both runs share. Re-record the baseline."
        )

    metric_names = sorted({m for c in candidate.cases.values() for m in c.scores})
    for name in metric_names:
        gate = gates.metrics.get(name, MetricGate())
        cand = candidate.metric_values(name)
        cand_mean = mean(list(cand.values()))
        row = GateRow(
            name=name,
            kind="quality",
            baseline=None,
            candidate=round(cand_mean, 4),
            n=len(cand),
            verdict="pass",
        )

        base = baseline.metric_values(name) if baseline else {}
        shared = sorted(set(cand) & set(base))
        if shared:
            delta, low, high = paired_delta_ci([cand[c] for c in shared], [base[c] for c in shared])
            row.baseline = round(mean([base[c] for c in shared]), 4)
            row.delta, row.ci_low, row.ci_high, row.n = (
                round(delta, 4),
                round(low, 4),
                round(high, 4),
                len(shared),
            )
            worse = [c for c in shared if cand[c] < base[c]]
            if worse:
                report.regressed_cases[name] = worse
            if gate.max_drop is not None and delta < -gate.max_drop - 1e-9:
                row.verdict = "regressed"
                row.note = f"dropped {-delta:.3f} (tolerance {gate.max_drop:.3f})"
            elif delta > 1e-9 and low > 0:
                row.verdict = "improved"
        elif baseline:
            row.verdict = "new"
            row.note = "not present in baseline"

        if gate.min is not None and cand_mean < gate.min - 1e-9 and row.verdict != "regressed":
            row.verdict = "below_min"
            row.note = f"below floor {gate.min:.2f}"
        report.rows.append(row)

    for name, ops_gate in gates.operational.items():
        cand_value = candidate.summary.get("ops", {}).get(name)
        if cand_value is None:
            continue
        base_value = baseline.summary.get("ops", {}).get(name) if baseline else None
        row = GateRow(
            name=name, kind="operational", baseline=base_value, candidate=cand_value, verdict="pass"
        )
        if base_value is None:
            row.verdict = "new" if baseline else "pass"
        elif max(cand_value, base_value) < ops_gate.ignore_below:
            row.verdict, row.note = "skipped", f"both under {ops_gate.ignore_below:g}"
        else:
            row.delta = round(cand_value - base_value, 6)
            increase_pct = (cand_value - base_value) / base_value * 100 if base_value else float("inf")
            if increase_pct > ops_gate.max_increase_pct:
                row.verdict = "regressed"
                row.note = f"+{increase_pct:.0f}% (tolerance {ops_gate.max_increase_pct:g}%)"
            elif increase_pct < -ops_gate.max_increase_pct:
                row.verdict = "improved"
        report.rows.append(row)
    return report
