"""Markdown reports: one eval run, a baseline comparison, and engineering health.

Markdown renders in pull-request comments, job summaries and terminals, which
is where these get read.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import Connection, text

from .regression import GateReport
from .runner import RunExport

_VERDICT = {
    "pass": "pass",
    "improved": "improved",
    "regressed": "**REGRESSED**",
    "below_min": "**BELOW FLOOR**",
    "new": "new",
    "skipped": "skipped",
}


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    def cell(value: Any) -> str:
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:.3f}" if abs(value) < 100 else f"{value:,.0f}"
        return str(value).replace("|", "\\|")

    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def render_run(export: RunExport) -> str:
    s = export.summary
    out = [
        f"# Eval run: {export.label}",
        "",
        f"- dataset `{export.dataset}` v{export.dataset_version} (`{export.dataset_hash}`), workflow `{export.workflow}`",
        f"- provider `{export.provider}`, model `{export.model}`, prompts `{export.prompt_version}`, commit `{export.git_sha or 'n/a'}`",
        f"- **{s['passed']}/{s['cases']} cases passed** ({s['pass_rate']:.0%}), {s['errors']} errored",
        "",
        "## Quality",
        "",
        _table(
            ["metric", "mean", "95% CI", "n"],
            [
                [name, v["mean"], f"{v['ci_low']:.2f} - {v['ci_high']:.2f}", v["n"]]
                for name, v in s["metrics"].items()
            ],
        ),
        "",
        "## Cost and latency",
        "",
        _table(["measure", "value"], [[k, v] for k, v in s["ops"].items()]),
    ]
    wrong = [
        [cid, c.expected_category, c.predicted_category or "(none)", c.difficulty]
        for cid, c in sorted(export.cases.items())
        if c.scores.get("triage_accuracy") == 0.0
    ]
    if wrong:
        out += [
            "",
            "## Misclassified cases",
            "",
            _table(["case", "expected", "predicted", "difficulty"], wrong),
        ]
    failed = [
        [cid, ", ".join(k for k, v in c.scores.items() if v < 1.0) or "-", (c.error or "")[:80]]
        for cid, c in sorted(export.cases.items())
        if not c.passed
    ]
    if failed:
        out += ["", "## Failing cases", "", _table(["case", "metrics below 1.0", "error"], failed)]
    return "\n".join(out) + "\n"


def render_comparison(report: GateReport) -> str:
    verdict = "PASSED" if report.passed else "FAILED"
    out = [
        f"# Regression gate: {verdict}",
        "",
        f"candidate `{report.candidate_label}` vs baseline `{report.baseline_label or 'none'}`",
        "",
    ]
    out += [f"> warning: {w}" for w in report.warnings]
    rows = []
    for r in report.rows:
        ci = (
            f"{r.ci_low:+.2f} to {r.ci_high:+.2f}" if r.ci_low is not None and r.ci_high is not None else None
        )
        delta = f"{r.delta:+.3f}" if r.delta is not None else None
        rows.append([r.name, r.baseline, r.candidate, delta, ci, _VERDICT[r.verdict], r.note])
    out += [
        "",
        _table(["metric", "baseline", "candidate", "delta", "95% CI of delta", "verdict", "note"], rows),
    ]
    if report.regressed_cases:
        out += ["", "## Cases that got worse", ""]
        out += [f"- `{metric}`: {', '.join(cases)}" for metric, cases in report.regressed_cases.items()]
    return "\n".join(out) + "\n"


def _rows(conn: Connection, sql: str, **params: Any) -> list[list[Any]]:
    return [list(row) for row in conn.execute(text(sql), params)]


def render_health(conn: Connection, *, days: int = 14) -> str:
    """Engineering-health report straight from the reporting views."""
    overall = conn.execute(
        text(
            """SELECT coalesce(sum(builds), 0), coalesce(sum(failures), 0),
                      round(1 - coalesce(sum(failures), 0)::numeric / nullif(sum(builds), 0), 4)
               FROM v_build_health_daily WHERE day >= current_date - :days"""
        ),
        {"days": days},
    ).one()
    mttr = conn.execute(
        text(
            """SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY minutes_to_recover), count(*)
               FROM v_recovery_times WHERE recovered_at IS NOT NULL AND broke_at >= current_date - :days"""
        ),
        {"days": days},
    ).one()
    out = [
        f"# Engineering health: last {days} days",
        "",
        f"- **{overall[0]} builds**, {overall[1]} failed, success rate **{float(overall[2] or 0):.1%}**",
        f"- median time to recover a red branch: **{float(mttr[0]):.0f} min** over {mttr[1]} incident(s)"
        if mttr[0] is not None
        else "- no recovered incidents in this window",
        "",
        "## Failures by category",
        "",
        _table(
            ["category", "failures"],
            _rows(
                conn,
                "SELECT category, sum(failures) FROM v_failure_categories_daily WHERE day >= current_date - :days GROUP BY 1 ORDER BY 2 DESC",
                days=days,
            ),
        ),
        "",
        "## Most-failing tests",
        "",
        _table(
            ["test", "failures", "runs", "failure rate"],
            _rows(
                conn,
                """SELECT suite || '::' || test_name, sum(failures), sum(runs), round(sum(failures)::numeric / sum(runs), 3)::float
                   FROM v_test_failure_trends WHERE day >= current_date - :days
                   GROUP BY 1 HAVING sum(failures) > 0 ORDER BY 2 DESC LIMIT 10""",
                days=days,
            ),
        ),
        "",
        "## Flaky tests (passed and failed on the same commit)",
        "",
        _table(
            ["test", "flaky commits", "commits seen", "flake rate"],
            _rows(
                conn,
                "SELECT suite || '::' || test_name, flaky_commits, commits_seen, flake_rate::float FROM v_flaky_tests ORDER BY flaky_commits DESC LIMIT 10",
            ),
        ),
        "",
        "## Model operations",
        "",
        _table(
            ["model", "stage", "source", "calls", "failure rate", "p50 ms", "p95 ms", "cost USD"],
            _rows(
                conn,
                """SELECT model, stage, source, sum(calls), round(sum(failed_attempts)::numeric / sum(calls), 3)::float,
                          round(avg(p50_latency_ms)::numeric, 1)::float, round(max(p95_latency_ms)::numeric, 1)::float,
                          round(sum(cost_usd), 4)::float
                   FROM v_llm_ops_daily WHERE day >= current_date - :days GROUP BY 1, 2, 3 ORDER BY 4 DESC LIMIT 15""",
                days=days,
            ),
        ),
        "",
        "## Latest eval runs",
        "",
        _table(
            ["label", "model", "prompts", "workflow", "pass rate", "p95 ms", "cost USD", "baseline"],
            _rows(
                conn,
                """SELECT label, model, prompt_version, workflow, pass_rate::float, round(p95_latency_ms::numeric, 1)::float,
                          total_cost_usd::float, is_baseline
                   FROM v_eval_run_summary ORDER BY started_at DESC LIMIT 8""",
            ),
        ),
    ]
    return "\n".join(out) + "\n"
