"""PostgreSQL-backed behaviour: migrations, eval persistence, build-health views, reports, dashboard.

Skipped unless EVALS_TEST_DATABASE_URL is set.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import func, select, text
from typer.testing import CliRunner

from llm_evals.config import get_settings
from llm_evals.dataset import load_dataset
from llm_evals.db import models as m
from llm_evals.db.models import Base
from llm_evals.db.session import get_engine
from llm_evals.db.views import VIEWS
from llm_evals.ingest import ingest_junit
from llm_evals.regression import Gates, compare
from llm_evals.report import render_health
from llm_evals.runner import EvalRunner, load_export
from llm_evals.synth import DEMO_REPO, seed_demo

from .conftest import DATASET, ROOT


def test_migrations_produce_exactly_the_model_schema(db_url):
    with get_engine(db_url).connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
        views = set(conn.execute(text("SELECT viewname FROM pg_views WHERE schemaname = 'public'")).scalars())
    assert diff == [], "models and migrations have drifted; add an Alembic revision"
    assert views == set(VIEWS)


# ----------------------------------------------------------------------------- eval persistence


async def test_eval_runs_are_persisted_and_comparable_from_the_database(settings, sessions):
    dataset = load_dataset(DATASET)
    gates = Gates.load(settings.gates_file)
    base = await EvalRunner(
        settings.model_copy(update={"model": "heuristic-v1"}), dataset, sessions=sessions
    ).run(baseline=True)
    cand = await EvalRunner(
        settings.model_copy(update={"model": "heuristic-v0"}), dataset, sessions=sessions
    ).run()

    loaded_base, loaded_cand = load_export(sessions, "baseline"), load_export(sessions, cand.eval_run_id[:8])
    assert loaded_base.eval_run_id == base.eval_run_id
    assert loaded_base.metric_values("triage_accuracy") == base.metric_values("triage_accuracy")
    assert not compare(loaded_cand, loaded_base, gates).passed
    with pytest.raises(LookupError):
        load_export(sessions, "zzzz")

    with sessions() as s:
        assert (
            s.scalar(select(func.count()).select_from(m.EvalDataset)) == 1
        )  # both runs share one dataset row
        assert s.scalar(select(func.count()).select_from(m.EvalResult)) == 48
        calls = s.scalar(
            select(func.count()).select_from(m.LLMCall).where(m.LLMCall.eval_run_id == base.eval_run_id)
        )
        assert calls == sum(c.llm_calls for c in base.cases.values())  # every model call is a row
        quality = {
            (r.model, r.metric): float(r.mean_value)
            for r in s.execute(text("SELECT model, metric, mean_value FROM v_model_quality"))
        }
        expected = base.summary["metrics"]["triage_accuracy"]["mean"]
        assert quality[("heuristic-v1", "triage_accuracy")] == pytest.approx(expected, abs=1e-4)
        assert quality[("heuristic-v0", "triage_accuracy")] < quality[("heuristic-v1", "triage_accuracy")]
        summary = s.execute(
            text("SELECT cases, passed, workflow FROM v_eval_run_summary WHERE is_baseline")
        ).one()
        assert tuple(summary) == (24, base.summary["passed"], "two_step")
        ops = s.execute(text("SELECT DISTINCT source, stage FROM v_llm_ops_daily ORDER BY stage")).all()
        assert [tuple(r) for r in ops] == [("eval", "rca"), ("eval", "triage")]


# ----------------------------------------------------------------------------- build health

JUNIT = """<testsuite name="pytest" tests="3">
  <testcase classname="tests.test_a" name="test_ok" time="0.5"/>
  <testcase classname="tests.test_a" name="test_flaky" time="1.5">{failure}</testcase>
  <testcase classname="tests.test_a" name="test_skipped"><skipped/></testcase>
</testsuite>"""


def test_ingested_builds_drive_health_flakiness_and_recovery_views(sessions):
    t0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    builds = [  # (minutes after t0, sha, fails?)
        (0, "aaa", False),
        (10, "bbb", True),
        (20, "bbb", False),  # same commit passes on re-run -> flaky, and the branch recovers after 10 min
        (30, "ccc", True),
        (40, "ddd", True),
        (75, "eee", False),  # second incident lasts 45 min
    ]
    with sessions() as s:
        for minutes, sha, fails in builds:
            xml = JUNIT.format(failure='<failure message="boom">trace</failure>' if fails else "")
            build = ingest_junit(
                s,
                xml,
                repo="acme/orders",
                branch="main",
                commit_sha=sha,
                started_at=t0 + timedelta(minutes=minutes),
            )
            assert build.status == ("failure" if fails else "success") and build.duration_s == 2.0
        s.commit()
        day = s.execute(text("SELECT builds, failures, success_rate FROM v_build_health_daily")).one()
        assert (day.builds, day.failures, float(day.success_rate)) == (6, 3, 0.5)
        recoveries = s.execute(
            text("SELECT minutes_to_recover FROM v_recovery_times ORDER BY broke_at")
        ).scalars()
        assert [float(r) for r in recoveries] == [10.0, 45.0]
        flaky = s.execute(text("SELECT test_name, flaky_commits, commits_seen FROM v_flaky_tests")).all()
        assert [tuple(r) for r in flaky] == [("test_flaky", 1, 5)]
        trend = {
            r.test_name: (r.runs, r.failures)
            for r in s.execute(text("SELECT test_name, runs, failures FROM v_test_failure_trends"))
        }
        assert trend == {"test_ok": (6, 0), "test_flaky": (6, 3)}  # skipped results are excluded
        assert s.execute(text("SELECT category, failures FROM v_failure_categories_daily")).all() == [
            ("untriaged", 3)
        ]


def test_triage_log_command_classifies_a_failure_and_tags_the_build(sessions, db_url, tmp_path, monkeypatch):
    from llm_evals.cli import app

    with sessions() as s:
        ingest_junit(
            s,
            JUNIT.format(failure='<failure message="boom">trace</failure>'),
            repo="acme/orders",
            branch="main",
            commit_sha="abc",
            external_id="run-77",
        )
        s.commit()
    log = tmp_path / "log.txt"
    log.write_text("Error response from daemon: toomanyrequests: You have reached your pull rate limit.\n")
    monkeypatch.setenv("EVALS_DATABASE_URL", db_url)
    monkeypatch.setenv("EVALS_PROVIDER", "heuristic")
    get_settings.cache_clear()
    try:
        result = CliRunner().invoke(app, ["triage-log", str(log), "--external-id", "run-77"])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert "infrastructure" in result.output and "tagged 1 build" in result.output
    with sessions() as s:
        assert s.scalar(select(m.CIBuild.failure_category)) == "infrastructure"
        call = s.scalar(select(m.LLMCall))
        assert (call.stage, call.eval_run_id) == ("triage", None)  # ad-hoc calls are instrumented too
        assert s.execute(text("SELECT category FROM v_failure_categories_daily")).scalars().all() == [
            "infrastructure"
        ]


def test_demo_seed_is_deterministic_idempotent_and_reportable(sessions, db_url):
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    with sessions() as s:
        first = seed_demo(s, days=30, now=now)
        s.commit()
        second = seed_demo(s, days=30, now=now)
        s.commit()
        count = s.scalar(select(func.count()).select_from(m.CIBuild).where(m.CIBuild.repo == DEMO_REPO))
        assert first == second == count
        assert s.execute(text("SELECT test_name FROM v_flaky_tests")).scalars().all() == ["test_reconnect"]
    with get_engine(db_url).connect() as conn:
        report = render_health(conn, days=3650)
    assert "tests.test_ws::test_reconnect" in report and "success rate" in report


async def test_dashboard_renders_every_tab_without_errors(settings, sessions, db_url, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    with sessions() as s:
        seed_demo(s, days=14)
        s.commit()
    await EvalRunner(settings, load_dataset(DATASET), sessions=sessions).run()

    monkeypatch.setenv("EVALS_DATABASE_URL", db_url)
    get_settings.cache_clear()
    try:
        app = AppTest.from_file(str(ROOT / "src/llm_evals/dashboard.py"), default_timeout=60).run()
    finally:
        get_settings.cache_clear()
    assert not app.exception
    assert not app.info  # every tab had data to show
    labels = {metric.label for metric in app.metric}
    assert {"Builds", "Success rate", "Flaky tests", "Model calls", "Estimated cost"} <= labels
