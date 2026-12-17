"""Build-health instrumentation: load CI results into PostgreSQL.

Call `llm-evals ingest-junit` at the end of every CI job (see
`.github/workflows/ci.yml`). Each call records one build and its test results;
the reporting views turn those rows into health, flakiness and recovery metrics.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy.orm import Session

from .db import models as m
from .junit import parse_junit


def ingest_junit(
    session: Session,
    xml_text: str,
    *,
    repo: str,
    branch: str,
    commit_sha: str,
    workflow: str = "ci",
    external_id: str | None = None,
    started_at: datetime | None = None,
    duration_s: float | None = None,
    status: str | None = None,
    failure_category: str | None = None,
) -> m.CIBuild:
    """Record one build from a JUnit XML report. Status defaults to what the tests say."""
    report = parse_junit(xml_text)
    failed = report["failed"] + report["error"]
    build = m.CIBuild(
        external_id=external_id,
        repo=repo,
        branch=branch,
        commit_sha=commit_sha,
        workflow=workflow,
        status=status or ("failure" if failed else "success"),
        started_at=started_at or datetime.now(UTC),
        duration_s=duration_s
        if duration_s is not None
        else round(sum(t["duration_s"] for t in report["tests"]), 3),
        failure_category=failure_category,
    )
    session.add(build)
    session.flush()
    session.add_all(
        m.CITestResult(
            build_id=build.id,
            suite=t["suite"],
            test_name=t["name"],
            status=t["status"],
            duration_s=t["duration_s"],
            message=(t["message"] or "")[:2000] or None,
        )
        for t in report["tests"]
    )
    return build
