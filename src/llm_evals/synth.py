"""Synthetic CI history for demos and dashboard development.

Everything this module writes belongs to the repo `demo/shop-service` and is
generated from a fixed seed. It exists so the build-health views and the
dashboard have a realistic month of data to show before you have ingested
your own. It never writes model-quality data: eval numbers always come from
real eval runs.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete
from sqlalchemy.orm import Session

from .db import models as m

DEMO_REPO = "demo/shop-service"

TESTS = [
    ("tests.test_pagination", "test_page_count_partial_last_page"),
    ("tests.test_pagination", "test_page_count_exact_multiple"),
    ("tests.test_pagination", "test_paginate_returns_requested_page"),
    ("tests.test_pricing", "test_known_coupon_is_applied"),
    ("tests.test_pricing", "test_checkout_without_coupon"),
    ("tests.test_cart", "test_add_item"),
    ("tests.test_cart", "test_remove_item"),
    ("tests.test_cart", "test_totals_round_half_even"),
    ("tests.test_ws", "test_reconnect"),
    ("tests.test_ws", "test_heartbeat"),
    ("tests.test_search", "test_ranking_is_stable"),
    ("tests.test_search", "test_empty_query"),
]
FLAKY = ("tests.test_ws", "test_reconnect")
REGRESSED = ("tests.test_pagination", "test_page_count_exact_multiple")


def seed_demo(session: Session, *, days: int = 30, seed: int = 7, now: datetime | None = None) -> int:
    """Replace the demo repo's history with `days` of generated builds. Returns the number of builds."""
    rng = random.Random(seed)
    now = now or datetime.now(UTC)
    session.execute(delete(m.CIBuild).where(m.CIBuild.repo == DEMO_REPO))

    incident_day = max(1, days - 9)  # a regression that keeps main red for several builds
    count = 0
    for day in range(days):
        date = (now - timedelta(days=days - 1 - day)).replace(hour=8, minute=0, second=0, microsecond=0)
        builds_today = rng.randint(8, 14)
        red_streak = rng.randint(4, 6) if day == incident_day else 0
        for i in range(builds_today):
            started = date + timedelta(minutes=i * (600 // builds_today) + rng.randint(0, 20))
            if started > now:
                continue
            sha = f"{rng.getrandbits(160):040x}"
            failing: set[tuple[str, str]] = set()
            category: str | None = None
            if i < red_streak:
                failing.add(REGRESSED)
                category = "test_failure"
            elif rng.random() < 0.10:
                failing.add(FLAKY)
                category = "flaky_test"
            infra = not failing and rng.random() < 0.03
            if infra:
                category = "infrastructure"

            count += _add_build(session, rng, started, sha, failing, infra, category, day)
            if FLAKY in failing and REGRESSED not in failing:
                # A re-run of the same commit passes: this is what makes the test measurably flaky.
                count += _add_build(
                    session, rng, started + timedelta(minutes=9), sha, set(), False, None, day
                )
    return count


def _add_build(
    session: Session,
    rng: random.Random,
    started: datetime,
    sha: str,
    failing: set[tuple[str, str]],
    infra: bool,
    category: str | None,
    day: int,
) -> int:
    failed = bool(failing) or infra
    build = m.CIBuild(
        external_id=f"demo-{sha[:10]}-{int(started.timestamp())}",
        repo=DEMO_REPO,
        branch="main",
        commit_sha=sha,
        workflow="ci",
        status="failure" if failed else "success",
        started_at=started,
        duration_s=round(max(60.0, rng.gauss(230 + day * 1.5, 35) * (0.4 if infra else 1.0)), 1),
        # Roughly a quarter of failures are left untriaged, as they would be in a real rollout.
        failure_category=category if failed and rng.random() < 0.75 else None,
    )
    session.add(build)
    session.flush()
    if not infra:  # an infrastructure failure dies before tests report
        session.add_all(
            m.CITestResult(
                build_id=build.id,
                suite=suite,
                test_name=name,
                status="failed" if (suite, name) in failing else "passed",
                duration_s=round(abs(rng.gauss(0.4, 0.2)), 3),
                message="assert 3 == 2" if (suite, name) in failing and (suite, name) == REGRESSED else None,
            )
            for suite, name in TESTS
        )
    return 1
