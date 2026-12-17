"""Shared fixtures.

Database tests need PostgreSQL. Point EVALS_TEST_DATABASE_URL at a scratch
database (CI uses a service container); without it those tests are skipped.
The schema is created through the real Alembic migration, then truncated
between tests.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlalchemy import text

from llm_evals.config import Settings
from llm_evals.db.models import Base
from llm_evals.db.session import downgrade, get_engine, session_factory, upgrade

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "datasets" / "ci-triage-v1.yaml"


@pytest.fixture
def settings() -> Settings:
    return Settings(provider="heuristic", database_url=os.environ.get("EVALS_TEST_DATABASE_URL", ""))


@pytest.fixture(scope="session")
def db_url() -> str:
    url = os.environ.get("EVALS_TEST_DATABASE_URL")
    if not url:
        pytest.skip("set EVALS_TEST_DATABASE_URL to run database tests")
    downgrade(url)
    upgrade(url)
    return url


@pytest.fixture
def sessions(db_url):
    tables = ", ".join(t.name for t in Base.metadata.sorted_tables)
    with get_engine(db_url).begin() as conn:
        conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))
    return session_factory(db_url)
