"""Streamlit dashboard over the PostgreSQL reporting views.

    llm-evals dashboard            # or: streamlit run src/llm_evals/dashboard.py

Every chart reads one view from `core/db/views.py`; no metric is defined here.
Each chart has its data table underneath, so nothing is readable by colour alone.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st
from sqlalchemy import text

from llm_evals.config import get_settings
from llm_evals.db.session import get_engine

BLUE = "#257de0"
# Colour follows the entity: a category keeps its colour whatever else is on screen.
CATEGORY_COLORS = {
    "test_failure": "#257de0",
    "infrastructure": "#f47230",
    "flaky_test": "#00b894",
    "dependency": "#f2a600",
    "build_error": "#ee7fac",
    "timeout": "#008a17",
    "lint": "#6a4ce2",
    "untriaged": "#9c9c9c",
}


@st.cache_data(ttl=30)
def query(sql: str, **params: object) -> pd.DataFrame:
    with get_engine(get_settings().database_url).connect() as conn:
        return pd.read_sql(text(sql), conn, params=params)


def _scale(mapping: dict[str, str]) -> alt.Scale:
    return alt.Scale(domain=list(mapping), range=list(mapping.values()))


def line(df: pd.DataFrame, x: str, y: str, title: str, fmt: str = ".0%") -> alt.Chart:
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:T", title=None),
        y=alt.Y(f"{y}:Q", title=title, axis=alt.Axis(format=fmt)),
        tooltip=[alt.Tooltip(f"{x}:T"), alt.Tooltip(f"{y}:Q", format=fmt, title=title)],
    )
    return (
        base.mark_line(color=BLUE, strokeWidth=2) + base.mark_point(color=BLUE, size=50, filled=True)
    ).properties(height=260)


def stacked(df: pd.DataFrame, x: str, y: str, color: str, colors: dict[str, str], title: str) -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_bar(stroke="white", strokeWidth=1)
        .encode(
            x=alt.X(f"{x}:T", title=None),
            y=alt.Y(f"sum({y}):Q", title=title),
            color=alt.Color(f"{color}:N", scale=_scale(colors), legend=alt.Legend(title=None, orient="top")),
            tooltip=[alt.Tooltip(f"{x}:T"), f"{color}:N", alt.Tooltip(f"sum({y}):Q", title=title)],
        )
        .properties(height=260)
    )


def hbar(df: pd.DataFrame, label: str, value: str, title: str, fmt: str = ",.0f") -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_bar(color=BLUE, cornerRadiusEnd=4, size=16)
        .encode(
            y=alt.Y(f"{label}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=380)),
            x=alt.X(f"{value}:Q", title=title, axis=alt.Axis(format=fmt)),
            tooltip=[f"{label}:N", alt.Tooltip(f"{value}:Q", format=fmt, title=title)],
        )
        .properties(height=max(120, 28 * len(df) + 40))
    )


def show(chart: alt.Chart, df: pd.DataFrame) -> None:
    st.altair_chart(chart, width="stretch")
    with st.expander("Data"):
        st.dataframe(df, width="stretch", hide_index=True)


def build_health(days: int) -> None:
    daily = query(
        """SELECT day, sum(builds)::int AS builds, sum(failures)::int AS failures,
                  (1 - sum(failures)::float / sum(builds)) AS success_rate
           FROM v_build_health_daily WHERE day >= current_date - :days GROUP BY day ORDER BY day""",
        days=days,
    )
    if daily.empty:
        st.info(
            "No builds yet. Run `llm-evals seed-demo` or ingest JUnit reports with `llm-evals ingest-junit`."
        )
        return
    recovery = query(
        """SELECT repo, branch, broke_at, recovered_at, minutes_to_recover::float AS minutes_to_recover
           FROM v_recovery_times WHERE broke_at >= current_date - :days ORDER BY broke_at DESC""",
        days=days,
    )
    flaky = query("SELECT count(*) AS n FROM v_flaky_tests")
    builds, failures = int(daily.builds.sum()), int(daily.failures.sum())
    recovered = recovery.minutes_to_recover.dropna()
    a, b, c, d = st.columns(4)
    a.metric("Builds", f"{builds:,}")
    b.metric("Success rate", f"{1 - failures / builds:.1%}")
    c.metric("Median time to recover", f"{recovered.median():.0f} min" if len(recovered) else "n/a")
    d.metric("Flaky tests", int(flaky.n.iloc[0]))

    st.subheader("Build success rate per day")
    show(line(daily, "day", "success_rate", "Success rate"), daily)

    categories = query(
        """SELECT day, category, sum(failures)::int AS failures
           FROM v_failure_categories_daily WHERE day >= current_date - :days GROUP BY 1, 2 ORDER BY 1""",
        days=days,
    )
    st.subheader("Failed builds by triage category")
    show(stacked(categories, "day", "failures", "category", CATEGORY_COLORS, "Failed builds"), categories)

    st.subheader("Red-branch incidents")
    st.dataframe(recovery, width="stretch", hide_index=True)


def tests(days: int) -> None:
    failing = query(
        """SELECT suite || '::' || test_name AS test, sum(failures)::int AS failures, sum(runs)::int AS runs,
                  sum(failures)::float / sum(runs) AS failure_rate
           FROM v_test_failure_trends WHERE day >= current_date - :days
           GROUP BY 1 HAVING sum(failures) > 0 ORDER BY 2 DESC LIMIT 15""",
        days=days,
    )
    st.subheader("Most-failing tests")
    if failing.empty:
        st.info("No failing tests in this window.")
    else:
        show(hbar(failing, "test", "failures", "Failures"), failing)
    st.subheader("Flaky tests (passed and failed on the same commit)")
    st.dataframe(
        query(
            """SELECT suite || '::' || test_name AS test, flaky_commits, commits_seen, flake_rate::float AS flake_rate, last_flaked_at
               FROM v_flaky_tests ORDER BY flaky_commits DESC"""
        ),
        width="stretch",
        hide_index=True,
    )


def model_quality() -> None:
    quality = query(
        """SELECT label, model, prompt_version, dataset, metric, mean_value::float AS mean_value, n_cases, is_baseline, started_at
           FROM v_model_quality ORDER BY started_at"""
    )
    if quality.empty:
        st.info("No eval runs yet. Run `llm-evals run --dataset datasets/ci-triage-v1.yaml`.")
        return
    metric = st.selectbox(
        "Metric",
        sorted(quality.metric.unique()),
        index=sorted(quality.metric.unique()).index("triage_accuracy")
        if "triage_accuracy" in set(quality.metric)
        else 0,
    )
    selected = quality[quality.metric == metric].copy()
    selected["run"] = (
        selected.label
        + selected.is_baseline.map({True: "  (baseline)", False: ""})
        + "  "
        + selected.started_at.dt.strftime("%m-%d %H:%M")
    )
    st.subheader(f"{metric} by eval run")
    show(hbar(selected, "run", "mean_value", metric, ".0%"), selected.drop(columns=["run"]))
    st.subheader("Eval runs")
    st.dataframe(
        query(
            """SELECT label, model, prompt_version, workflow, cases, passed, pass_rate::float AS pass_rate, errors,
                      p50_latency_ms, p95_latency_ms, total_cost_usd::float AS total_cost_usd, is_baseline, started_at
               FROM v_eval_run_summary ORDER BY started_at DESC"""
        ),
        width="stretch",
        hide_index=True,
    )


def llm_ops(days: int) -> None:
    ops = query(
        """SELECT day, provider, model, stage, source, calls::int AS calls, failed_attempts::int AS failed_attempts,
                  p50_latency_ms, p95_latency_ms, input_tokens::bigint AS input_tokens,
                  output_tokens::bigint AS output_tokens, cost_usd::float AS cost_usd
           FROM v_llm_ops_daily WHERE day >= current_date - :days ORDER BY day""",
        days=days,
    )
    if ops.empty:
        st.info("No model calls recorded yet. Run `llm-evals run --dataset datasets/ci-triage-v1.yaml`.")
        return
    a, b, c, d = st.columns(4)
    a.metric("Model calls", f"{int(ops.calls.sum()):,}")
    b.metric("Failed attempts", f"{int(ops.failed_attempts.sum()):,}")
    c.metric("Tokens", f"{int(ops.input_tokens.sum() + ops.output_tokens.sum()):,}")
    d.metric("Estimated cost", f"${ops.cost_usd.sum():.4f}")

    by_model = ops.groupby("model", as_index=False).agg(cost_usd=("cost_usd", "sum"), calls=("calls", "sum"))
    st.subheader("Estimated cost by model (USD)")
    show(hbar(by_model, "model", "cost_usd", "Cost (USD)", "$.4f"), by_model)

    by_stage = ops.groupby("stage", as_index=False).agg(
        p95_latency_ms=("p95_latency_ms", "max"), calls=("calls", "sum")
    )
    st.subheader("Worst daily p95 model latency by stage (ms)")
    show(hbar(by_stage, "stage", "p95_latency_ms", "p95 latency (ms)", ",.1f"), by_stage)


def main() -> None:
    st.set_page_config(page_title="llm-evals", layout="wide")
    st.title("llm-evals")
    st.caption(
        "Build health, test failures, model quality and model operations, from one PostgreSQL database."
    )
    days = st.sidebar.slider("Window (days)", 7, 90, 30)
    tabs = st.tabs(["Build health", "Tests", "Model quality", "LLM operations"])
    with tabs[0]:
        build_health(days)
    with tabs[1]:
        tests(days)
    with tabs[2]:
        model_quality()
    with tabs[3]:
        llm_ops(days)


main()
