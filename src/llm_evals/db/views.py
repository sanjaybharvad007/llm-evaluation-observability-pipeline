"""Reporting views.

Every dashboard panel and report section reads from one of these views, so the
metric definitions live in exactly one place and are covered by tests.
"""

from __future__ import annotations

from sqlalchemy import Connection, text

VIEWS: dict[str, str] = {
    # ------------------------------------------------------------- build health
    "v_build_health_daily": """
        SELECT date_trunc('day', started_at)::date                      AS day,
               repo,
               count(*)                                                 AS builds,
               count(*) FILTER (WHERE status = 'failure')               AS failures,
               round(avg((status = 'success')::int)::numeric, 4)        AS success_rate,
               percentile_cont(0.5)  WITHIN GROUP (ORDER BY duration_s) AS p50_duration_s,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY duration_s) AS p95_duration_s
        FROM ci_builds
        GROUP BY 1, 2
    """,
    "v_failure_categories_daily": """
        SELECT date_trunc('day', started_at)::date        AS day,
               repo,
               coalesce(failure_category, 'untriaged')    AS category,
               count(*)                                   AS failures
        FROM ci_builds
        WHERE status = 'failure'
        GROUP BY 1, 2, 3
    """,
    # Mean-time-to-recovery input: each time a branch goes red, when did it next go green?
    "v_recovery_times": """
        WITH ordered AS (
            SELECT repo, branch, started_at, status,
                   lag(status) OVER (PARTITION BY repo, branch ORDER BY started_at) AS prev_status
            FROM ci_builds
            WHERE status IN ('success', 'failure')
        ),
        breaks AS (
            SELECT repo, branch, started_at AS broke_at
            FROM ordered
            WHERE status = 'failure' AND prev_status IS DISTINCT FROM 'failure'
        )
        SELECT b.repo, b.branch, b.broke_at, r.recovered_at,
               round((extract(epoch FROM r.recovered_at - b.broke_at) / 60.0)::numeric, 1) AS minutes_to_recover
        FROM breaks b
        LEFT JOIN LATERAL (
            SELECT min(c.started_at) AS recovered_at
            FROM ci_builds c
            WHERE c.repo = b.repo AND c.branch = b.branch
              AND c.status = 'success' AND c.started_at > b.broke_at
        ) r ON true
    """,
    # ------------------------------------------------------------- test failures
    "v_test_failure_trends": """
        SELECT date_trunc('day', b.started_at)::date                             AS day,
               b.repo, t.suite, t.test_name,
               count(*)                                                          AS runs,
               count(*) FILTER (WHERE t.status IN ('failed', 'error'))           AS failures,
               round(avg((t.status IN ('failed', 'error'))::int)::numeric, 4)    AS failure_rate
        FROM ci_test_results t
        JOIN ci_builds b ON b.id = t.build_id
        WHERE t.status <> 'skipped'
        GROUP BY 1, 2, 3, 4
    """,
    # A test is flaky on a commit when the same SHA produced both a pass and a failure.
    "v_flaky_tests": """
        WITH per_commit AS (
            SELECT b.repo, t.suite, t.test_name, b.commit_sha,
                   bool_or(t.status = 'passed')              AS any_pass,
                   bool_or(t.status IN ('failed', 'error'))  AS any_fail,
                   max(b.started_at)                         AS last_seen
            FROM ci_test_results t
            JOIN ci_builds b ON b.id = t.build_id
            WHERE t.status <> 'skipped'
            GROUP BY 1, 2, 3, 4
        )
        SELECT repo, suite, test_name,
               count(*)                                              AS commits_seen,
               count(*) FILTER (WHERE any_pass AND any_fail)         AS flaky_commits,
               round(count(*) FILTER (WHERE any_pass AND any_fail)::numeric / count(*), 4) AS flake_rate,
               max(last_seen) FILTER (WHERE any_pass AND any_fail)   AS last_flaked_at
        FROM per_commit
        GROUP BY 1, 2, 3
        HAVING count(*) FILTER (WHERE any_pass AND any_fail) > 0
    """,
    # ------------------------------------------------------------- model quality
    "v_model_quality": """
        SELECT r.id AS eval_run_id, r.label, r.provider, r.model, r.prompt_version, r.workflow,
               d.name AS dataset, d.version AS dataset_version,
               r.is_baseline, r.started_at,
               s.metric,
               round(avg(s.value)::numeric, 4) AS mean_value,
               count(*)                        AS n_cases
        FROM eval_scores s
        JOIN eval_runs r     ON r.id = s.eval_run_id
        JOIN eval_datasets d ON d.id = r.dataset_id
        GROUP BY r.id, d.name, d.version, s.metric
    """,
    "v_eval_run_summary": """
        SELECT r.id AS eval_run_id, r.label, r.provider, r.model, r.prompt_version, r.workflow,
               r.is_baseline, r.started_at,
               count(e.id)                                                  AS cases,
               count(e.id) FILTER (WHERE e.passed)                          AS passed,
               round(avg(e.passed::int)::numeric, 4)                        AS pass_rate,
               count(e.id) FILTER (WHERE e.error IS NOT NULL)               AS errors,
               percentile_cont(0.5)  WITHIN GROUP (ORDER BY e.latency_ms)   AS p50_latency_ms,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY e.latency_ms)   AS p95_latency_ms,
               round(coalesce(sum(e.cost_usd), 0)::numeric, 6)              AS total_cost_usd,
               coalesce(sum(e.input_tokens + e.output_tokens), 0)           AS total_tokens
        FROM eval_runs r
        LEFT JOIN eval_results e ON e.eval_run_id = r.id
        GROUP BY r.id
    """,
    # ------------------------------------------------------------- LLM operations
    "v_llm_ops_daily": """
        SELECT date_trunc('day', created_at)::date                                           AS day,
               provider, model, stage,
               CASE WHEN eval_run_id IS NOT NULL THEN 'eval' ELSE 'adhoc' END                 AS source,
               count(*)                                                                      AS calls,
               count(*) FILTER (WHERE status <> 'ok')                                        AS failed_attempts,
               round(avg((status <> 'ok')::int)::numeric, 4)                                 AS failure_rate,
               percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE status = 'ok') AS p50_latency_ms,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE status = 'ok') AS p95_latency_ms,
               sum(input_tokens)                                                             AS input_tokens,
               sum(output_tokens)                                                            AS output_tokens,
               round(sum(cost_usd)::numeric, 6)                                              AS cost_usd
        FROM llm_calls
        GROUP BY 1, 2, 3, 4, 5
    """,
}


def create_views(conn: Connection) -> None:
    for name, body in VIEWS.items():
        conn.execute(text(f"CREATE OR REPLACE VIEW {name} AS {body}"))


def drop_views(conn: Connection) -> None:
    for name in reversed(list(VIEWS)):
        conn.execute(text(f"DROP VIEW IF EXISTS {name}"))
