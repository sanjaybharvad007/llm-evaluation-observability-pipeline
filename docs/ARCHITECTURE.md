# Architecture

## Design decisions

**Evaluate a real pipeline, not a prompt in isolation.** The system under test (`task.py`) includes everything a production call path has: input safety checks, prompt rendering, schema validation with a corrective retry, budgets, retries and timeouts. An eval that skips those measures something that never ships.

**Three axes, one run record.** Every eval run stores its provider, model, prompt version and workflow. Any two runs on the same dataset hash can be compared, so "did prompt v2 help?", "is the cheaper model good enough?" and "can we collapse two calls into one?" are the same operation.

**Deterministic scorers first, a judge second.** File match, keyword recall and schema validity are cheap, reproducible and safe to gate on. The LLM judge is opt-in, graded against a human-written reference, and its calls are excluded from the measured cost of the system under test.

**Small data needs intervals.** Each metric carries a bootstrap confidence interval, and run-to-run differences use a paired bootstrap over shared cases. The gate itself uses explicit thresholds (`gates.yaml`) so its behaviour is predictable; the interval tells a reviewer how much to trust a delta.

**Datasets are code.** Cases live in a reviewed YAML file, are validated in pre-commit, and are identified by a content hash that ignores formatting but not labels. Changing a label changes the hash, and the gate warns when candidate and baseline saw different data.

**Baselines are files.** A baseline is a `RunExport` JSON committed to the repository, so the CI gate needs no database and a baseline change is visible in a diff.

**Metrics are defined once, in SQL.** Reports and the dashboard only read views from `db/views.py`. The views are created by the migration and covered by tests with hand-computed expectations.

**Long-format scores.** `eval_scores` has one row per case and metric, so a new metric needs no migration and aggregates with plain SQL.

**Offline by default.** `HeuristicProvider` is a rule-based "model" that doubles as the baseline; `ReplayProvider` serves scripted responses in tests. Together they make the suite and the CI gate deterministic and free.

## Data model

```
eval_datasets 1--* eval_runs 1--* eval_results
                             1--* eval_scores      (case x metric)
                             1--* llm_calls        (eval_run_id is null for ad-hoc calls)
ci_builds 1--* ci_test_results
```

## Input safety

CI logs are untrusted and often contain credentials. Before any model call the pipeline redacts secret-shaped values (also in JUnit details and repository files), neutralises its own delimiters, and records instruction-like phrases as a finding. Those checks are part of what is evaluated: a case can require that a check fires (`expected.guardrail_rules`), and `guardrail_recall` has a floor of 1.0 in the gate.

Residual risk: novel secret formats are not matched. Treat redaction as a second line of defence after CI masking.

## Extending

- **A new model provider**: implement `LLMProvider.complete` (see `llm/base.py`) and register it in `make_provider`.
- **A new prompt version**: add `resources/prompts/v3/<stage>.md` for the stages you change (others fall back to v1), then `llm-evals run --prompt-version v3` and compare.
- **A new workflow**: add a branch in `TriagePipeline.run` and its name to `WORKFLOWS`.
- **A new metric**: add a scorer to `SCORERS` in `scorers.py` and, if it should gate, a line in `resources/gates.yaml`.
- **A new case**: add it to the dataset YAML, run `llm-evals validate`, and re-record the baseline in the same pull request.
- **A schema change**: edit the models, then `alembic revision --autogenerate -m "..."`. A test fails if models and migrations drift.
