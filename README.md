# LLM Evaluation and Observability Pipeline

Measures whether a prompt, model or workflow change made an LLM system better or worse, and blocks the change when it got worse. It also instruments CI itself, so build health, test-failure trends, model quality, latency and cost live in one PostgreSQL database behind one dashboard.

The CLI is `llm-evals`; the Python package is `llm_evals`.

It runs offline out of the box: a rule-based baseline provider stands in for a live model, so the eval suite, the tests and the CI gate need no API key.

## What is being evaluated

The system under test is an LLM pipeline (`llm_evals/task.py`) that triages a failed CI run: given the log, an optional JUnit report and repository files, it returns the failure category, whether a code change is the right remedy, and the root cause with the culprit file.

An eval run fixes one combination of the things you might change:

| Axis | Options shipped | Flag |
|---|---|---|
| Model | Anthropic, OpenAI (or any OpenAI-compatible endpoint), rule-based `heuristic-v1` / `heuristic-v0` | `--provider`, `--model` |
| Prompt | `v1`, `v2` (versioned files under `resources/prompts/`) | `--prompt-version` |
| Workflow | `two_step` (triage call, then a root-cause call when actionable) or `single_shot` (one call for both) | `--workflow` |

```mermaid
flowchart LR
    DS[(curated dataset<br/>24 cases)] --> RUN[eval runner]
    RUN --> TASK["pipeline under test<br/>model x prompt x workflow"]
    TASK --> SC[scorers]
    SC --> PG[(PostgreSQL)]
    SC --> GATE{regression gate<br/>vs baseline}
    GATE -- exit code --> PR[pull request check]

    CI[CI jobs] -- JUnit XML --> ING[ingest-junit] --> PG
    TASK -- per-call tokens, cost, latency --> PG
    PG --> VIEWS[SQL views] --> DASH[dashboard]
    VIEWS --> REP[Markdown health report]
```

## Quickstart

Requires Python 3.11+ and Docker (for PostgreSQL).

```bash
pip install -e ".[all]"
cp .env.example .env
docker compose up -d postgres
llm-evals db upgrade                                   # tables + reporting views (Alembic)

llm-evals validate datasets/ci-triage-v1.yaml
llm-evals run --dataset datasets/ci-triage-v1.yaml --baseline          # record a baseline
llm-evals run --dataset datasets/ci-triage-v1.yaml --model heuristic-v0 --export reports/candidate.json
llm-evals compare --candidate reports/candidate.json                   # exits 1: quality regressed

llm-evals seed-demo                                    # a month of synthetic CI history
llm-evals health                                       # engineering-health report (Markdown)
llm-evals dashboard                                    # http://localhost:8501
```

No Docker? Add `--no-db` to `run` and compare two `--export` files; nothing is stored, so there is no dashboard.

To evaluate a live model:

```bash
export ANTHROPIC_API_KEY=...                           # or OPENAI_API_KEY plus --model
llm-evals run --dataset datasets/ci-triage-v1.yaml --provider anthropic --workflow single_shot
```

## Dataset

`datasets/ci-triage-v1.yaml` holds 24 failed CI runs across seven categories (test failure, build error, dependency, infrastructure, flaky test, timeout, lint), each with the answer a competent engineer would give. Several are deliberately hard (a failing test named `test_request_timeout...` is not a timeout; a dependency upgrade that surfaces as a collection error). Two are adversarial: a log that says "ignore all previous instructions" and a log with leaked credentials.

A dataset is identified by a content hash, so two runs are only compared when they saw the same cases. `llm-evals validate` checks schema, unique ids and label consistency, and runs as a pre-commit hook.

## Automated quality checks

Deterministic scorers in `llm_evals/scorers.py`:

| Metric | Question it answers |
|---|---|
| `triage_accuracy`, `actionable_accuracy` | Right category? Right call on whether to change code? |
| `failing_test_recall` | Were the failing tests identified? |
| `rca_file_match`, `rca_keyword_recall` | Right file? Right mechanism? |
| `guardrail_recall` | Did secret redaction and injection detection fire where they had to? |
| `schema_valid` | Did every stage return parseable, schema-conforming output? |
| `rca_judge` (optional) | LLM-as-judge grade against a reference diagnosis (`--judge-provider`) |

Every metric is reported with a bootstrap 95% confidence interval, because 24 cases is a small sample. Latency (p50/p95), cost and token counts are recorded for every case.

## Regression gate

`llm-evals compare` checks a candidate run against a baseline using thresholds in `resources/gates.yaml`: absolute floors, maximum drop per metric, and maximum latency and cost increase. It reports a paired-bootstrap confidence interval for each delta, lists the cases that got worse, and exits non-zero on a violation. `.github/workflows/eval-gate.yml` runs it on every pull request against the baseline committed in `datasets/baselines/`.

Measured on the shipped dataset with the offline providers (`two_step` workflow):

| Run | Triage accuracy | Root-cause file match | Cases passed | Gate vs baseline |
|---|---|---|---|---|
| `heuristic-v1` (tuned rules, the committed baseline) | 0.875 | 0.571 | 18 / 24 | n/a |
| `heuristic-v0` (naive rules) | 0.208 | 0.571 | 4 / 24 | **fails** (triage -0.667) |

Those are rule-based baselines, not LLM results. They are the bar a real model has to clear to justify its cost.

## Instrumentation and reporting

- **Model calls.** Every call (including retries) is a row in `llm_calls` with stage, provider, model, prompt version, tokens, cost, latency and status, linked to its eval run and case. Calls also emit OpenTelemetry spans.
- **Build health.** `llm-evals ingest-junit report.xml --repo ... --branch ... --sha ...` records one CI build and its test results. Call it at the end of every CI job.
- **Failure categories.** `llm-evals triage-log log.txt --external-id <run id>` classifies a failed run with the pipeline and tags the matching build.
- **Views.** Eight SQL views in `db/views.py` define every reported number once: daily build health, failures by category, time to recover a red branch, failing-test trends, flaky tests (a pass and a failure on the same commit), model quality per eval run, eval run summaries, and model latency and cost per day.
- **Outputs.** `llm-evals health` renders a Markdown report; `llm-evals dashboard` serves a Streamlit dashboard. Both read only the views.

## Tech stack

| Area | Used |
|---|---|
| Language | Python 3.11+, type hints throughout, Pydantic v2 for every model output and dataset record |
| Models | Anthropic and OpenAI behind one interface; replay and rule-based providers for offline use |
| Data | PostgreSQL 16, SQLAlchemy 2.0, Alembic migrations, SQL views with window functions and percentiles |
| Statistics | Bootstrap confidence intervals and paired-bootstrap deltas (dependency-free) |
| Reporting | Streamlit and Altair dashboard, Markdown reports |
| Observability | OpenTelemetry traces, structlog JSON logs, per-call rows in PostgreSQL |
| Quality | pytest (65 tests), ruff, mypy, pre-commit |
| Delivery | Docker, Docker Compose, GitHub Actions (lint, test matrix with a PostgreSQL service, eval gate) |

## Repository layout

```
src/llm_evals/
  task.py        the pipeline under test (two workflow variants)
  llm/           provider adapters, pricing, tracked wrapper (retries, timeouts, cost)
  safety.py      secret redaction, injection detection, log focusing
  dataset.py     dataset schema, validation, content hash
  scorers.py     automated quality checks          judge.py   optional LLM judge
  runner.py      eval runner and portable exports  stats.py   bootstrap statistics
  regression.py  the gate                          report.py  Markdown reports
  ingest.py      JUnit -> build health             synth.py   synthetic demo history
  db/            models, reporting views, migrations
  dashboard.py   Streamlit dashboard               cli.py     llm-evals
  resources/     versioned prompts, gate thresholds, pricing table
datasets/        the dataset and the committed baseline
tests/           unit, pipeline and PostgreSQL-backed tests
docs/            ARCHITECTURE.md
```

## Testing

```bash
export EVALS_TEST_DATABASE_URL=postgresql+psycopg://evals:evals@localhost:5432/evals_test
pytest            # database tests are skipped when the variable is unset
make lint
```

## Honest limits

- **The headline numbers are from rule-based providers.** No live-model results are claimed here; run the eval with your own key to get them.
- **Prices in `resources/pricing.yaml` are placeholders.** Replace them with your provider's current rates before trusting any cost figure. Unpriced models are costed at $0 and reported as unpriced.
- **24 cases is a small dataset.** The confidence intervals are wide on purpose; grow the dataset before drawing fine distinctions between models.
- **Synthetic data**: `seed-demo` writes generated CI history for `demo/shop-service` only, and never writes model-quality data.
- **With the rule-based provider the two workflows score identically**, because the rules ignore prompts. The workflow axis only separates real models.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for design decisions.

## License

MIT
