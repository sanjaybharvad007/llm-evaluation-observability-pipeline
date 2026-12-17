"""`llm-evals` command line: run evals, gate regressions, instrument CI, report on health."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from sqlalchemy import update

from .config import Settings, get_settings
from .dataset import load_dataset
from .db import models as m
from .db.session import get_engine, session_factory, upgrade
from .ingest import ingest_junit
from .judge import Judge
from .llm import PriceBook, TrackedLLM, make_provider
from .prompts import PromptRegistry
from .recorder import Budget, DbRecorder, RunContext
from .regression import Gates, compare
from .report import render_comparison, render_health, render_run
from .runner import EvalRunner, RunExport, load_export
from .synth import DEMO_REPO, seed_demo
from .task import TaskInput, TriagePipeline
from .telemetry import setup_telemetry

app = typer.Typer(
    no_args_is_help=True, add_completion=False, help="LLM evaluation and observability pipeline."
)
db_app = typer.Typer(no_args_is_help=True, help="Database migrations.")
app.add_typer(db_app, name="db")
console = Console()


def _settings(**overrides: object) -> Settings:
    settings = get_settings().model_copy(update={k: v for k, v in overrides.items() if v is not None})
    setup_telemetry(log_json=settings.log_json, otel_console=settings.otel_console)
    return settings


def _emit(markdown: str, out: Path | None) -> None:
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown)
        console.print(f"[dim]wrote {out}[/]")
    else:
        console.print(Markdown(markdown))


def _load_ref(ref: str, settings: Settings) -> RunExport:
    """A run reference is a JSON export file, a run id (prefix), or `baseline`."""
    if Path(ref).is_file():
        return RunExport.model_validate_json(Path(ref).read_text())
    try:
        return load_export(session_factory(settings.database_url), ref)
    except LookupError as exc:
        raise typer.BadParameter(str(exc)) from exc


@db_app.command("upgrade")
def db_upgrade() -> None:
    """Create or migrate the PostgreSQL schema and reporting views."""
    upgrade(_settings().database_url)
    console.print("[green]database is up to date[/]")


@app.command()
def validate(dataset: Path) -> None:
    """Check a dataset file: schema, unique ids, consistent labels."""
    try:
        d = load_dataset(dataset)
    except ValueError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    by_category: dict[str, int] = {}
    for case in d.cases:
        by_category[case.expected.category.value] = by_category.get(case.expected.category.value, 0) + 1
    console.print(f"[green]ok[/] {d.name} v{d.version} ({d.content_hash}): {len(d.cases)} cases")
    console.print("  " + ", ".join(f"{k}={v}" for k, v in sorted(by_category.items())))


@app.command()
def run(
    dataset: Annotated[Path, typer.Option(help="Dataset file (.yaml or .jsonl).")],
    provider: Annotated[str | None, typer.Option(help="anthropic | openai | heuristic | replay")] = None,
    model: Annotated[str | None, typer.Option()] = None,
    prompt_version: Annotated[str | None, typer.Option(help="Prompt set, e.g. v1 or v2.")] = None,
    workflow: Annotated[str | None, typer.Option(help="two_step | single_shot")] = None,
    label: Annotated[str | None, typer.Option(help="Human-readable name for this run.")] = None,
    baseline: Annotated[
        bool, typer.Option("--baseline", help="Mark this run as the baseline in the database.")
    ] = False,
    export: Annotated[
        Path | None, typer.Option(help="Write the run as JSON (use as a committed baseline).")
    ] = None,
    report: Annotated[
        Path | None, typer.Option(help="Write a Markdown report here instead of printing it.")
    ] = None,
    no_db: Annotated[bool, typer.Option("--no-db", help="Do not persist to PostgreSQL.")] = False,
    concurrency: Annotated[int, typer.Option()] = 4,
    judge_provider: Annotated[
        str | None, typer.Option(help="Enable the LLM judge with this provider.")
    ] = None,
    judge_model: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Run the pipeline over a dataset, score every case, and store the results."""
    settings = _settings(provider=provider, model=model, prompt_version=prompt_version, workflow=workflow)
    judge = None
    if judge_provider:
        judge_settings = settings.model_copy(update={"provider": judge_provider, "model": judge_model or ""})
        judge = Judge(make_provider(judge_settings), PriceBook.load(settings.pricing_file))
    runner = EvalRunner(
        settings,
        load_dataset(dataset),
        label=label,
        sessions=None if no_db else session_factory(settings.database_url),
        judge=judge,
        concurrency=concurrency,
    )
    result = asyncio.run(runner.run(baseline=baseline))
    if export:
        export.parent.mkdir(parents=True, exist_ok=True)
        export.write_text(result.model_dump_json(indent=2) + "\n")
        console.print(f"[dim]exported {export}[/]")
    _emit(render_run(result), report)
    if not no_db:
        console.print(f"[dim]eval run id: {result.eval_run_id}[/]")


@app.command("compare")
def compare_cmd(
    candidate: Annotated[str, typer.Option(help="Export file or eval run id.")],
    baseline: Annotated[str, typer.Option(help="Export file, eval run id, or 'baseline'.")] = "baseline",
    gates: Annotated[
        Path | None, typer.Option(help="Gate thresholds (defaults to the packaged gates.yaml).")
    ] = None,
    report: Annotated[Path | None, typer.Option(help="Write the Markdown comparison here.")] = None,
) -> None:
    """Compare a run with a baseline. Exits 1 when a quality, latency or cost gate is violated."""
    settings = _settings()
    outcome = compare(
        _load_ref(candidate, settings),
        _load_ref(baseline, settings),
        Gates.load(gates or settings.gates_file),
    )
    _emit(render_comparison(outcome), report)
    if not outcome.passed:
        raise typer.Exit(1)


@app.command("ingest-junit")
def ingest_junit_cmd(
    report: Path,
    repo: Annotated[str, typer.Option()],
    branch: Annotated[str, typer.Option()],
    sha: Annotated[str, typer.Option()],
    workflow: Annotated[str, typer.Option(help="Name of the CI workflow.")] = "ci",
    external_id: Annotated[str | None, typer.Option(help="The CI system's run id.")] = None,
    status: Annotated[
        str | None, typer.Option(help="success | failure | cancelled (default: from tests)")
    ] = None,
    duration_s: Annotated[float | None, typer.Option()] = None,
) -> None:
    """Record one CI build and its test results from a JUnit XML report."""
    settings = _settings()
    with session_factory(settings.database_url)() as session:
        build = ingest_junit(
            session,
            report.read_text(),
            repo=repo,
            branch=branch,
            commit_sha=sha,
            workflow=workflow,
            external_id=external_id,
            status=status,
            duration_s=duration_s,
        )
        session.commit()
        console.print(f"recorded build {build.id}: {build.status}")


@app.command("triage-log")
def triage_log(
    log_file: Path,
    external_id: Annotated[
        str | None, typer.Option(help="CI run id of an ingested build; its failure category is updated.")
    ] = None,
    junit: Annotated[Path | None, typer.Option(help="JUnit XML report for the same run.")] = None,
    provider: Annotated[str | None, typer.Option()] = None,
    model: Annotated[str | None, typer.Option()] = None,
    no_db: Annotated[bool, typer.Option("--no-db")] = False,
) -> None:
    """Classify one failed CI log with the pipeline and, optionally, tag the matching build."""
    settings = _settings(provider=provider, model=model)
    sessions = None if no_db else session_factory(settings.database_url)
    ctx = RunContext(
        run_id="triage-log",
        budget=Budget(settings.max_llm_calls, settings.max_cost_usd),
        prompt_version=settings.prompt_version,
    )
    if sessions:
        ctx.recorder = DbRecorder(sessions)
    llm = TrackedLLM(make_provider(settings), ctx, PriceBook.load(settings.pricing_file))
    task = TaskInput(log=log_file.read_text(errors="replace"), junit=junit.read_text() if junit else None)
    result = asyncio.run(
        TriagePipeline(llm, PromptRegistry(settings.prompts_dir), ctx, settings).run(task, settings.workflow)
    )
    if result.triage is None:
        console.print(f"[red]triage failed:[/] {result.error}")
        raise typer.Exit(1)
    t = result.triage
    console.print(f"[bold]{t.category.value}[/] (confidence {t.confidence:.2f}): {t.summary}")
    console.print(f"next step: {t.recommended_action}")
    if result.safety_findings:
        console.print(f"[yellow]safety checks fired:[/] {', '.join(result.safety_findings)}")
    if sessions and external_id:
        with sessions() as session:
            updated = session.execute(
                update(m.CIBuild)
                .where(m.CIBuild.external_id == external_id)
                .values(failure_category=t.category.value)
            ).rowcount  # type: ignore[attr-defined]
            session.commit()
        console.print(f"[dim]tagged {updated} build(s) with external id {external_id}[/]")


@app.command("seed-demo")
def seed_demo_cmd(days: int = 30) -> None:
    """Generate a month of synthetic CI history for the demo repo (clearly labelled, safe to re-run)."""
    settings = _settings()
    with session_factory(settings.database_url)() as session:
        n = seed_demo(session, days=days)
        session.commit()
    console.print(f"seeded {n} synthetic builds for [bold]{DEMO_REPO}[/]")


@app.command()
def health(
    days: int = 14, out: Annotated[Path | None, typer.Option(help="Write Markdown here.")] = None
) -> None:
    """Engineering-health report: build health, failing and flaky tests, model quality and operations."""
    settings = _settings()
    with get_engine(settings.database_url).connect() as conn:
        _emit(render_health(conn, days=days), out)


@app.command()
def dashboard(port: int = 8501) -> None:
    """Launch the Streamlit dashboard (needs the `dashboard` extra)."""
    script = Path(__file__).with_name("dashboard.py")
    raise typer.Exit(
        subprocess.call([sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(port)])
    )


if __name__ == "__main__":
    app()
