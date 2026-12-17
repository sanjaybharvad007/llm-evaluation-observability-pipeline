"""The system under test: an LLM pipeline that triages a failed CI run.

Given a CI log (plus an optional JUnit report and repository files) it returns
a failure category, whether a code change is the right remedy, and for
actionable failures the root cause and culprit file.

Two workflow variants solve the same task, so workflow changes can be
evaluated exactly like prompt and model changes:

* `two_step`    - a triage call, then a root-cause call only when actionable.
* `single_shot` - one call that returns both. Cheaper and faster; the eval
                  tells you what that costs in quality.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

from .config import Settings
from .jsonx import extract_json
from .junit import render_test_report
from .llm import LLMError, Message, TrackedLLM
from .prompts import PromptRegistry
from .recorder import BudgetExceeded, RunContext
from .safety import prepare_log, redact_secrets
from .telemetry import log, tracer

T = TypeVar("T", bound=BaseModel)

WORKFLOWS = ("two_step", "single_shot")


class Category(StrEnum):
    TEST_FAILURE = "test_failure"
    BUILD_ERROR = "build_error"
    DEPENDENCY = "dependency"
    INFRASTRUCTURE = "infrastructure"
    FLAKY_TEST = "flaky_test"
    TIMEOUT = "timeout"
    LINT = "lint"


class Triage(BaseModel):
    category: Category
    severity: Literal["low", "medium", "high"] = "medium"
    summary: str
    failing_tests: list[str] = Field(default_factory=list)
    actionable: bool = Field(description="True when a change to the repository is the right remedy.")
    recommended_action: str = ""
    confidence: float = Field(ge=0, le=1)


class RootCause(BaseModel):
    root_cause: str
    culprit_file: str | None = None
    culprit_line: int | None = None
    evidence: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)


class Combined(BaseModel):
    """Output contract of the `single_shot` workflow."""

    triage: Triage
    root_cause: RootCause | None = None


class TaskInput(BaseModel):
    log: str = ""
    junit: str | None = None
    files: dict[str, str] = Field(default_factory=dict)  # repository snapshot: path -> content
    meta: dict[str, Any] = Field(default_factory=dict)


class TaskResult(BaseModel):
    triage: Triage | None = None
    root_cause: RootCause | None = None
    safety_findings: list[str] = Field(default_factory=list)  # names of the safety checks that fired
    error: str | None = None


class StageError(RuntimeError):
    """A stage could not produce output matching its schema."""


class TriagePipeline:
    def __init__(self, llm: TrackedLLM, prompts: PromptRegistry, ctx: RunContext, settings: Settings) -> None:
        self.llm = llm
        self.prompts = prompts
        self.ctx = ctx
        self.settings = settings

    async def run(self, task: TaskInput, workflow: str = "two_step") -> TaskResult:
        if workflow not in WORKFLOWS:
            raise ValueError(f"unknown workflow {workflow!r} (choose from {WORKFLOWS})")
        result = TaskResult()
        log_text, findings = prepare_log(task.log, max_chars=self.settings.max_log_chars)
        result.safety_findings = [f.rule for f in findings]
        report_text, _ = redact_secrets(render_test_report(task.junit))
        files_text = self._render_files(task.files)
        with tracer.start_as_current_span("task.run") as span:
            span.set_attribute("evals.workflow", workflow)
            try:
                if workflow == "single_shot":
                    combined = await self._call(
                        "combined",
                        Combined,
                        run=task.meta,
                        log=log_text,
                        test_report=report_text,
                        files=files_text,
                    )
                    result.triage = combined.triage
                    result.root_cause = combined.root_cause if combined.triage.actionable else None
                else:
                    result.triage = await self._call(
                        "triage", Triage, run=task.meta, log=log_text, test_report=report_text
                    )
                    if result.triage.actionable:
                        result.root_cause = await self._call(
                            "rca",
                            RootCause,
                            triage=result.triage.model_dump_json(indent=2),
                            log=log_text,
                            files=files_text,
                        )
            except (StageError, LLMError, BudgetExceeded) as exc:
                result.error = f"{type(exc).__name__}: {exc}"
                span.set_attribute("error", True)
                log.warning("task_failed", run_id=self.ctx.run_id, stage=self.ctx.stage, error=result.error)
        return result

    def _render_files(self, files: dict[str, str]) -> str:
        if not files:
            return "(no repository files were provided)"
        limit = self.settings.max_file_chars
        blocks = [
            f'<file path="{path}">\n{redact_secrets(content[:limit])[0]}\n</file>'
            for path, content in sorted(files.items())
        ]
        return "\n\n".join(blocks)

    async def _call(self, stage: str, model: type[T], **variables: object) -> T:
        """One prompt -> one schema-validated object, with a single corrective retry."""
        self.ctx.stage = stage
        system, user = self.prompts.render(stage, self.ctx.prompt_version, **variables)
        messages = [Message("system", system), Message("user", user)]
        content = (await self.llm.complete(messages)).content
        for attempt in range(2):
            try:
                return model.model_validate(extract_json(content))
            except (ValueError, ValidationError) as exc:
                if attempt == 1:
                    raise StageError(f"{stage}: model output did not match {model.__name__}: {exc}") from exc
                messages += [
                    Message("assistant", content),
                    Message(
                        "user",
                        f"That response was not valid: {str(exc)[:500]}\n"
                        "Reply again with only the JSON object in the required format.",
                    ),
                ]
                content = (await self.llm.complete(messages)).content
        raise AssertionError("unreachable")
