"""Run context, budgets, and the recorder every model call reports to.

A `Recorder` is the single choke point for instrumentation: it keeps in-memory
totals and (for `DbRecorder`) writes one row per call to PostgreSQL, linked to
the eval run and case that caused it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from .db import models as m


class BudgetExceeded(RuntimeError):
    """A per-case hard limit was hit. The case stops; nothing is retried."""


@dataclass
class LLMCallRecord:
    stage: str
    provider: str
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    status: str  # ok | retry | error
    error: str | None = None


@dataclass
class Budget:
    max_llm_calls: int = 6
    max_cost_usd: float = 0.5
    llm_calls: int = 0
    cost_usd: float = 0.0

    def before_llm_call(self) -> None:
        if self.llm_calls >= self.max_llm_calls:
            raise BudgetExceeded(f"model-call budget exhausted ({self.max_llm_calls} calls)")
        if self.cost_usd >= self.max_cost_usd:
            raise BudgetExceeded(f"cost budget exhausted (${self.cost_usd:.4f} of ${self.max_cost_usd:.2f})")


class MemoryRecorder:
    """Keeps every record in memory."""

    def __init__(self) -> None:
        self.llm_calls: list[LLMCallRecord] = []

    def llm_call(self, rec: LLMCallRecord) -> None:
        self.llm_calls.append(rec)

    def totals(self) -> dict[str, Any]:
        ok = [c for c in self.llm_calls if c.status == "ok"]
        return {
            "llm_calls": len(ok),
            "llm_errors": len(self.llm_calls) - len(ok),
            "input_tokens": sum(c.input_tokens for c in ok),
            "output_tokens": sum(c.output_tokens for c in ok),
            "cost_usd": round(sum(c.cost_usd for c in ok), 6),
            "llm_latency_ms": round(sum(c.latency_ms for c in ok), 2),
        }


class DbRecorder(MemoryRecorder):
    """Also persists each record. One short transaction per row keeps partial runs observable."""

    def __init__(
        self,
        session_factory: Callable[[], Session],
        *,
        eval_run_id: str | None = None,
        case_id: str | None = None,
    ) -> None:
        super().__init__()
        self._session_factory = session_factory
        self._link = {"eval_run_id": eval_run_id, "case_id": case_id}

    def llm_call(self, rec: LLMCallRecord) -> None:
        super().llm_call(rec)
        with self._session_factory() as session:
            session.add(m.LLMCall(**self._link, **asdict(rec)))
            session.commit()


@dataclass
class RunContext:
    """Everything a stage needs to know about the case it belongs to."""

    run_id: str
    recorder: MemoryRecorder = field(default_factory=MemoryRecorder)
    budget: Budget = field(default_factory=Budget)
    stage: str = "init"
    prompt_version: str = "v1"

    def metadata(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "stage": self.stage, "prompt_version": self.prompt_version}
