"""`TrackedLLM`: the only way the rest of the system talks to a model.

Wraps a provider with the cross-cutting concerns that should never be
re-implemented per call site: budget enforcement, timeouts, retries with
backoff, cost accounting, tracing, and recording.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable

from ..recorder import LLMCallRecord, RunContext
from ..telemetry import log, tracer
from .base import LLMError, LLMProvider, LLMResponse, LLMTransientError, Message, ToolSpec
from .pricing import PriceBook


class TrackedLLM:
    def __init__(
        self,
        provider: LLMProvider,
        ctx: RunContext,
        prices: PriceBook,
        *,
        max_retries: int = 3,
        timeout_s: float = 120.0,
        backoff_base_s: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.provider = provider
        self.ctx = ctx
        self.prices = prices
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.backoff_base_s = backoff_base_s
        self._sleep = sleep

    def _record(self, status: str, latency_ms: float, resp: LLMResponse | None, error: str | None) -> float:
        model = (resp.model if resp else "") or self.provider.model
        cost = self.prices.cost(model, resp.usage) if resp else 0.0
        self.ctx.recorder.llm_call(
            LLMCallRecord(
                stage=self.ctx.stage,
                provider=self.provider.name,
                model=model,
                prompt_version=self.ctx.prompt_version,
                input_tokens=resp.usage.input_tokens if resp else 0,
                output_tokens=resp.usage.output_tokens if resp else 0,
                cost_usd=cost,
                latency_ms=round(latency_ms, 2),
                status=status,
                error=error,
            )
        )
        return cost

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
    ) -> LLMResponse:
        self.ctx.budget.before_llm_call()
        attempt = 0
        while True:
            start = time.perf_counter()
            with tracer.start_as_current_span("llm.call") as span:
                span.set_attribute("gen_ai.system", self.provider.name)
                span.set_attribute("gen_ai.request.model", self.provider.model)
                span.set_attribute("evals.stage", self.ctx.stage)
                span.set_attribute("evals.attempt", attempt)
                try:
                    resp = await asyncio.wait_for(
                        self.provider.complete(
                            messages,
                            tools=tools,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            metadata=self.ctx.metadata(),
                        ),
                        timeout=self.timeout_s,
                    )
                except (TimeoutError, LLMTransientError) as exc:
                    elapsed = (time.perf_counter() - start) * 1000
                    reason = "timeout" if isinstance(exc, asyncio.TimeoutError) else str(exc)
                    span.set_attribute("error", True)
                    if attempt >= self.max_retries:
                        self._record("error", elapsed, None, reason)
                        raise LLMError(f"model call failed after {attempt + 1} attempts: {reason}") from exc
                    self._record("retry", elapsed, None, reason)
                    delay = self.backoff_base_s * (2**attempt) * (1 + random.random() * 0.25)
                    log.warning(
                        "llm_retry", stage=self.ctx.stage, attempt=attempt + 1, delay_s=round(delay, 2)
                    )
                    await self._sleep(delay)
                    attempt += 1
                    continue
                except LLMError as exc:
                    self._record("error", (time.perf_counter() - start) * 1000, None, str(exc))
                    span.set_attribute("error", True)
                    raise

                elapsed = (time.perf_counter() - start) * 1000
                cost = self._record("ok", elapsed, resp, None)
                self.ctx.budget.llm_calls += 1
                self.ctx.budget.cost_usd += cost
                span.set_attribute("gen_ai.usage.input_tokens", resp.usage.input_tokens)
                span.set_attribute("gen_ai.usage.output_tokens", resp.usage.output_tokens)
                span.set_attribute("evals.cost_usd", cost)
                return resp
