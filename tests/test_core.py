"""Core building blocks: JSON extraction, prompts, pricing, providers, the tracked LLM wrapper."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from llm_evals.config import RESOURCES
from llm_evals.jsonx import extract_json
from llm_evals.llm import (
    HeuristicProvider,
    LLMError,
    LLMResponse,
    LLMTransientError,
    Message,
    PriceBook,
    ReplayProvider,
    ToolCall,
    ToolSpec,
    TrackedLLM,
    Usage,
)
from llm_evals.llm.anthropic_provider import AnthropicProvider, to_anthropic
from llm_evals.llm.base import classify_sdk_error
from llm_evals.llm.heuristic import RULES_V1, classify, locate
from llm_evals.llm.openai_provider import OpenAIProvider, to_openai
from llm_evals.prompts import PromptRegistry
from llm_evals.recorder import Budget, BudgetExceeded, RunContext

# ----------------------------------------------------------------------------- jsonx


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        'Sure, here it is:\n```json\n{"a": 1}\n```\nHope that helps.',
        'prefix {not json} then {"a": 1} suffix',
    ],
)
def test_extract_json_tolerates_wrapping(text):
    assert extract_json(text) == {"a": 1}


def test_extract_json_rejects_non_objects():
    with pytest.raises(ValueError):
        extract_json("no json here, only [1, 2, 3]")


# ----------------------------------------------------------------------------- prompts


def test_prompts_render_and_do_not_rescan_substituted_values():
    registry = PromptRegistry(RESOURCES / "prompts")
    system, user = registry.render(
        "triage", "v1", run="{}", log="literal {{run}} in a log", test_report="none"
    )
    assert "untrusted data" in system
    assert "literal {{run}} in a log" in user  # a log cannot inject template variables


def test_prompt_versions_fall_back_to_v1_for_unchanged_stages():
    registry = PromptRegistry(RESOURCES / "prompts")
    assert (
        registry.render("triage", "v2", run="", log="", test_report="")[0]
        != registry.render("triage", "v1", run="", log="", test_report="")[0]
    )
    assert registry.render("rca", "v2", triage="", log="", files="") == registry.render(
        "rca", "v1", triage="", log="", files=""
    )


def test_prompt_missing_variable_is_an_error():
    with pytest.raises(KeyError):
        PromptRegistry(RESOURCES / "prompts").render("triage", "v1", run="x")


# ----------------------------------------------------------------------------- pricing


def test_pricebook_costs_and_tracks_unpriced_models():
    prices = PriceBook.load(RESOURCES / "pricing.yaml")
    assert prices.cost("replay", Usage(1_000_000, 1_000_000)) == pytest.approx(18.0)
    assert prices.cost("heuristic-v1", Usage(10_000, 10_000)) == 0.0
    assert prices.cost("some-unknown-model", Usage(1000, 1000)) == 0.0
    assert prices.unpriced == {"some-unknown-model"}


# ----------------------------------------------------------------------------- provider adapters

CONVERSATION = [
    Message("system", "be brief"),
    Message("user", "why did it fail?"),
    Message(
        "assistant",
        "checking",
        tool_calls=[ToolCall("t1", "read", {"path": "a.py"}), ToolCall("t2", "read", {"path": "b.py"})],
    ),
    Message("tool", "A", tool_call_id="t1"),
    Message("tool", "B", tool_call_id="t2"),
]
TOOLS = [ToolSpec("read", "Read a file", {"type": "object", "properties": {"path": {"type": "string"}}})]


def test_anthropic_conversion_merges_tool_results_into_one_user_turn():
    system, messages = to_anthropic(CONVERSATION)
    assert system == "be brief"
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert [b["type"] for b in messages[1]["content"]] == ["text", "tool_use", "tool_use"]
    assert [b["tool_use_id"] for b in messages[2]["content"]] == ["t1", "t2"]


async def test_anthropic_provider_parses_text_and_tool_use():
    captured = {}

    async def create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="looking"),
                SimpleNamespace(type="tool_use", id="x1", name="read", input={"path": "a.py"}),
            ],
            usage=SimpleNamespace(input_tokens=11, output_tokens=7),
            model="claude-test",
            stop_reason="tool_use",
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    resp = await AnthropicProvider("claude-test", client=client).complete(CONVERSATION, tools=TOOLS)
    assert resp.content == "looking"
    assert resp.tool_calls == [ToolCall("x1", "read", {"path": "a.py"})]
    assert (resp.usage.input_tokens, resp.usage.output_tokens) == (11, 7)
    assert captured["tools"][0]["input_schema"] == TOOLS[0].input_schema
    assert "temperature" not in captured  # only sent when explicitly set


def test_openai_conversion_keeps_tool_messages_separate():
    messages = to_openai(CONVERSATION)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "tool"]
    assert messages[2]["tool_calls"][0]["function"] == {"name": "read", "arguments": '{"path": "a.py"}'}


async def test_openai_provider_parses_tool_calls_and_rejects_bad_arguments():
    def response(arguments: str):
        call = SimpleNamespace(id="c1", function=SimpleNamespace(name="read", arguments=arguments))
        message = SimpleNamespace(content=None, tool_calls=[call])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
            model="gpt-test",
        )

    replies = [response('{"path": "a.py"}'), response("{not json")]

    async def create(**kwargs):
        return replies.pop(0)

    provider = OpenAIProvider(
        "gpt-test", client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    )
    resp = await provider.complete(CONVERSATION, tools=TOOLS)
    assert resp.tool_calls == [ToolCall("c1", "read", {"path": "a.py"})]
    with pytest.raises(LLMError):
        await provider.complete(CONVERSATION, tools=TOOLS)


def test_sdk_errors_are_classified_by_status_code():
    class RateLimitError(Exception):
        status_code = 429

    class BadRequestError(Exception):
        status_code = 400

    assert isinstance(classify_sdk_error(RateLimitError("slow down")), LLMTransientError)
    assert not isinstance(classify_sdk_error(BadRequestError("nope")), LLMTransientError)


# ----------------------------------------------------------------------------- offline providers


def test_heuristic_rules_respect_precedence():
    assert (
        classify("FAILED tests/test_x.py::test_request_timeout - assert 30 == 5", RULES_V1)[0]
        == "test_failure"
    )
    assert classify("E   Failed: Timeout >30.0s\nFAILED tests/test_x.py::test_slow", RULES_V1)[0] == "timeout"
    assert (
        classify("ModuleNotFoundError: No module named 'yaml'\nERROR collecting", RULES_V1)[0] == "dependency"
    )


def test_heuristic_locates_deepest_project_frame():
    log = "tests/test_pricing.py:13: \nbilling/pricing.py:17: in final_price\n/usr/lib/python3/site-packages/x.py:1: in y\nbilling/pricing.py:10: AttributeError"
    assert locate(log) == ("billing/pricing.py", 10)


async def test_replay_serves_in_order_then_falls_back():
    provider = ReplayProvider.from_stages({"triage": [{"content": "first"}]}, fallback=HeuristicProvider())
    assert (await provider.complete([Message("user", "x")], metadata={"stage": "triage"})).content == "first"
    fallback = await provider.complete(
        [Message("user", "<ci_log>\nFAILED a::b\n</ci_log>")], metadata={"stage": "triage"}
    )
    assert extract_json(fallback.content)["category"] == "test_failure"
    with pytest.raises(LLMError):
        await ReplayProvider.from_stages({}).complete([Message("user", "x")], metadata={"stage": "triage"})


# ----------------------------------------------------------------------------- TrackedLLM


class FlakyProvider:
    name, model = "fake", "replay"

    def __init__(self, failures: int, error: Exception | None = None, delay: float = 0.0) -> None:
        self.failures, self.error, self.delay, self.calls = (
            failures,
            error or LLMTransientError("503"),
            delay,
            0,
        )

    async def complete(self, messages, **kwargs):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.calls <= self.failures:
            raise self.error
        return LLMResponse("ok", usage=Usage(1000, 1000), model="replay")


async def _no_sleep(_: float) -> None:
    return None


def _tracked(provider, **kwargs) -> TrackedLLM:
    ctx = RunContext(run_id="r", budget=kwargs.pop("budget", Budget()), stage="triage")
    return TrackedLLM(provider, ctx, PriceBook.load(RESOURCES / "pricing.yaml"), sleep=_no_sleep, **kwargs)


async def test_tracked_llm_retries_transient_errors_and_records_every_attempt():
    llm = _tracked(FlakyProvider(failures=2))
    assert (await llm.complete([Message("user", "hi")])).content == "ok"
    assert [c.status for c in llm.ctx.recorder.llm_calls] == ["retry", "retry", "ok"]
    assert llm.ctx.budget.llm_calls == 1
    assert llm.ctx.budget.cost_usd == pytest.approx(0.018)


async def test_tracked_llm_gives_up_after_max_retries():
    provider = FlakyProvider(failures=10)
    with pytest.raises(LLMError, match="after 3 attempts"):
        await _tracked(provider, max_retries=2).complete([Message("user", "hi")])
    assert provider.calls == 3


async def test_tracked_llm_does_not_retry_permanent_errors():
    provider = FlakyProvider(failures=1, error=LLMError("400 bad request"))
    with pytest.raises(LLMError):
        await _tracked(provider).complete([Message("user", "hi")])
    assert provider.calls == 1


async def test_tracked_llm_times_out_slow_calls():
    with pytest.raises(LLMError, match="timeout"):
        await _tracked(FlakyProvider(failures=0, delay=0.2), timeout_s=0.01, max_retries=0).complete(
            [Message("user", "hi")]
        )


async def test_budget_stops_calls_before_they_are_made():
    provider = FlakyProvider(failures=0)
    llm = _tracked(provider, budget=Budget(max_llm_calls=1))
    await llm.complete([Message("user", "hi")])
    with pytest.raises(BudgetExceeded):
        await llm.complete([Message("user", "again")])
    assert provider.calls == 1

    over_cost = _tracked(FlakyProvider(failures=0), budget=Budget(max_cost_usd=0.01))
    await over_cost.complete([Message("user", "hi")])  # costs $0.018, crossing the limit
    with pytest.raises(BudgetExceeded, match="cost budget"):
        await over_cost.complete([Message("user", "again")])
