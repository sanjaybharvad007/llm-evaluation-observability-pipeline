"""OpenAI Chat Completions adapter.

Also works with OpenAI-compatible servers (vLLM, Ollama, LiteLLM...) through
`EVALS_OPENAI_BASE_URL`.
"""

from __future__ import annotations

import json
from typing import Any

from .base import LLMError, LLMResponse, Message, ToolCall, ToolSpec, Usage, classify_sdk_error


def to_openai(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        elif m.role == "assistant" and m.tool_calls:
            out.append(
                {
                    "role": "assistant",
                    "content": m.content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                        }
                        for tc in m.tool_calls
                    ],
                }
            )
        else:
            out.append({"role": m.role, "content": m.content})
    return out


class OpenAIProvider:
    name = "openai"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any = None,
        max_tokens_param: str = "max_completion_tokens",
    ) -> None:
        if not model:
            raise ValueError("Set EVALS_MODEL to the OpenAI model you want to use.")
        self.model = model
        self._max_tokens_param = max_tokens_param
        if client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:  # pragma: no cover - depends on install extras
                raise RuntimeError("Install the OpenAI SDK: pip install 'llm-evals[openai]'") from exc
            client = AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=0)
        self._client = client

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai(messages),
            self._max_tokens_param: max_tokens,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if tools:
            kwargs["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.input_schema},
                }
                for t in tools
            ]
        try:
            resp = await self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise classify_sdk_error(exc) from exc

        choice = resp.choices[0]
        calls: list[ToolCall] = []
        for tc in choice.message.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                raise LLMError(f"model produced unparseable tool arguments for {tc.function.name}") from exc
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        usage = resp.usage
        return LLMResponse(
            content=choice.message.content or "",
            tool_calls=calls,
            usage=Usage(getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0),
            model=getattr(resp, "model", self.model),
            stop_reason=choice.finish_reason or "",
        )
