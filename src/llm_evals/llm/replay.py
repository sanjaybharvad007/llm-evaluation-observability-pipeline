"""Replay provider: serves recorded model responses from a cassette.

Cassettes make end-to-end runs deterministic and free, which is what you want
in tests, demos and CI. A cassette is a YAML file:

    scenario: pagination-off-by-one
    stages:
      triage:
        - content: '{"category": "test_failure", ...}'
      rca:
        - tool_calls: [{name: repo_read_file, arguments: {path: shop/pagination.py}}]
        - content: '{"root_cause": "...", ...}'

Responses are consumed in order within each stage. When a stage has no (more)
recorded responses the optional fallback provider answers instead.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .base import LLMError, LLMProvider, LLMResponse, Message, ToolCall, ToolSpec, Usage, estimate_tokens


class ReplayProvider:
    name = "replay"

    def __init__(self, cassette: Path | None, fallback: LLMProvider | None = None) -> None:
        self.model = "replay"
        self._fallback = fallback
        self._stages: dict[str, list[dict[str, Any]]] = {}
        self._cursor: dict[str, int] = {}
        if cassette is not None:
            data = yaml.safe_load(Path(cassette).read_text()) or {}
            self._stages = data.get("stages", {})
            self.model = data.get("model", "replay")

    @classmethod
    def from_stages(
        cls, stages: dict[str, list[dict[str, Any]]], fallback: LLMProvider | None = None
    ) -> ReplayProvider:
        """Build from an in-memory script (handy in tests)."""
        provider = cls(None, fallback)
        provider._stages = stages
        return provider

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        stage = (metadata or {}).get("stage", "")
        recorded = self._stages.get(stage, [])
        index = self._cursor.get(stage, 0)
        if index >= len(recorded):
            if self._fallback is not None:
                return await self._fallback.complete(
                    messages, tools=tools, max_tokens=max_tokens, temperature=temperature, metadata=metadata
                )
            raise LLMError(f"cassette has no response #{index + 1} for stage {stage!r}")
        self._cursor[stage] = index + 1

        entry = recorded[index]
        content = entry.get("content", "") or ""
        calls = [
            ToolCall(id=f"replay-{stage}-{index}-{i}", name=c["name"], arguments=c.get("arguments", {}))
            for i, c in enumerate(entry.get("tool_calls", []))
        ]
        completion = content + "".join(json.dumps(c.arguments) for c in calls)
        return LLMResponse(
            content=content,
            tool_calls=calls,
            usage=Usage(sum(estimate_tokens(m.content) for m in messages), estimate_tokens(completion)),
            model=self.model,
            stop_reason="tool_use" if calls else "end_turn",
        )
