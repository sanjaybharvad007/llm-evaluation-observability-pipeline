"""Provider-neutral chat types.

Every provider adapter converts to and from these, so the pipeline, the eval
runner and the tests never touch a vendor SDK type directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None  # set on role="tool" messages


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    stop_reason: str = ""


class LLMError(Exception):
    """A model call failed and should not be retried."""


class LLMTransientError(LLMError):
    """A model call failed in a way that is worth retrying (429, 5xx, timeouts)."""


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    model: str

    async def complete(
        self,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse: ...


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) for providers that report no usage."""
    return max(1, len(text) // 4)


def classify_sdk_error(exc: Exception) -> LLMError:
    """Map a vendor SDK exception to our two error classes without importing the SDK."""
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__
    transient = (
        status in {408, 409, 429}
        or (isinstance(status, int) and status >= 500)
        or any(marker in name for marker in ("Timeout", "Connection", "RateLimit", "Overloaded"))
    )
    cls = LLMTransientError if transient else LLMError
    return cls(f"{name}: {exc}")
