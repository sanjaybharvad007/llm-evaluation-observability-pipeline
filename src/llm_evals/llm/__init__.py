"""Model providers behind one interface."""

from __future__ import annotations

from pathlib import Path

from ..config import Settings
from .base import (
    LLMError,
    LLMProvider,
    LLMResponse,
    LLMTransientError,
    Message,
    ToolCall,
    ToolSpec,
    Usage,
)
from .heuristic import HeuristicProvider
from .pricing import PriceBook
from .replay import ReplayProvider
from .tracked import TrackedLLM

__all__ = [
    "HeuristicProvider",
    "LLMError",
    "LLMProvider",
    "LLMResponse",
    "LLMTransientError",
    "Message",
    "PriceBook",
    "ReplayProvider",
    "ToolCall",
    "ToolSpec",
    "TrackedLLM",
    "Usage",
    "make_provider",
]


def make_provider(settings: Settings, *, cassette: Path | None = None) -> LLMProvider:
    """Build the provider named by `settings.provider`."""
    kind = settings.provider.lower()
    if kind == "anthropic":
        from .anthropic_provider import AnthropicProvider

        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
        return AnthropicProvider(settings.model, api_key=key)
    if kind == "openai":
        from .openai_provider import OpenAIProvider

        key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
        return OpenAIProvider(settings.model, api_key=key, base_url=settings.openai_base_url)
    if kind == "heuristic":
        return HeuristicProvider(settings.model)
    if kind == "replay":
        return ReplayProvider(cassette or settings.cassette, fallback=HeuristicProvider())
    raise ValueError(f"unknown provider {settings.provider!r} (anthropic | openai | heuristic | replay)")
