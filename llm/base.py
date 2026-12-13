"""Abstract LLM client interface and common response types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


class LLMError(Exception):
    """Raised when an LLM provider call fails or returns invalid output."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Optional[dict[str, Any]] = None


class LLMClient(ABC):
    """Base interface for configurable LLM providers (OpenAI-compatible, Ollama, Stub)."""

    provider_name: str = "base"

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Send conversation history + tool schemas and return assistant text or tool calls."""
