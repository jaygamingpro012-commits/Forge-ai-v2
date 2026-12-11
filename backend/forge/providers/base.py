"""Model-provider abstraction.

The rest of the platform only talks to `ModelProvider`. Swapping a self-hosted
vLLM server for llama.cpp, Ollama or an optional external API is a settings
change, not a code change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator

# Request fields the platform sets itself; provider params may not override them.
RESERVED_PARAMS = frozenset({"model", "messages", "stream"})


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class StreamEvent:
    """One piece of a streamed reply.

    kind "text": answer text. kind "reasoning": the model's thinking (Qwen3.x
    thinking models, separated by vLLM's reasoning parser). kind "finish": why
    generation stopped ("stop", "length"). kind "usage": token counts, sent once
    at the end when the server supports it.
    """
    kind: str
    text: str = ""
    usage: dict | None = None


class ProviderError(RuntimeError):
    """Raised when the model server is unreachable or returns an error."""


class ModelProvider(ABC):
    kind: str = "abstract"

    @abstractmethod
    def stream_chat(self, messages: list[ChatMessage], *, params: dict | None = None) -> Iterator[StreamEvent]:
        """Yield the reply as it arrives. `params` are extra request fields
        (max_tokens, temperature, chat_template_kwargs, ...)."""

    @abstractmethod
    def health(self) -> dict:
        """Return {"ok": bool, "detail": str, "models": [...]}; never raises."""
