from .base import RESERVED_PARAMS, ChatMessage, ModelProvider, ProviderError, StreamEvent
from .openai_compat import OpenAICompatibleProvider

PROVIDER_KINDS = {OpenAICompatibleProvider.kind: OpenAICompatibleProvider}


def build_provider(kind: str, base_url: str, model: str, api_key_env: str, timeout: float) -> ModelProvider:
    try:
        cls = PROVIDER_KINDS[kind]
    except KeyError as exc:
        raise ProviderError(f"Unknown provider kind '{kind}'") from exc
    return cls(base_url=base_url, model=model, api_key_env=api_key_env, timeout=timeout)


__all__ = [
    "ChatMessage",
    "StreamEvent",
    "RESERVED_PARAMS",
    "ModelProvider",
    "ProviderError",
    "OpenAICompatibleProvider",
    "PROVIDER_KINDS",
    "build_provider",
]
