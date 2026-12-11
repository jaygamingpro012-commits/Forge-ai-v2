"""Runtime configuration, read from environment variables.

Every setting has a safe default for a single-user install. Secrets (API keys,
the access token) are only ever read from the environment, never stored in the
database.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .profiles import Plan, ProfileError, resolve


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    auth_token: str
    default_base_url: str
    default_model: str
    default_api_key_env: str
    max_file_bytes: int = 1_000_000
    history_messages: int = 30
    request_timeout: float = 600.0
    allowed_origins: list[str] = field(default_factory=list)
    # The hardware profile this pod runs (see profiles.py). None = plain
    # OpenAI-compatible server with no profile-specific request fields.
    plan: Plan | None = None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "forge.db"

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def default_params(self) -> dict:
        return dict(self.plan.params) if self.plan else {}

    @property
    def thinking_supported(self) -> bool:
        return bool(self.plan and self.plan.thinking)

    @property
    def default_thinking(self) -> str:
        return self.plan.default_thinking if self.plan else "medium"


def load_settings() -> Settings:
    data_dir = Path(_env("FORGE_DATA_DIR", "./data")).resolve()
    try:
        plan = resolve()
    except ProfileError as exc:
        raise SystemExit(str(exc)) from exc
    return Settings(
        data_dir=data_dir,
        auth_token=_env("FORGE_AUTH_TOKEN"),
        # vLLM, llama.cpp server, Ollama and most hosted providers all speak the
        # OpenAI chat-completions protocol, so one default covers all of them.
        default_base_url=_env("FORGE_MODEL_BASE_URL", "http://localhost:8000/v1"),
        default_model=plan.model,
        default_api_key_env=_env("FORGE_MODEL_API_KEY_ENV", "FORGE_MODEL_API_KEY"),
        plan=plan,
    )
