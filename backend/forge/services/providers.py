"""Stored model-provider configurations (no secrets: keys stay in env vars)."""
from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field, field_validator

from ..config import Settings
from ..db import Database, new_id, now
from ..providers import PROVIDER_KINDS, RESERVED_PARAMS, ModelProvider, build_provider

MANAGED_NAME = "Local model (vLLM)"
MAX_PARAMS_BYTES = 4000
SECRET_KEY = re.compile(r"(api_?key|authorization|secret|password)", re.IGNORECASE)
SECRET_VALUE = re.compile(r"^(sk-|hf_|ghp_|github_pat_|xox[abp]-)")


def _looks_secret(value) -> bool:
    if isinstance(value, dict):
        return any(SECRET_KEY.search(str(k)) or _looks_secret(v) for k, v in value.items())
    if isinstance(value, list):
        return any(_looks_secret(v) for v in value)
    return isinstance(value, str) and bool(SECRET_VALUE.match(value))


class ProviderIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    kind: str = "openai_compatible"
    base_url: str = Field(min_length=1, max_length=300)
    model: str = Field(min_length=1, max_length=200)
    api_key_env: str = Field(default="", max_length=80)
    is_default: bool = False
    # Extra request fields, e.g. {"temperature": 0.2, "max_tokens": 8192}.
    params: dict = Field(default_factory=dict)

    @field_validator("kind")
    @classmethod
    def _kind(cls, v: str) -> str:
        if v not in PROVIDER_KINDS:
            raise ValueError(f"kind must be one of {sorted(PROVIDER_KINDS)}")
        return v

    @field_validator("base_url")
    @classmethod
    def _url(cls, v: str) -> str:
        if not re.match(r"^https?://", v):
            raise ValueError("base_url must start with http:// or https://")
        return v.rstrip("/")

    @field_validator("api_key_env")
    @classmethod
    def _env(cls, v: str) -> str:
        if v and not re.fullmatch(r"[A-Z_][A-Z0-9_]*", v):
            raise ValueError("api_key_env must be an environment variable NAME, e.g. OPENROUTER_API_KEY")
        return v

    @field_validator("params")
    @classmethod
    def _params(cls, v: dict) -> dict:
        bad = sorted(set(v) & RESERVED_PARAMS)
        if bad:
            raise ValueError(f"params may not set {', '.join(bad)}")
        if _looks_secret(v):
            raise ValueError("params must not contain keys or tokens; put secrets in an environment variable")
        if len(json.dumps(v)) > MAX_PARAMS_BYTES:
            raise ValueError(f"params must be under {MAX_PARAMS_BYTES} bytes of JSON")
        return v


def _row(r) -> dict:
    d = dict(r)
    d["is_default"] = bool(d["is_default"])
    d["managed"] = bool(d.get("managed", 0))
    try:
        d["params"] = json.loads(d.pop("params_json", "") or "{}")
    except ValueError:
        d["params"] = {}
    return d


class ProviderService:
    def __init__(self, db: Database, settings: Settings):
        self.db = db
        self.settings = settings
        self._sync_managed()

    def _sync_managed(self) -> None:
        """Create the pod's own provider once, then keep it in line with the settings."""
        s = self.settings
        params = json.dumps(s.default_params)
        with self.db.connect() as conn:
            row = conn.execute("SELECT id FROM providers WHERE managed=1 ORDER BY created_at LIMIT 1").fetchone()
            if row is None:
                empty = conn.execute("SELECT COUNT(*) AS n FROM providers").fetchone()["n"] == 0
                conn.execute(
                    "INSERT INTO providers (id,name,kind,base_url,model,api_key_env,is_default,created_at,"
                    "params_json,managed) VALUES (?,?,?,?,?,?,?,?,?,1)",
                    (new_id(), MANAGED_NAME, "openai_compatible", s.default_base_url, s.default_model,
                     s.default_api_key_env, 1 if empty else 0, now(), params),
                )
            else:
                conn.execute(
                    "UPDATE providers SET kind='openai_compatible', base_url=?, model=?, api_key_env=?,"
                    " params_json=? WHERE id=?",
                    (s.default_base_url, s.default_model, s.default_api_key_env, params, row["id"]),
                )

    def list(self) -> list[dict]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM providers ORDER BY created_at").fetchall()
        return [self._public(_row(r)) for r in rows]

    def _public(self, d: dict) -> dict:
        d["supports_thinking"] = bool(d["managed"] and self.settings.thinking_supported)
        return d

    def get(self, provider_id: str | None = None) -> dict:
        with self.db.connect() as conn:
            if provider_id:
                row = conn.execute("SELECT * FROM providers WHERE id=?", (provider_id,)).fetchone()
            else:
                row = conn.execute("SELECT * FROM providers ORDER BY is_default DESC, created_at LIMIT 1").fetchone()
        if row is None:
            raise KeyError(provider_id or "default")
        return self._public(_row(row))

    def _set_default(self, conn, provider_id: str) -> None:
        conn.execute("UPDATE providers SET is_default = CASE WHEN id=? THEN 1 ELSE 0 END", (provider_id,))

    def create(self, data: ProviderIn) -> dict:
        pid = new_id()
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO providers (id,name,kind,base_url,model,api_key_env,is_default,created_at,params_json)"
                " VALUES (?,?,?,?,?,?,0,?,?)",
                (pid, data.name, data.kind, data.base_url, data.model, data.api_key_env, now(),
                 json.dumps(data.params)),
            )
            if data.is_default:
                self._set_default(conn, pid)
        return self.get(pid)

    def update(self, provider_id: str, data: ProviderIn) -> dict:
        current = self.get(provider_id)
        with self.db.connect() as conn:
            if current["managed"]:
                # Model, URL and request fields come from the pod's settings, so
                # only the display name and default flag can change here.
                if (data.base_url, data.model) != (current["base_url"], current["model"]):
                    raise ValueError("This provider follows the pod's FORGE_PROFILE / FORGE_MODEL_NAME settings. "
                                     "Change those in your pod, or add a new provider.")
                conn.execute("UPDATE providers SET name=? WHERE id=?", (data.name, provider_id))
            else:
                conn.execute(
                    "UPDATE providers SET name=?, kind=?, base_url=?, model=?, api_key_env=?, params_json=?"
                    " WHERE id=?",
                    (data.name, data.kind, data.base_url, data.model, data.api_key_env,
                     json.dumps(data.params), provider_id),
                )
            if data.is_default:
                self._set_default(conn, provider_id)
        return self.get(provider_id)

    def delete(self, provider_id: str) -> None:
        row = self.get(provider_id)
        if row["managed"]:
            raise ValueError("The pod's own model cannot be removed. Make another provider the default instead.")
        with self.db.connect() as conn:
            if conn.execute("SELECT COUNT(*) AS n FROM providers").fetchone()["n"] <= 1:
                raise ValueError("cannot delete the last provider")
            conn.execute("DELETE FROM providers WHERE id=?", (provider_id,))
            if row["is_default"]:
                first = conn.execute("SELECT id FROM providers ORDER BY managed DESC, created_at LIMIT 1").fetchone()
                self._set_default(conn, first["id"])

    def instance(self, provider_id: str | None = None) -> tuple[dict, ModelProvider]:
        row = self.get(provider_id)
        return row, build_provider(row["kind"], row["base_url"], row["model"], row["api_key_env"],
                                   self.settings.request_timeout)
