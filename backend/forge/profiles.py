"""Hardware profiles: which model to serve on which GPU, and how.

Pick one with the FORGE_PROFILE environment variable on the pod. Every value can
still be overridden one by one (FORGE_MODEL_NAME, FORGE_MAX_MODEL_LEN,
FORGE_GPU_UTIL, FORGE_VLLM_ARGS), so a profile is a tested starting point, not a
cage.

Model facts were checked in December 2026 against the vLLM recipes and the
Hugging Face model cards. Model names change: verify them on Hugging Face before
renting a GPU for a new profile.
"""
from __future__ import annotations

import json
import os
import shlex
from dataclasses import dataclass, field

DEFAULT_PROFILE = "h200-nvl"
THINKING_LEVELS = ("off", "low", "medium", "high")


@dataclass(frozen=True)
class Profile:
    key: str
    label: str
    gpu_hint: str
    model: str
    max_model_len: int
    gpu_util: float
    min_vram_gb: int          # warn below this much GPU memory
    download_gb: int          # rough size of the model download
    model_args: tuple[str, ...] = ()   # vLLM flags that only make sense for `model`
    env: dict[str, str] = field(default_factory=dict)  # extra env for vLLM (setdefault)
    params: dict = field(default_factory=dict)          # default request fields
    thinking: bool = False    # model has a reasoning ("thinking") mode we can steer


# Flags shared by every local profile. One person uses the platform, so a small
# batch limit keeps start-up (CUDA graph capture) short and leaves memory for
# long contexts.
COMMON_ARGS: tuple[str, ...] = ("--max-num-seqs", "16")

_TOOLS = ("--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder")
_TEXT_ONLY = ("--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0}))
_STREAM_USAGE = {"stream_options": {"include_usage": True}}

PROFILES: dict[str, Profile] = {
    # Default. Qwen3.8-27B (Apache-2.0, Aug 2026) is a dense 27B coder/reasoner with
    # a native 262K context. In BF16 it needs ~55 GB, so one 141 GB H200 NVL holds it
    # at full precision with room for several full-length contexts. This mirrors the
    # official vLLM H200 recipe (BF16, one GPU, qwen3 reasoning parser).
    "h200-nvl": Profile(
        key="h200-nvl",
        label="H200 NVL · Qwen3.8-27B (BF16, best quality)",
        gpu_hint="1x H200 NVL or H200 SXM (141 GB)",
        model="Qwen/Qwen3.8-27B",
        max_model_len=262_144,
        gpu_util=0.92,
        min_vram_gb=120,
        download_gb=56,
        model_args=("--reasoning-parser", "qwen3", *_TOOLS, *_TEXT_ONLY),
        env={"VLLM_USE_RUST_FRONTEND": "1"},
        params={"max_tokens": 32_768, **_STREAM_USAGE},
        thinking=True,
    ),
    # Same model, official FP8 checkpoint (Hopper runs FP8 natively) plus multi-token
    # prediction. Roughly twice the reply speed for a small quality cost.
    "h200-nvl-fast": Profile(
        key="h200-nvl-fast",
        label="H200 NVL · Qwen3.8-27B (FP8 + MTP, faster)",
        gpu_hint="1x H200 NVL (also fits 80-96 GB cards)",
        model="Qwen/Qwen3.8-27B-FP8",
        max_model_len=262_144,
        gpu_util=0.92,
        min_vram_gb=75,
        download_gb=32,
        model_args=(
            "--reasoning-parser", "qwen3", *_TOOLS, *_TEXT_ONLY,
            "--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": 3}),
        ),
        env={"VLLM_USE_RUST_FRONTEND": "1"},
        params={"max_tokens": 32_768, **_STREAM_USAGE},
        thinking=True,
    ),
    # Qwen3-Coder-Next (80B MoE, 3B active, Apache-2.0): no thinking step, so replies
    # start at once and stream fast. Static FP8 is ~82 GB, which fits with full context.
    "h200-nvl-coder-next": Profile(
        key="h200-nvl-coder-next",
        label="H200 NVL · Qwen3-Coder-Next (FP8, instant replies)",
        gpu_hint="1x H200 NVL (141 GB)",
        model="Qwen/Qwen3-Coder-Next-FP8",
        max_model_len=262_144,
        gpu_util=0.92,
        min_vram_gb=110,
        download_gb=82,
        model_args=_TOOLS,
        params={"max_tokens": 16_384, **_STREAM_USAGE},
    ),
    # The original Phase 1 setup for 48 GB cards, kept for cheaper sessions.
    "l40s": Profile(
        key="l40s",
        label="48 GB GPU · Qwen3-Coder-30B-A3B (FP8)",
        gpu_hint="1x L40S / RTX 6000 Ada / A40 (48 GB)",
        model="Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8",
        max_model_len=65_536,
        gpu_util=0.90,
        min_vram_gb=44,
        download_gb=31,
        params={"max_tokens": 8_192, "temperature": 0.2, **_STREAM_USAGE},
    ),
    # Bring your own model: set FORGE_MODEL_NAME (and any flags in FORGE_VLLM_ARGS).
    "custom": Profile(
        key="custom",
        label="Custom model",
        gpu_hint="any",
        model="",
        max_model_len=32_768,
        gpu_util=0.90,
        min_vram_gb=0,
        download_gb=0,
        params={"max_tokens": 8_192, **_STREAM_USAGE},
    ),
}


class ProfileError(ValueError):
    pass


@dataclass(frozen=True)
class Plan:
    """Everything resolved from the profile plus the environment."""
    profile: Profile
    model: str
    max_model_len: int
    gpu_util: float
    extra_args: tuple[str, ...]
    thinking: bool
    default_thinking: str
    params: dict
    env: dict[str, str]

    def vllm_command(self, host: str = "127.0.0.1", port: int = 8000) -> list[str]:
        model_args = self.profile.model_args if self.model == self.profile.model else ()
        return [
            "vllm", "serve", self.model,
            "--host", host, "--port", str(port),
            "--max-model-len", str(self.max_model_len),
            "--gpu-memory-utilization", f"{self.gpu_util:.2f}",
            *COMMON_ARGS, *model_args, *self.extra_args,
        ]


def _get(env: dict[str, str], name: str) -> str:
    return (env.get(name) or "").strip()


def resolve(env: dict[str, str] | None = None) -> Plan:
    env = dict(os.environ if env is None else env)
    key = _get(env, "FORGE_PROFILE").lower() or DEFAULT_PROFILE
    if key not in PROFILES:
        raise ProfileError(f"Unknown FORGE_PROFILE '{key}'. Choose one of: {', '.join(PROFILES)}")
    profile = PROFILES[key]

    model = _get(env, "FORGE_MODEL_NAME") or profile.model
    if not model:
        raise ProfileError("FORGE_PROFILE=custom needs FORGE_MODEL_NAME (a Hugging Face model id)")
    same_model = model == profile.model

    try:
        max_len = int(_get(env, "FORGE_MAX_MODEL_LEN") or profile.max_model_len)
        util = float(_get(env, "FORGE_GPU_UTIL") or profile.gpu_util)
    except ValueError as exc:
        raise ProfileError(f"FORGE_MAX_MODEL_LEN / FORGE_GPU_UTIL must be numbers: {exc}") from exc
    if not 1024 <= max_len <= 10_000_000:
        raise ProfileError("FORGE_MAX_MODEL_LEN must be between 1024 and 10000000")
    if not 0.3 <= util <= 0.98:
        raise ProfileError("FORGE_GPU_UTIL must be between 0.30 and 0.98")

    try:
        extra = tuple(shlex.split(_get(env, "FORGE_VLLM_ARGS")))
    except ValueError as exc:
        raise ProfileError(f"FORGE_VLLM_ARGS could not be parsed: {exc}") from exc

    thinking = profile.thinking and same_model
    default_thinking = _get(env, "FORGE_THINKING").lower() or "medium"
    if default_thinking not in THINKING_LEVELS:
        raise ProfileError(f"FORGE_THINKING must be one of: {', '.join(THINKING_LEVELS)}")

    params = dict(profile.params)
    # A different model than the profile's may not share its token budget.
    if not same_model:
        params = dict(PROFILES["custom"].params)
    return Plan(
        profile=profile, model=model, max_model_len=max_len, gpu_util=util,
        extra_args=extra, thinking=thinking, default_thinking=default_thinking,
        params=params, env=dict(profile.env) if same_model else {},
    )


def thinking_params(level: str | None, default: str) -> dict:
    """Request fields that set how long a Qwen3.x model thinks before answering.

    Sent only to the pod's own model when its profile supports thinking; hosted
    APIs could reject the unknown field.
    """
    level = (level or default or "medium").lower()
    if level == "off":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    effort = {"low": "low", "medium": "medium", "high": "xhigh"}.get(level, "medium")
    return {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": effort}}


def merge_params(*layers: dict) -> dict:
    """Merge request-field layers; nested dicts (chat_template_kwargs) merge one level."""
    out: dict = {}
    for layer in layers:
        for k, v in (layer or {}).items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = {**out[k], **v}
            else:
                out[k] = v
    return out
