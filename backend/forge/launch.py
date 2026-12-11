"""Pod entry point: check the machine, start vLLM, then serve the platform.

`python -m forge` runs this. On a GPU pod it starts the model server in the
background (its output goes to <data dir>/vllm.log, readable in the UI) and the
web platform in the foreground. Stopping the pod stops both.
"""
from __future__ import annotations

import logging
import os
import signal
from pathlib import Path

import uvicorn

from .config import load_settings
from .profiles import ProfileError, resolve
from .runtime import (CACHE_ENV, ModelProcess, Runtime, cuda_compat_env, detect_gpus, disk_info,
                      model_is_cached, preflight)

log = logging.getLogger("forge.launch")
LOG_ROTATE_BYTES = 20_000_000


def build_runtime(env: dict[str, str]) -> Runtime:
    try:
        plan = resolve(env)
    except ProfileError as exc:
        raise SystemExit(str(exc)) from exc

    data_dir = Path(env.get("FORGE_DATA_DIR") or "./data").resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    log_path = data_dir / "vllm.log"
    if log_path.exists() and log_path.stat().st_size > LOG_ROTATE_BYTES:
        log_path.replace(log_path.with_suffix(".log.1"))

    gpus, gpu_error = detect_gpus()
    skip = env.get("FORGE_SKIP_MODEL", "0") == "1"

    vllm_env = dict(env)
    cache_root = Path(env.get("FORGE_CACHE_DIR") or data_dir.parent / "cache")
    for name, sub in CACHE_ENV.items():
        if not vllm_env.get(name):
            vllm_env[name] = str(cache_root / sub)
            Path(vllm_env[name]).mkdir(parents=True, exist_ok=True)
    for name, value in plan.env.items():
        vllm_env.setdefault(name, value)
    vllm_env.update(cuda_compat_env(vllm_env, gpus[0].driver_major if gpus else 0))

    warnings = [] if skip else preflight(
        plan, gpus, gpu_error, disk_info(data_dir), env.get("CUDA_VERSION", ""),
        model_is_cached(plan.model, env.get("HF_HOME", "")),
    )
    runtime = Runtime(plan=plan, gpus=gpus, gpu_error=gpu_error, warnings=warnings,
                      log_path=log_path, data_dir=data_dir)
    if not skip:
        runtime.model = ModelProcess(plan.vllm_command(), vllm_env, log_path)
    return runtime


def _exit_on_signal(signum, frame) -> None:
    # uvicorn shuts down gracefully on SIGTERM, then re-raises the signal. Turning
    # it into SystemExit lets the `finally` below stop vLLM before the pod exits.
    raise SystemExit(128 + signum)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    signal.signal(signal.SIGTERM, _exit_on_signal)
    env = dict(os.environ)
    if not env.get("FORGE_AUTH_TOKEN", "").strip() and env.get("FORGE_ALLOW_NO_AUTH") != "1":
        # Checked before the model starts, so a missing token never costs a long download.
        raise SystemExit("FORGE_AUTH_TOKEN is not set. Add it as an environment variable in your pod settings.")

    runtime = build_runtime(env)
    plan = runtime.plan
    log.info("profile %s: %s", plan.profile.key, plan.profile.label)
    for g in runtime.gpus:
        log.info("GPU %s: %s, %.0f GB, driver %s", g.index, g.name, g.memory_gb, g.driver)
    for w in runtime.warnings:
        log.warning(w)

    # The platform's settings follow the resolved plan (model name, token budget).
    os.environ["FORGE_MODEL_NAME"] = plan.model
    from .app import create_app

    app = create_app(load_settings(), runtime=runtime)
    try:
        if runtime.model:
            log.info("starting model server: %s", " ".join(runtime.model.command))
            runtime.model.start()
        uvicorn.run(app, host=env.get("FORGE_HOST", "0.0.0.0"), port=int(env.get("FORGE_PORT", "7860")),
                    log_level="info")
    finally:
        if runtime.model:
            log.info("stopping model server")
            runtime.model.stop()


if __name__ == "__main__":
    main()
