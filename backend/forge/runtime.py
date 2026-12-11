"""The pod's machine: GPU checks, CUDA driver compatibility, and the vLLM process.

Everything here is readable from the phone UI (/api/system), because the owner
has no terminal on the pod: a wrong GPU, an old driver, a full volume or a
crashed model server must be visible without SSH.
"""
from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

from .profiles import Plan

log = logging.getLogger("forge.runtime")

# Cache folders on the persistent volume, so the second start of a pod skips
# compiling kernels (torch.compile, Triton, FlashInfer) as well as the download.
CACHE_ENV = {
    "VLLM_CACHE_ROOT": "vllm",
    "TRITON_CACHE_DIR": "triton",
    "FLASHINFER_WORKSPACE_BASE": "flashinfer",
}


# ---- GPUs -----------------------------------------------------------------
@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    memory_mib: int
    driver: str

    @property
    def memory_gb(self) -> float:
        return round(self.memory_mib / 1024, 1)

    @property
    def driver_major(self) -> int:
        try:
            return int(self.driver.split(".")[0])
        except ValueError:
            return 0


def parse_nvidia_smi(text: str) -> list[GpuInfo]:
    """Parse `nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader,nounits`."""
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            gpus.append(GpuInfo(int(parts[0]), parts[1], int(float(parts[2])), parts[3]))
        except ValueError:
            continue
    return gpus


def detect_gpus() -> tuple[list[GpuInfo], str]:
    """Return (gpus, error). Never raises."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return [], "nvidia-smi not found: this machine has no NVIDIA GPU (or no driver)"
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [], f"nvidia-smi failed: {exc}"
    if out.returncode != 0:
        return [], f"nvidia-smi failed: {(out.stderr or out.stdout).strip()[:300]}"
    gpus = parse_nvidia_smi(out.stdout)
    return gpus, "" if gpus else "nvidia-smi reported no GPUs"


# ---- CUDA driver compatibility ------------------------------------------------
def required_driver(cuda_version: str) -> int:
    """Lowest driver branch that runs this CUDA major version natively."""
    try:
        major = int(cuda_version.split(".")[0])
    except ValueError:
        return 0
    return 580 if major >= 13 else 525 if major == 12 else 0


def cuda_compat_env(env: dict[str, str], driver_major: int, compat_dir: str = "/usr/local/cuda/compat") -> dict[str, str]:
    """Env changes so a CUDA 13 image runs on an older data-centre driver.

    vLLM's CUDA 13 images need driver 580+. Hopper cards such as the H200 NVL can
    instead use NVIDIA's forward-compatibility libraries shipped in the image.
    """
    need = required_driver(env.get("CUDA_VERSION", ""))
    if not need or not driver_major or driver_major >= need:
        return {}
    changes = {"VLLM_ENABLE_CUDA_COMPATIBILITY": "1"}
    if Path(compat_dir).is_dir():
        current = env.get("LD_LIBRARY_PATH", "")
        changes["LD_LIBRARY_PATH"] = compat_dir + (f":{current}" if current else "")
    return changes


# ---- disk -----------------------------------------------------------------
def disk_info(path: Path) -> dict:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
    except OSError:
        return {"path": str(path), "free_gb": None, "total_gb": None}
    return {"path": str(probe), "free_gb": round(usage.free / 1e9, 1), "total_gb": round(usage.total / 1e9, 1)}


def preflight(plan: Plan, gpus: list[GpuInfo], gpu_error: str, disk: dict, cuda_version: str,
              model_cached: bool) -> list[str]:
    """Plain-language warnings shown in the UI before anything fails."""
    warnings = []
    if gpu_error:
        warnings.append(f"No GPU detected ({gpu_error}). The model server cannot start; "
                        "use an external provider or set FORGE_SKIP_MODEL=1.")
    elif gpus:
        best = max(g.memory_gb for g in gpus)
        if plan.profile.min_vram_gb and best < plan.profile.min_vram_gb:
            warnings.append(
                f"Profile '{plan.profile.key}' expects {plan.profile.gpu_hint}, but the largest GPU here "
                f"has {best:.0f} GB ({gpus[0].name}). Choose a smaller profile, e.g. FORGE_PROFILE=l40s."
            )
        need = required_driver(cuda_version)
        if need and gpus[0].driver_major and gpus[0].driver_major < need:
            warnings.append(
                f"GPU driver {gpus[0].driver} is older than {need} (needed by CUDA {cuda_version}); "
                "using NVIDIA's compatibility libraries. If the model fails to start, pick a pod "
                "with a newer CUDA version."
            )
    free = disk.get("free_gb")
    if free is not None and not model_cached and plan.profile.download_gb and free < plan.profile.download_gb + 10:
        warnings.append(
            f"Only {free:.0f} GB free on {disk['path']}; the model download is about "
            f"{plan.profile.download_gb} GB. Make the volume bigger."
        )
    return warnings


def model_is_cached(model: str, hf_home: str) -> bool:
    if not model or not hf_home:
        return False
    snap = Path(hf_home) / "hub" / f"models--{model.replace('/', '--')}" / "snapshots"
    return snap.is_dir() and any(snap.iterdir())


# ---- log tail -----------------------------------------------------------------
def tail_lines(path: Path, lines: int = 120, max_bytes: int = 256_000) -> list[str]:
    """Last lines of a log, treating progress-bar carriage returns as line breaks."""
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            data = fh.read().decode("utf-8", "replace")
    except OSError:
        return []
    parts = [p.rstrip() for p in data.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    # Collapse runs of identical progress lines.
    out: deque[str] = deque(maxlen=lines)
    for p in parts:
        if p and (not out or out[-1] != p):
            out.append(p)
    return list(out)


# ---- the model server process ------------------------------------------------
class ModelProcess:
    """Starts, watches and restarts `vllm serve` in its own process group."""

    def __init__(self, command: list[str], env: dict[str, str], log_path: Path):
        self.command = command
        self.env = env
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.started_at: float | None = None
        self.exit_code: int | None = None
        self.restarts = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self.proc and self.proc.poll() is None:
                return
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            logf = self.log_path.open("ab")
            logf.write(f"\n===== starting: {' '.join(self.command)}\n".encode())
            logf.flush()
            try:
                self.proc = subprocess.Popen(self.command, stdout=logf, stderr=subprocess.STDOUT,
                                             env=self.env, start_new_session=True)
            except OSError as exc:
                logf.write(f"===== could not start: {exc}\n".encode())
                self.proc = None
                self.exit_code = -1
                return
            finally:
                logf.close()
            self.started_at = time.time()
            self.exit_code = None
            log.info("model server started (pid %s)", self.proc.pid)

    def stop(self, timeout: float = 30.0) -> None:
        with self._lock:
            proc = self.proc
            if not proc or proc.poll() is not None:
                return
            for sig, wait in ((signal.SIGTERM, timeout), (signal.SIGKILL, 10.0)):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
            self.exit_code = proc.poll()

    def restart(self) -> None:
        self.stop()
        self.restarts += 1
        self.start()

    def status(self) -> dict:
        proc = self.proc
        if proc is None:
            state = "failed" if self.exit_code is not None else "stopped"
        else:
            code = proc.poll()
            if code is None:
                state = "running"
            else:
                self.exit_code = code
                state = "exited"
        return {
            "state": state,
            "pid": proc.pid if proc and state == "running" else None,
            "started_at": self.started_at,
            "uptime_s": round(time.time() - self.started_at) if self.started_at and state == "running" else None,
            "exit_code": self.exit_code,
            "restarts": self.restarts,
        }


@dataclass
class Runtime:
    """What the API reports about this machine. Created by the launcher."""
    plan: Plan
    gpus: list[GpuInfo]
    gpu_error: str
    warnings: list[str]
    log_path: Path
    data_dir: Path
    model: ModelProcess | None = None   # None: FORGE_SKIP_MODEL=1 or no launcher

    def snapshot(self) -> dict:
        p = self.plan
        return {
            "profile": {"key": p.profile.key, "label": p.profile.label, "gpu_hint": p.profile.gpu_hint},
            "model": p.model,
            "max_model_len": p.max_model_len,
            "thinking_supported": p.thinking,
            "default_thinking": p.default_thinking,
            "gpus": [asdict(g) | {"memory_gb": g.memory_gb} for g in self.gpus],
            "gpu_error": self.gpu_error,
            "warnings": list(self.warnings),
            "disk": disk_info(self.data_dir),
            "model_server": self.model.status() if self.model else {"state": "external"},
            "command": p.vllm_command(),
        }
