"""Tests for the H200 NVL profile, the launcher and thinking-model support.

No GPU is needed: nvidia-smi output is parsed from samples, and `vllm` is
replaced by a small fake program for the process-manager tests.
"""
from __future__ import annotations

import json
import os
import socket
import sqlite3
import stat
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests
import uvicorn

from forge.app import create_app
from forge.config import Settings
from forge.db import MIGRATIONS, Database
from forge.launch import build_runtime
from forge.profiles import PROFILES, ProfileError, merge_params, resolve, thinking_params
from forge.runtime import (ModelProcess, Runtime, cuda_compat_env, parse_nvidia_smi, preflight, required_driver,
                           tail_lines)

TOKEN = "h200-test-token"
QWEN = "Qwen/Qwen3.8-27B"
H200_SMI = "0, NVIDIA H200 NVL, 143771, 570.124.06\n"
L40S_SMI = "0, NVIDIA L40S, 46068, 575.57.08\n"


# ---- profiles ---------------------------------------------------------------
def test_default_profile_is_h200_nvl():
    plan = resolve({})
    assert plan.profile.key == "h200-nvl" and plan.model == QWEN and plan.thinking
    cmd = plan.vllm_command()
    assert cmd[:3] == ["vllm", "serve", QWEN]
    joined = " ".join(cmd)
    assert "--max-model-len 262144" in joined and "--gpu-memory-utilization 0.92" in joined
    assert "--reasoning-parser qwen3" in joined and "--max-num-seqs 16" in joined
    assert "--tool-call-parser qwen3_coder" in joined
    i = cmd.index("--limit-mm-per-prompt")
    assert json.loads(cmd[i + 1]) == {"image": 0, "video": 0}
    assert plan.params["max_tokens"] == 32768 and plan.params["stream_options"] == {"include_usage": True}
    assert plan.env == {"VLLM_USE_RUST_FRONTEND": "1"}


def test_every_profile_builds_a_command():
    for key, prof in PROFILES.items():
        env = {"FORGE_PROFILE": key}
        if not prof.model:
            env["FORGE_MODEL_NAME"] = "org/some-model"
        cmd = resolve(env).vllm_command()
        assert cmd[0:2] == ["vllm", "serve"] and "--host" in cmd and cmd[cmd.index("--port") + 1] == "8000"


def test_fast_profile_uses_fp8_and_mtp():
    cmd = resolve({"FORGE_PROFILE": "h200-nvl-fast"}).vllm_command()
    assert cmd[2] == "Qwen/Qwen3.8-27B-FP8"
    spec = json.loads(cmd[cmd.index("--speculative-config") + 1])
    assert spec == {"method": "mtp", "num_speculative_tokens": 3}


def test_overrides_and_model_specific_flags():
    plan = resolve({"FORGE_MODEL_NAME": "org/other", "FORGE_MAX_MODEL_LEN": "131072",
                    "FORGE_GPU_UTIL": "0.85", "FORGE_VLLM_ARGS": "--enforce-eager --seed '7'"})
    cmd = plan.vllm_command()
    # Qwen3.8-only flags are dropped for a different model; thinking turns off.
    assert "--reasoning-parser" not in cmd and "--limit-mm-per-prompt" not in cmd
    assert not plan.thinking and plan.env == {}
    assert cmd[-3:] == ["--enforce-eager", "--seed", "7"]
    assert "131072" in cmd and "0.85" in cmd


@pytest.mark.parametrize("env, msg", [
    ({"FORGE_PROFILE": "h300"}, "Unknown FORGE_PROFILE"),
    ({"FORGE_PROFILE": "custom"}, "needs FORGE_MODEL_NAME"),
    ({"FORGE_GPU_UTIL": "1.5"}, "FORGE_GPU_UTIL"),
    ({"FORGE_MAX_MODEL_LEN": "lots"}, "must be numbers"),
    ({"FORGE_THINKING": "max"}, "FORGE_THINKING"),
    ({"FORGE_VLLM_ARGS": "--x 'unclosed"}, "could not be parsed"),
])
def test_bad_settings_are_explained(env, msg):
    with pytest.raises(ProfileError, match=msg):
        resolve(env)


def test_thinking_params():
    assert thinking_params("off", "medium") == {"chat_template_kwargs": {"enable_thinking": False}}
    assert thinking_params(None, "low")["chat_template_kwargs"]["reasoning_effort"] == "low"
    assert thinking_params("high", "medium")["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
    merged = merge_params({"max_tokens": 5, "chat_template_kwargs": {"a": 1}}, {"chat_template_kwargs": {"b": 2}})
    assert merged == {"max_tokens": 5, "chat_template_kwargs": {"a": 1, "b": 2}}


# ---- machine checks -----------------------------------------------------------
def test_parse_nvidia_smi_and_driver_compat(tmp_path):
    gpus = parse_nvidia_smi(H200_SMI + "garbage line\n")
    assert len(gpus) == 1 and gpus[0].name == "NVIDIA H200 NVL" and gpus[0].memory_gb == 140.4
    assert gpus[0].driver_major == 570
    assert required_driver("13.0.2") == 580 and required_driver("12.8.1") == 525 and required_driver("") == 0

    compat = tmp_path / "compat"
    compat.mkdir()
    env = {"CUDA_VERSION": "13.0.2", "LD_LIBRARY_PATH": "/usr/lib"}
    changes = cuda_compat_env(env, 570, str(compat))
    assert changes == {"VLLM_ENABLE_CUDA_COMPATIBILITY": "1", "LD_LIBRARY_PATH": f"{compat}:/usr/lib"}
    assert cuda_compat_env(env, 580, str(compat)) == {}           # new enough driver
    assert cuda_compat_env({"CUDA_VERSION": "12.9"}, 570) == {}   # CUDA 12 image


def test_preflight_warnings():
    plan = resolve({})
    big_disk = {"path": "/workspace", "free_gb": 500.0}
    assert preflight(plan, parse_nvidia_smi(H200_SMI.replace("570", "590")), "", big_disk, "13.0", False) == []

    small = preflight(plan, parse_nvidia_smi(L40S_SMI), "", big_disk, "12.9", False)
    assert len(small) == 1 and "FORGE_PROFILE=l40s" in small[0]

    old_driver = preflight(plan, parse_nvidia_smi(H200_SMI), "", big_disk, "13.0.2", False)
    assert len(old_driver) == 1 and "compatibility libraries" in old_driver[0]

    tiny_disk = {"path": "/workspace", "free_gb": 40.0}
    assert any("Make the volume bigger" in w for w in preflight(plan, [], "no gpu", tiny_disk, "", False))
    # Already downloaded: free space is no longer a concern.
    assert not any("volume" in w for w in preflight(plan, [], "", tiny_disk, "", True))


def test_tail_lines_handles_progress_bars(tmp_path):
    log = tmp_path / "vllm.log"
    log.write_bytes(b"start\nDownloading: 10%\rDownloading: 50%\rDownloading: 50%\rDownloading: 100%\nready\n")
    assert tail_lines(log, 3) == ["Downloading: 50%", "Downloading: 100%", "ready"]
    assert tail_lines(tmp_path / "missing.log") == []


# ---- process manager with a fake vllm ------------------------------------------
@pytest.fixture()
def fake_vllm(tmp_path, monkeypatch):
    """A stand-in `vllm` executable that logs its arguments and environment, then waits."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "vllm"
    exe.write_text(
        f"#!{sys.executable}\n"
        "import json, os, signal, sys, time\n"
        "print('ARGS ' + json.dumps(sys.argv[1:]), flush=True)\n"
        "print('ENV ' + json.dumps({k: os.environ.get(k) for k in "
        "['VLLM_CACHE_ROOT', 'TRITON_CACHE_DIR', 'VLLM_USE_RUST_FRONTEND', 'VLLM_ENABLE_CUDA_COMPATIBILITY']}), flush=True)\n"
        "signal.signal(signal.SIGTERM, lambda *a: (print('got SIGTERM', flush=True), sys.exit(0)))\n"
        "while True: time.sleep(0.1)\n"
    )
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")
    return exe


def wait_for(pred, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def test_launcher_starts_and_stops_model_server(tmp_path, fake_vllm, monkeypatch):
    monkeypatch.setattr("forge.launch.detect_gpus", lambda: (parse_nvidia_smi(H200_SMI.replace("570", "590")), ""))
    monkeypatch.setattr("forge.launch.disk_info", lambda path: {"path": str(path), "free_gb": 900.0})
    env = dict(os.environ) | {"FORGE_DATA_DIR": str(tmp_path / "forge-data"), "CUDA_VERSION": "13.0.2"}
    rt = build_runtime(env)
    assert rt.warnings == [] and rt.model is not None
    rt.model.start()
    try:
        assert wait_for(lambda: "ENV" in "".join(tail_lines(rt.log_path)))
        lines = tail_lines(rt.log_path)
        args = json.loads(next(line for line in lines if line.startswith("ARGS "))[5:])
        envs = json.loads(next(line for line in lines if line.startswith("ENV "))[4:])
        assert args[:2] == ["serve", QWEN]
        assert envs["VLLM_CACHE_ROOT"] == str(tmp_path / "cache" / "vllm")
        assert envs["TRITON_CACHE_DIR"] == str(tmp_path / "cache" / "triton")
        assert envs["VLLM_USE_RUST_FRONTEND"] == "1" and envs["VLLM_ENABLE_CUDA_COMPATIBILITY"] is None
        assert rt.model.status()["state"] == "running"

        rt.model.restart()
        assert rt.model.status()["restarts"] == 1 and rt.model.status()["state"] == "running"
        assert wait_for(lambda: "got SIGTERM" in "".join(tail_lines(rt.log_path)))
        # Let the restarted server finish starting before stopping it.
        assert wait_for(lambda: sum(line.startswith("ENV ") for line in tail_lines(rt.log_path)) == 2)
    finally:
        rt.model.stop()
    st = rt.model.status()
    assert st["state"] == "exited" and st["exit_code"] == 0


def test_pod_stop_also_stops_model_server(tmp_path, fake_vllm):
    """`python -m forge` gets SIGTERM when the pod stops; vLLM must not be left running."""
    import signal
    import subprocess

    data = tmp_path / "forge-data"
    env = dict(os.environ) | {"FORGE_AUTH_TOKEN": "t", "FORGE_DATA_DIR": str(data), "FORGE_PORT": str(free_port()),
                              "FORGE_HOST": "127.0.0.1"}
    backend = Path(__file__).resolve().parents[1]
    proc = subprocess.Popen([sys.executable, "-m", "forge"], cwd=backend, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        log = data / "vllm.log"
        assert wait_for(lambda: "ENV " in "".join(tail_lines(log)), 20)
        proc.send_signal(signal.SIGTERM)
        proc.wait(30)
        assert wait_for(lambda: "got SIGTERM" in "".join(tail_lines(log)), 10)
    finally:
        if proc.poll() is None:
            proc.kill()


def test_launcher_reports_missing_vllm(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))  # no vllm here
    mp = ModelProcess(["vllm", "serve", "x"], {"PATH": str(tmp_path)}, tmp_path / "vllm.log")
    mp.start()
    assert mp.status()["state"] == "failed"
    assert any("could not start" in line for line in tail_lines(tmp_path / "vllm.log"))


def test_launcher_old_driver_enables_compat(tmp_path, monkeypatch):
    monkeypatch.setattr("forge.launch.detect_gpus", lambda: (parse_nvidia_smi(H200_SMI), ""))
    monkeypatch.setattr("forge.launch.disk_info", lambda path: {"path": str(path), "free_gb": 900.0})
    env = {"FORGE_DATA_DIR": str(tmp_path / "d"), "CUDA_VERSION": "13.0.2", "PATH": os.environ["PATH"]}
    rt = build_runtime(env)
    assert rt.model.env["VLLM_ENABLE_CUDA_COMPATIBILITY"] == "1"
    assert len(rt.warnings) == 1 and "compatibility" in rt.warnings[0]
    skip = build_runtime(env | {"FORGE_SKIP_MODEL": "1"})
    assert skip.model is None and skip.warnings == []


# ---- API with a thinking model -------------------------------------------------
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ThinkingModel(BaseHTTPRequestHandler):
    """Streams like vLLM serving Qwen3.8 with --reasoning-parser qwen3."""
    last_request: dict = {}

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": QWEN}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        ThinkingModel.last_request = req
        last = req["messages"][-1]["content"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        send({"choices": [{"delta": {"role": "assistant"}}]})
        send({"choices": [{"delta": {"reasoning_content": "The user wants "}}]})
        send({"choices": [{"delta": {"reasoning": "a heal command."}}]})  # newer vLLM field name
        if "ONLYTHINK" in last:
            send({"choices": [{"delta": {}, "finish_reason": "length"}]})
        else:
            send({"choices": [{"delta": {"content": "File: src/Heal.java\n"}}]})
            send({"choices": [{"delta": {"content": "```java\nclass Heal {}\n```"}, "finish_reason": "stop"}]})
        send({"choices": [], "usage": {"prompt_tokens": 900, "completion_tokens": 120, "total_tokens": 1020}})
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture(scope="module")
def h200_server(tmp_path_factory):
    model_port = free_port()
    model = ThreadingHTTPServer(("127.0.0.1", model_port), ThinkingModel)
    threading.Thread(target=model.serve_forever, daemon=True).start()
    data = tmp_path_factory.mktemp("h200data")
    plan = resolve({"FORGE_THINKING": "low"})
    settings = Settings(data_dir=data, auth_token=TOKEN, default_base_url=f"http://127.0.0.1:{model_port}/v1",
                        default_model=plan.model, default_api_key_env="", plan=plan)
    runtime = Runtime(plan=plan, gpus=parse_nvidia_smi(H200_SMI), gpu_error="", warnings=["test warning"],
                      log_path=data / "vllm.log", data_dir=data)
    (data / "vllm.log").write_text("Loading weights\nApplication startup complete.\n")
    app = create_app(settings, runtime=runtime)
    port = free_port()
    uv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=uv.run, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    assert wait_for(lambda: _up(base))
    yield base
    uv.should_exit = True
    model.shutdown()


def _up(base):
    try:
        return requests.get(f"{base}/api/health", timeout=0.2).ok
    except requests.RequestException:
        return False


def H():
    return {"Authorization": f"Bearer {TOKEN}"}


def read_sse(resp):
    events = []
    for block in resp.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_system_endpoints(h200_server):
    base = h200_server
    assert requests.get(f"{base}/api/system").status_code == 401
    s = requests.get(f"{base}/api/system", headers=H()).json()
    assert s["profile"]["key"] == "h200-nvl" and s["model"] == QWEN and s["thinking_supported"]
    assert s["gpus"][0]["name"] == "NVIDIA H200 NVL" and s["warnings"] == ["test warning"]
    assert s["model_server"] == {"state": "external"} and s["disk"]["free_gb"] > 0
    log = requests.get(f"{base}/api/system/log?lines=50", headers=H()).json()
    assert log["lines"][-1] == "Application startup complete."
    r = requests.post(f"{base}/api/system/model/restart?confirm=true", headers=H())
    assert r.status_code == 400 and "not managed" in r.json()["error"]
    meta = requests.get(f"{base}/api/meta", headers=H()).json()
    assert meta["default_thinking"] == "low" and "high" in meta["thinking_levels"]


def test_thinking_chat(h200_server):
    base = h200_server
    prov = requests.get(f"{base}/api/providers", headers=H()).json()
    assert prov[0]["managed"] and prov[0]["supports_thinking"] and prov[0]["params"]["max_tokens"] == 32768

    pid = requests.post(f"{base}/api/projects", headers=H(), json={
        "name": "Heal", "description": "", "edition": "java", "mc_version": "1.21.4", "framework": "paper"}).json()["id"]
    cid = requests.post(f"{base}/api/projects/{pid}/conversations", json={}, headers=H()).json()["id"]

    events = read_sse(requests.post(f"{base}/api/conversations/{cid}/messages", headers=H(),
                                    json={"message": "Make /heal"}))
    kinds = [e for e, _ in events]
    assert kinds[0] == "start" and events[0][1]["thinking"] == "low"
    assert "".join(d["text"] for e, d in events if e == "thinking") == "The user wants a heal command."
    answer = "".join(d["text"] for e, d in events if e == "token")
    assert "The user wants" not in answer and "class Heal" in answer
    done = events[-1]
    assert done[0] == "done" and done[1]["meta"]["completion_tokens"] == 120
    assert done[1]["meta"]["thinking_chars"] == len("The user wants a heal command.")

    req = ThinkingModel.last_request
    assert req["model"] == QWEN and req["max_tokens"] == 32768 and req["stream"] is True
    assert req["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}
    assert req["stream_options"] == {"include_usage": True}

    # Per-message override, and validation.
    read_sse(requests.post(f"{base}/api/conversations/{cid}/messages", headers=H(),
                           json={"message": "again", "thinking": "off"}))
    assert ThinkingModel.last_request["chat_template_kwargs"] == {"enable_thinking": False}
    assert requests.post(f"{base}/api/conversations/{cid}/messages", headers=H(),
                         json={"message": "x", "thinking": "max"}).status_code == 400

    # Stored history keeps answers only, with speed info.
    msgs = requests.get(f"{base}/api/conversations/{cid}", headers=H()).json()["messages"]
    assert msgs[1]["meta"]["completion_tokens"] == 120 and "The user wants" not in msgs[1]["content"]

    # A reply that is all thinking is reported, not shown as an empty answer.
    ev = read_sse(requests.post(f"{base}/api/conversations/{cid}/messages", headers=H(),
                                json={"message": "ONLYTHINK"}))
    assert ev[-1][0] == "error" and "token budget thinking" in ev[-1][1]["message"]


def test_managed_provider_rules(h200_server):
    base = h200_server
    managed = next(p for p in requests.get(f"{base}/api/providers", headers=H()).json() if p["managed"])
    body = {"name": "My H200", "base_url": managed["base_url"], "model": managed["model"], "is_default": True}
    assert requests.put(f"{base}/api/providers/{managed['id']}", json=body, headers=H()).json()["name"] == "My H200"
    r = requests.put(f"{base}/api/providers/{managed['id']}", json=body | {"model": "other"}, headers=H())
    assert r.status_code == 400 and "FORGE_PROFILE" in r.json()["error"]
    other = requests.post(f"{base}/api/providers", headers=H(), json={
        "name": "Hosted", "base_url": "https://example.com/v1", "model": "m",
        "params": {"temperature": 0.3, "max_tokens": 2000}}).json()
    assert other["params"] == {"temperature": 0.3, "max_tokens": 2000} and not other["supports_thinking"]
    assert requests.delete(f"{base}/api/providers/{managed['id']}", headers=H()).status_code == 400
    for bad in ({"model": "x"}, {"api_key": "abc"}, {"x": "sk-live-123"}):
        r = requests.post(f"{base}/api/providers", headers=H(), json={
            "name": "Bad", "base_url": "https://example.com/v1", "model": "m", "params": bad})
        assert r.status_code == 400, bad
    requests.delete(f"{base}/api/providers/{other['id']}", headers=H())


# ---- upgrading an existing Phase 1 volume ----------------------------------------
def test_phase1_database_upgrade(tmp_path):
    db_path = tmp_path / "forge.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(MIGRATIONS[0])
    conn.execute("CREATE TABLE schema_version (version INTEGER NOT NULL)")
    conn.execute("INSERT INTO schema_version VALUES (1)")
    conn.execute("INSERT INTO providers (id,name,kind,base_url,model,api_key_env,is_default,created_at)"
                 " VALUES ('a','Local model (vLLM)','openai_compatible','http://127.0.0.1:8000/v1',"
                 "'Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8','FORGE_MODEL_API_KEY',1,1)")
    conn.execute("INSERT INTO providers (id,name,kind,base_url,model,api_key_env,is_default,created_at)"
                 " VALUES ('b','OpenRouter','openai_compatible','https://openrouter.ai/api/v1','m','OR_KEY',0,2)")
    conn.commit()
    conn.close()

    plan = resolve({})
    settings = Settings(data_dir=tmp_path, auth_token=TOKEN, default_base_url="http://127.0.0.1:8000/v1",
                        default_model=plan.model, default_api_key_env="FORGE_MODEL_API_KEY", plan=plan)
    app = create_app(settings, runtime=Runtime(plan=plan, gpus=[], gpu_error="", warnings=[],
                                               log_path=tmp_path / "vllm.log", data_dir=tmp_path))
    provs = {p["id"]: p for p in app.state.services.providers.list()}
    assert provs["a"]["managed"] and provs["a"]["model"] == QWEN and provs["a"]["is_default"]
    assert provs["a"]["params"]["max_tokens"] == 32768
    assert not provs["b"]["managed"] and provs["b"]["params"] == {"temperature": 0.2, "max_tokens": 4096}
    assert Database(db_path).connect  # migrations are idempotent on reopen
    with sqlite3.connect(db_path) as c:
        assert c.execute("SELECT version FROM schema_version").fetchone()[0] == len(MIGRATIONS)
