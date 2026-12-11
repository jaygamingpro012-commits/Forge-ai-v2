"""End-to-end API tests.

Starts the real app with uvicorn and a small stand-in model server that speaks
the OpenAI streaming protocol (test infrastructure only; the app itself has no
canned replies).
"""
from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests
import uvicorn

from forge.app import create_app
from forge.config import Settings

TOKEN = "test-token-123"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StubModel(BaseHTTPRequestHandler):
    last_request: dict = {}

    def log_message(self, *args):  # quiet
        pass

    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": "stub-coder"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        StubModel.last_request = json.loads(self.rfile.read(length))
        last = StubModel.last_request["messages"][-1]["content"]
        if "FAIL" in last:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error":"stub failure"}')
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        reply = ["Here is ", "the file.\n\nFile: plugin.yml\n", "```yaml\nname: Demo\n```"]
        for chunk in reply:
            event = {"choices": [{"delta": {"content": chunk}}]}
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    model_port = free_port()
    model = ThreadingHTTPServer(("127.0.0.1", model_port), StubModel)
    threading.Thread(target=model.serve_forever, daemon=True).start()

    settings = Settings(
        data_dir=tmp_path_factory.mktemp("data"),
        auth_token=TOKEN,
        default_base_url=f"http://127.0.0.1:{model_port}/v1",
        default_model="stub-coder",
        default_api_key_env="",
    )
    app = create_app(settings)
    port = free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    uv = uvicorn.Server(config)
    threading.Thread(target=uv.run, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            requests.get(f"{base}/api/health", timeout=0.2)
            break
        except requests.RequestException:
            time.sleep(0.05)
    yield base, settings
    uv.should_exit = True
    model.shutdown()


def H():
    return {"Authorization": f"Bearer {TOKEN}"}


def make_project(base, **over):
    data = {"name": "JJK RPG", "description": "Cursed techniques", "edition": "java",
            "mc_version": "1.21.4", "framework": "paper"} | over
    return requests.post(f"{base}/api/projects", json=data, headers=H())


def test_auth_required(server):
    base, _ = server
    assert requests.get(f"{base}/api/health").status_code == 200
    assert requests.get(f"{base}/api/projects").status_code == 401
    assert requests.get(f"{base}/api/projects", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert requests.get(f"{base}/api/projects", headers=H()).status_code == 200


def test_frontend_served(server):
    base, _ = server
    r = requests.get(f"{base}/")
    assert r.status_code == 200 and "Minecraft Forge AI" in r.text
    assert requests.get(f"{base}/app.js").status_code == 200


def test_project_crud_and_validation(server):
    base, settings = server
    r = make_project(base)
    assert r.status_code == 201, r.text
    p = r.json()
    assert (settings.projects_dir / p["id"]).is_dir()

    # Java and Bedrock tooling cannot be mixed.
    bad = make_project(base, edition="bedrock", framework="paper")
    assert bad.status_code == 400 and "not valid for bedrock" in bad.json()["error"]
    assert make_project(base, edition="pc").status_code == 400
    assert make_project(base, mc_version="../x").status_code == 400

    upd = requests.put(f"{base}/api/projects/{p['id']}", headers=H(),
                       json={"name": "JJK RPG 2", "description": "", "edition": "java",
                             "mc_version": "1.21.4", "framework": "purpur"})
    assert upd.status_code == 200 and upd.json()["framework"] == "purpur"

    # Delete needs the exact name typed as confirmation.
    assert requests.delete(f"{base}/api/projects/{p['id']}", headers=H()).status_code == 400
    ok = requests.delete(f"{base}/api/projects/{p['id']}?confirm=JJK%20RPG%202", headers=H())
    assert ok.status_code == 200
    assert not (settings.projects_dir / p["id"]).exists()
    assert requests.get(f"{base}/api/projects/{p['id']}", headers=H()).status_code == 404


def test_files_and_path_safety(server):
    base, settings = server
    pid = make_project(base).json()["id"]
    url = f"{base}/api/projects/{pid}/file"

    w = requests.put(url, params={"path": "src/main/resources/plugin.yml"}, json={"content": "name: Demo\n"}, headers=H())
    assert w.status_code == 200 and w.json()["created"] is True
    r = requests.get(url, params={"path": "src/main/resources/plugin.yml"}, headers=H())
    assert r.json()["content"] == "name: Demo\n"

    tree = requests.get(f"{base}/api/projects/{pid}/tree", headers=H()).json()
    assert {"path": "src/main/resources/plugin.yml", "type": "file", "size": 11} in tree

    for evil in ["../escape.txt", "/etc/passwd", "a/../../b.txt", ""]:
        resp = requests.put(url, params={"path": evil}, json={"content": "x"}, headers=H())
        assert resp.status_code == 400, evil
    assert not (settings.projects_dir / "escape.txt").exists()

    # Symlink planted inside the project must not be followed.
    (settings.projects_dir / pid / "link").symlink_to("/etc")
    assert requests.get(url, params={"path": "link/hostname"}, headers=H()).status_code == 400

    assert requests.put(url, params={"path": "evil.jar"}, json={"content": "x"}, headers=H()).status_code == 400
    assert requests.delete(url, params={"path": "src/main/resources/plugin.yml"}, headers=H()).status_code == 400
    d = requests.delete(url, params={"path": "src/main/resources/plugin.yml", "confirm": "true"}, headers=H())
    assert d.status_code == 200

    hist = requests.get(f"{base}/api/projects/{pid}", headers=H()).json()["history"]
    kinds = [h["kind"] for h in hist]
    assert "file.created" in kinds and "file.deleted" in kinds


def read_sse(resp):
    events = []
    for block in resp.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_chat_streams_and_persists(server):
    base, _ = server
    pid = make_project(base, name="Chat test").json()["id"]
    requests.put(f"{base}/api/projects/{pid}/file", params={"path": "build.gradle.kts"},
                 json={"content": "plugins { java }"}, headers=H())
    conv = requests.post(f"{base}/api/projects/{pid}/conversations", json={}, headers=H()).json()

    resp = requests.post(f"{base}/api/conversations/{conv['id']}/messages",
                         json={"message": "Make a plugin.yml"}, headers=H())
    assert resp.status_code == 200
    events = read_sse(resp)
    assert events[0][0] == "start" and events[0][1]["model"] == "stub-coder"
    text = "".join(d["text"] for e, d in events if e == "token")
    assert "name: Demo" in text and events[-1][0] == "done"

    # The model received project context in its system prompt.
    sent = StubModel.last_request["messages"]
    assert sent[0]["role"] == "system"
    assert "Minecraft version: 1.21.4" in sent[0]["content"] and "build.gradle.kts" in sent[0]["content"]

    detail = requests.get(f"{base}/api/conversations/{conv['id']}", headers=H()).json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
    assert detail["title"] == "Make a plugin.yml"

    # Second turn carries history.
    requests.post(f"{base}/api/conversations/{conv['id']}/messages", json={"message": "again"}, headers=H())
    roles = [m["role"] for m in StubModel.last_request["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_chat_reports_model_errors(server):
    base, _ = server
    pid = make_project(base, name="Err test").json()["id"]
    conv = requests.post(f"{base}/api/projects/{pid}/conversations", json={}, headers=H()).json()
    events = read_sse(requests.post(f"{base}/api/conversations/{conv['id']}/messages",
                                    json={"message": "FAIL please"}, headers=H()))
    assert events[-1][0] == "error" and "HTTP 500" in events[-1][1]["message"]
    msgs = requests.get(f"{base}/api/conversations/{conv['id']}", headers=H()).json()["messages"]
    assert msgs[-1]["error"]
    assert requests.post(f"{base}/api/conversations/{conv['id']}/messages", json={"message": " "}, headers=H()).status_code == 400


def test_providers(server):
    base, _ = server
    provs = requests.get(f"{base}/api/providers", headers=H()).json()
    assert len(provs) == 1 and provs[0]["is_default"]
    health = requests.get(f"{base}/api/providers/{provs[0]['id']}/health", headers=H()).json()
    assert health["ok"] and health["models"] == ["stub-coder"]

    bad_env = requests.post(f"{base}/api/providers", headers=H(), json={
        "name": "X", "base_url": "https://openrouter.ai/api/v1", "model": "m", "api_key_env": "sk-secret-value"})
    assert bad_env.status_code == 400  # a raw key must not be stored

    new = requests.post(f"{base}/api/providers", headers=H(), json={
        "name": "Offline", "base_url": "http://127.0.0.1:9/v1", "model": "m", "is_default": True}).json()
    listed = {p["id"]: p for p in requests.get(f"{base}/api/providers", headers=H()).json()}
    assert listed[new["id"]]["is_default"] and not listed[provs[0]["id"]]["is_default"]
    h = requests.get(f"{base}/api/providers/{new['id']}/health", headers=H()).json()
    assert h["ok"] is False and "Unreachable" in h["detail"]

    requests.delete(f"{base}/api/providers/{new['id']}", headers=H())
    remaining = requests.get(f"{base}/api/providers", headers=H()).json()
    assert len(remaining) == 1 and remaining[0]["is_default"]
    assert requests.delete(f"{base}/api/providers/{remaining[0]['id']}", headers=H()).status_code == 400


def test_refuses_to_start_without_token(tmp_path, monkeypatch):
    monkeypatch.delenv("FORGE_ALLOW_NO_AUTH", raising=False)
    s = Settings(data_dir=tmp_path, auth_token="", default_base_url="http://x/v1", default_model="m", default_api_key_env="")
    with pytest.raises(SystemExit):
        create_app(s)
