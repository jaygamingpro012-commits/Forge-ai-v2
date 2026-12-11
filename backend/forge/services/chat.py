"""Conversations and streaming replies."""
from __future__ import annotations

import json
import time
from typing import Iterator

from ..db import Database, new_id, now
from ..profiles import merge_params, thinking_params
from ..prompts import build_system_prompt
from ..providers import ChatMessage, ProviderError
from .projects import ProjectService
from .providers import ProviderService


NOT_READY_HINT = ("The model server on this pod is not answering yet. On a fresh pod it downloads and loads the "
                  "model first (often 10-20 minutes). Open Server > Model log to see progress.")


class ChatService:
    def __init__(self, db: Database, projects: ProjectService, providers: ProviderService, history_messages: int,
                 default_thinking: str = "medium"):
        self.db = db
        self.projects = projects
        self.providers = providers
        self.history_messages = history_messages
        self.default_thinking = default_thinking

    def list_conversations(self, project_id: str) -> list[dict]:
        self.projects.get(project_id)
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations WHERE project_id=? ORDER BY created_at DESC", (project_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def create_conversation(self, project_id: str, title: str = "New chat") -> dict:
        self.projects.get(project_id)
        cid = new_id()
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO conversations (id, project_id, title, created_at) VALUES (?,?,?,?)",
                (cid, project_id, title[:80] or "New chat", now()),
            )
        return self.get_conversation(cid)

    def get_conversation(self, cid: str) -> dict:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM conversations WHERE id=?", (cid,)).fetchone()
        if row is None:
            raise KeyError(cid)
        return dict(row)

    def delete_conversation(self, cid: str) -> None:
        self.get_conversation(cid)
        with self.db.connect() as conn:
            conn.execute("DELETE FROM conversations WHERE id=?", (cid,))

    def messages(self, cid: str) -> list[dict]:
        self.get_conversation(cid)
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id=? ORDER BY created_at", (cid,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["meta"] = json.loads(d.pop("meta_json", "") or "{}")
            except ValueError:
                d["meta"] = {}
            out.append(d)
        return out

    def _store(self, cid: str, role: str, content: str, provider: dict | None = None, error: str | None = None,
               meta: dict | None = None) -> str:
        mid = new_id()
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO messages (id,conversation_id,role,content,provider_id,model,error,created_at,meta_json)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (mid, cid, role, content, provider["id"] if provider else None,
                 provider["model"] if provider else None, error, now(), json.dumps(meta or {})),
            )
        return mid

    def request_params(self, provider_row: dict, thinking: str | None) -> dict:
        """Provider params, plus the thinking level when the pod's model supports it."""
        layers = [provider_row.get("params") or {}]
        if provider_row.get("supports_thinking"):
            layers.append(thinking_params(thinking, self.default_thinking))
        return merge_params(*layers)

    def stream_reply(self, cid: str, user_text: str, provider_id: str | None = None,
                     thinking: str | None = None) -> Iterator[str]:
        """Store the user's message, stream the model's reply as SSE lines, then store the reply.

        Runs in a worker thread (Starlette iterates sync generators in a threadpool).
        """
        conv = self.get_conversation(cid)
        project = self.projects.get(conv["project_id"])
        history = self.messages(cid)
        if not history:
            with self.db.connect() as conn:
                conn.execute("UPDATE conversations SET title=? WHERE id=?", (user_text.strip()[:60] or "New chat", cid))
        self._store(cid, "user", user_text)

        provider_row, provider = self.providers.instance(provider_id)
        prompt = build_system_prompt(project, self.projects.tree(project["id"]))
        msgs = [ChatMessage("system", prompt)]
        for m in history[-self.history_messages:]:
            if m["role"] in ("user", "assistant") and not m["error"]:
                msgs.append(ChatMessage(m["role"], m["content"]))
        msgs.append(ChatMessage("user", user_text))

        def sse(event: str, data: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(data)}\n\n"

        params = self.request_params(provider_row, thinking)
        thinks = bool(provider_row.get("supports_thinking"))
        yield sse("start", {"provider": provider_row["name"], "model": provider_row["model"],
                            "thinking": (thinking or self.default_thinking) if thinks else None})
        parts: list[str] = []
        thought_chars = 0
        usage: dict = {}
        finish = ""
        started = time.monotonic()
        first_token: float | None = None

        def meta() -> dict:
            elapsed = time.monotonic() - started
            m = {"seconds": round(elapsed, 2), "thinking_chars": thought_chars}
            if first_token is not None:
                m["first_token_seconds"] = round(first_token - started, 2)
            if usage.get("completion_tokens"):
                m["completion_tokens"] = usage["completion_tokens"]
                gen = elapsed - (first_token - started if first_token is not None else 0)
                m["tokens_per_s"] = round(usage["completion_tokens"] / max(gen, 1e-3), 1)
            if usage.get("prompt_tokens"):
                m["prompt_tokens"] = usage["prompt_tokens"]
            if finish == "length":
                m["truncated"] = True
            return m

        try:
            for ev in provider.stream_chat(msgs, params=params):
                if first_token is None and ev.kind in ("text", "reasoning"):
                    first_token = time.monotonic()
                if ev.kind == "text":
                    parts.append(ev.text)
                    yield sse("token", {"text": ev.text})
                elif ev.kind == "reasoning":
                    thought_chars += len(ev.text)
                    yield sse("thinking", {"text": ev.text})
                elif ev.kind == "usage" and ev.usage:
                    usage = ev.usage
                elif ev.kind == "finish":
                    finish = ev.text
        except ProviderError as exc:
            message = str(exc)
            if provider_row.get("managed") and "Cannot reach model server" in message:
                message = f"{NOT_READY_HINT} ({message})"
            reply = "".join(parts)
            mid = self._store(cid, "assistant", reply, provider_row, error=message, meta=meta())
            yield sse("error", {"message": message, "message_id": mid})
            return
        reply = "".join(parts)
        info = meta()
        if not reply.strip():
            message = ("The model spent its whole token budget thinking and wrote no answer. "
                       "Try again with Thinking set to Low or Off." if thought_chars else
                       "The model returned an empty reply.")
            mid = self._store(cid, "assistant", reply, provider_row, error=message, meta=info)
            yield sse("error", {"message": message, "message_id": mid})
            return
        mid = self._store(cid, "assistant", reply, provider_row, meta=info)
        self.projects.touch(project["id"])
        yield sse("done", {"message_id": mid, "meta": info})
