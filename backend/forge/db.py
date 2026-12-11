"""SQLite storage with numbered migrations.

SQLite is the right fit for Phase 1: one user, one machine, zero setup, and the
database file lives on the pod's persistent volume next to the projects. The
schema is plain SQL so moving to PostgreSQL later (multi-user, Phase 7) is a
straightforward port.
"""
from __future__ import annotations

import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

MIGRATIONS: list[str] = [
    # 1: core tables
    """
    CREATE TABLE projects (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        edition TEXT NOT NULL,
        mc_version TEXT NOT NULL,
        framework TEXT NOT NULL,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    );
    CREATE TABLE providers (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        kind TEXT NOT NULL,
        base_url TEXT NOT NULL,
        model TEXT NOT NULL,
        api_key_env TEXT NOT NULL DEFAULT '',
        is_default INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL
    );
    CREATE TABLE conversations (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        title TEXT NOT NULL,
        created_at REAL NOT NULL
    );
    CREATE TABLE messages (
        id TEXT PRIMARY KEY,
        conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        provider_id TEXT,
        model TEXT,
        error TEXT,
        created_at REAL NOT NULL
    );
    CREATE INDEX idx_messages_conv ON messages(conversation_id, created_at);
    CREATE TABLE project_events (
        id TEXT PRIMARY KEY,
        project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        detail TEXT NOT NULL,
        created_at REAL NOT NULL
    );
    CREATE INDEX idx_events_project ON project_events(project_id, created_at);
    """,
    # 2: hardware profiles. The provider seeded for the pod's own GPU becomes
    # "managed": it follows FORGE_PROFILE / FORGE_MODEL_NAME on every start, so
    # moving the volume to a different GPU never leaves a stale model name.
    # params_json holds extra request fields (token budget, sampling, thinking).
    """
    ALTER TABLE providers ADD COLUMN params_json TEXT NOT NULL DEFAULT '{}';
    ALTER TABLE providers ADD COLUMN managed INTEGER NOT NULL DEFAULT 0;
    UPDATE providers SET managed = 1 WHERE id = (
        SELECT id FROM providers WHERE name = 'Local model (vLLM)' ORDER BY created_at LIMIT 1);
    -- Keep the sampling that Phase 1 used for providers people added themselves.
    UPDATE providers SET params_json = '{"temperature": 0.2, "max_tokens": 4096}' WHERE managed = 0;
    ALTER TABLE messages ADD COLUMN meta_json TEXT NOT NULL DEFAULT '{}';
    """,
]


def new_id() -> str:
    return uuid.uuid4().hex


def now() -> float:
    return time.time()


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.migrate()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        # A fresh connection per unit of work keeps this safe to use from the
        # threadpool that runs streaming responses.
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def migrate(self) -> None:
        with self.connect() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
            row = conn.execute("SELECT version FROM schema_version").fetchone()
            current = row["version"] if row else 0
            if row is None:
                conn.execute("INSERT INTO schema_version (version) VALUES (0)")
            for index, sql in enumerate(MIGRATIONS[current:], start=current + 1):
                conn.executescript(sql)
                conn.execute("UPDATE schema_version SET version = ?", (index,))

    def log_event(self, project_id: str, kind: str, detail: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO project_events (id, project_id, kind, detail, created_at) VALUES (?,?,?,?,?)",
                (new_id(), project_id, kind, detail, now()),
            )
