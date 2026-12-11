"""Projects and their files.

Each project owns a folder under `<data>/projects/<id>/`. All file paths coming
from the browser or the AI go through `resolve_path`, which refuses anything
that would escape that folder (`..`, absolute paths, symlinks).
"""
from __future__ import annotations

import shutil
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, Field, field_validator

from ..db import Database, new_id, now

EDITIONS = {"java", "bedrock"}
FRAMEWORKS = {
    "java": ["paper", "spigot", "purpur", "folia", "velocity", "bungeecord", "fabric", "forge", "neoforge", "datapack"],
    "bedrock": ["addon", "script-api", "resource-pack"],
}
TEXT_SUFFIXES = {
    ".java", ".kt", ".kts", ".gradle", ".yml", ".yaml", ".json", ".mcmeta", ".mcfunction",
    ".properties", ".toml", ".md", ".txt", ".js", ".ts", ".py", ".xml", ".lang", ".cfg", ".gitignore", "",
}


class ProjectError(ValueError):
    pass


class ProjectIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=2000)
    edition: str
    mc_version: str = Field(min_length=1, max_length=20, pattern=r"^[0-9][0-9A-Za-z.\-]*$")
    framework: str

    @field_validator("edition")
    @classmethod
    def _edition(cls, v: str) -> str:
        if v not in EDITIONS:
            raise ValueError(f"edition must be one of {sorted(EDITIONS)}")
        return v

    def check_framework(self) -> None:
        # Never mix Java and Bedrock tooling in one project.
        if self.framework not in FRAMEWORKS[self.edition]:
            raise ProjectError(
                f"framework '{self.framework}' is not valid for {self.edition}; "
                f"choose one of {FRAMEWORKS[self.edition]}"
            )


class ProjectService:
    def __init__(self, db: Database, root: Path, max_file_bytes: int):
        self.db = db
        self.root = root
        self.max_file_bytes = max_file_bytes
        root.mkdir(parents=True, exist_ok=True)

    # ---- projects -------------------------------------------------------
    def create(self, data: ProjectIn) -> dict:
        data.check_framework()
        pid = new_id()
        ts = now()
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO projects (id,name,description,edition,mc_version,framework,created_at,updated_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (pid, data.name, data.description, data.edition, data.mc_version, data.framework, ts, ts),
            )
        self.project_dir(pid).mkdir(parents=True, exist_ok=True)
        self.db.log_event(pid, "project.created", data.name)
        return self.get(pid)

    def list(self) -> list[dict]:
        with self.db.connect() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def get(self, pid: str) -> dict:
        with self.db.connect() as conn:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
        if row is None:
            raise KeyError(pid)
        return dict(row)

    def update(self, pid: str, data: ProjectIn) -> dict:
        data.check_framework()
        self.get(pid)
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE projects SET name=?, description=?, edition=?, mc_version=?, framework=?, updated_at=?"
                " WHERE id=?",
                (data.name, data.description, data.edition, data.mc_version, data.framework, now(), pid),
            )
        self.db.log_event(pid, "project.updated", data.name)
        return self.get(pid)

    def delete(self, pid: str) -> None:
        self.get(pid)
        with self.db.connect() as conn:
            conn.execute("DELETE FROM projects WHERE id = ?", (pid,))
        shutil.rmtree(self.project_dir(pid), ignore_errors=True)

    def touch(self, pid: str) -> None:
        with self.db.connect() as conn:
            conn.execute("UPDATE projects SET updated_at=? WHERE id=?", (now(), pid))

    def history(self, pid: str, limit: int = 100) -> list[dict]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT kind, detail, created_at FROM project_events WHERE project_id=?"
                " ORDER BY created_at DESC LIMIT ?",
                (pid, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- files ----------------------------------------------------------
    def project_dir(self, pid: str) -> Path:
        if not pid.isalnum():
            raise ProjectError("invalid project id")
        return self.root / pid

    def resolve_path(self, pid: str, rel: str) -> Path:
        base = self.project_dir(pid).resolve()
        rel = (rel or "").replace("\\", "/").strip()
        pure = PurePosixPath(rel)
        if not rel or pure.is_absolute() or ".." in pure.parts:
            raise ProjectError("path must be relative and stay inside the project")
        target = base.joinpath(*pure.parts)
        # Refuse symlinks anywhere along the way.
        probe = base
        for part in pure.parts:
            probe = probe / part
            if probe.is_symlink():
                raise ProjectError("symlinks are not allowed in projects")
        if base not in target.resolve().parents and target.resolve() != base:
            raise ProjectError("path escapes the project folder")
        return target

    def tree(self, pid: str) -> list[dict]:
        self.get(pid)
        base = self.project_dir(pid)
        base.mkdir(parents=True, exist_ok=True)
        entries: list[dict] = []
        for path in sorted(base.rglob("*")):
            if path.is_symlink():
                continue
            rel = path.relative_to(base).as_posix()
            if rel.startswith(".git/") or rel == ".git":
                continue
            entries.append({
                "path": rel,
                "type": "dir" if path.is_dir() else "file",
                "size": path.stat().st_size if path.is_file() else None,
            })
        return entries

    def read_file(self, pid: str, rel: str) -> str:
        self.get(pid)
        path = self.resolve_path(pid, rel)
        if not path.is_file():
            raise FileNotFoundError(rel)
        if path.stat().st_size > self.max_file_bytes:
            raise ProjectError("file is too large to open in the editor")
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ProjectError("file is not UTF-8 text") from exc

    def write_file(self, pid: str, rel: str, content: str) -> dict:
        self.get(pid)
        path = self.resolve_path(pid, rel)
        if path.suffix.lower() not in TEXT_SUFFIXES:
            raise ProjectError(f"file type '{path.suffix}' cannot be written as text")
        encoded = content.encode("utf-8")
        if len(encoded) > self.max_file_bytes:
            raise ProjectError("file is too large")
        if path.is_dir():
            raise ProjectError("a folder already exists at that path")
        existed = path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".forge-tmp")
        tmp.write_bytes(encoded)
        tmp.replace(path)
        self.touch(pid)
        self.db.log_event(pid, "file.updated" if existed else "file.created", rel)
        return {"path": rel, "size": len(encoded), "created": not existed}

    def delete_file(self, pid: str, rel: str) -> None:
        self.get(pid)
        path = self.resolve_path(pid, rel)
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
        else:
            raise FileNotFoundError(rel)
        self.touch(pid)
        self.db.log_event(pid, "file.deleted", rel)
