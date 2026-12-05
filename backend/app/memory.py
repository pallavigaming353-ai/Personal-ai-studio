"""Local SQLite persistence for ASTRA conversations, projects and user-approved memories."""

import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from .config import get_settings

DB_PATH = Path(get_settings().workspace_dir).resolve() / "astra_memory.sqlite3"


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL DEFAULT 'New chat',
            project_id TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_turns_conversation ON turns(conversation_id, id);
        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL CHECK(length(content) <= 2000),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS projects (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL CHECK(length(name) BETWEEN 1 AND 80),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    # Safe migration for databases created by earlier ASTRA versions.
    columns = {row["name"] for row in db.execute("PRAGMA table_info(conversations)")}
    if "title" not in columns:
        db.execute("ALTER TABLE conversations ADD COLUMN title TEXT NOT NULL DEFAULT 'New chat'")
    if "project_id" not in columns:
        db.execute("ALTER TABLE conversations ADD COLUMN project_id TEXT")
    return db


@contextmanager
def _db():
    connection = _connect()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_store() -> None:
    with _db():
        pass


def create_conversation(conversation_id: str | None = None, title: str = "New chat", project_id: str | None = None) -> str:
    identifier = conversation_id or str(uuid.uuid4())
    try:
        uuid.UUID(identifier)
        if project_id:
            uuid.UUID(project_id)
    except (ValueError, TypeError) as exc:
        raise ValueError("Conversation and project IDs must be valid UUIDs") from exc
    with _db() as db:
        if project_id and not db.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone():
            raise ValueError("Project not found")
        db.execute(
            "INSERT OR IGNORE INTO conversations(id, title, project_id) VALUES (?, ?, ?)",
            (identifier, title[:80] or "New chat", project_id),
        )
    return identifier


def save_turn(conversation_id: str, role: str, content: str) -> None:
    if role not in {"user", "assistant"}:
        raise ValueError("Unsupported conversation role")
    with _db() as db:
        db.execute("INSERT OR IGNORE INTO conversations(id) VALUES (?)", (conversation_id,))
        row = db.execute("SELECT title FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        if row and row["title"] == "New chat" and role == "user":
            title = " ".join(content.strip().split())[:72] or "New chat"
            db.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, conversation_id))
        db.execute(
            "INSERT INTO turns(conversation_id, role, content) VALUES (?, ?, ?)",
            (conversation_id, role, content),
        )
        db.execute("UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?", (conversation_id,))


def recent_turns(conversation_id: str, limit: int = 12) -> list[dict[str, str]]:
    with _db() as db:
        rows = db.execute(
            """SELECT role, content FROM (
                SELECT id, role, content FROM turns WHERE conversation_id = ?
                ORDER BY id DESC LIMIT ?
            ) ORDER BY id ASC""",
            (conversation_id, limit),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in rows]


def get_conversation(conversation_id: str) -> dict | None:
    with _db() as db:
        row = db.execute(
            "SELECT id, title, project_id, created_at, updated_at FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        if not row:
            return None
        turns = db.execute(
            "SELECT role, content, created_at FROM turns WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    return {**dict(row), "turns": [dict(turn) for turn in turns]}


def list_conversations(project_id: str | None = None) -> list[dict]:
    with _db() as db:
        if project_id == "none":
            rows = db.execute(
                """SELECT c.id, c.title, c.project_id, c.created_at, c.updated_at,
                   (SELECT content FROM turns t WHERE t.conversation_id=c.id ORDER BY t.id DESC LIMIT 1) AS preview
                   FROM conversations c WHERE c.project_id IS NULL ORDER BY c.updated_at DESC"""
            ).fetchall()
        elif project_id:
            rows = db.execute(
                """SELECT c.id, c.title, c.project_id, c.created_at, c.updated_at,
                   (SELECT content FROM turns t WHERE t.conversation_id=c.id ORDER BY t.id DESC LIMIT 1) AS preview
                   FROM conversations c WHERE c.project_id = ? ORDER BY c.updated_at DESC""",
                (project_id,),
            ).fetchall()
        else:
            rows = db.execute(
                """SELECT c.id, c.title, c.project_id, c.created_at, c.updated_at,
                   (SELECT content FROM turns t WHERE t.conversation_id=c.id ORDER BY t.id DESC LIMIT 1) AS preview
                   FROM conversations c ORDER BY c.updated_at DESC"""
            ).fetchall()
    return [dict(row) for row in rows]


def create_project(name: str) -> dict:
    clean = " ".join(name.strip().split())
    if not clean or len(clean) > 80:
        raise ValueError("Project name must be between 1 and 80 characters")
    identifier = str(uuid.uuid4())
    with _db() as db:
        db.execute("INSERT INTO projects(id, name) VALUES (?, ?)", (identifier, clean))
    return {"id": identifier, "name": clean}


def list_projects() -> list[dict]:
    with _db() as db:
        rows = db.execute(
            """SELECT p.id, p.name, p.created_at, p.updated_at,
               (SELECT COUNT(*) FROM conversations c WHERE c.project_id=p.id) AS conversation_count
               FROM projects p ORDER BY p.updated_at DESC, p.name COLLATE NOCASE"""
        ).fetchall()
    return [dict(row) for row in rows]


def rename_conversation(conversation_id: str, title: str) -> bool:
    clean = " ".join(title.strip().split())
    if not clean or len(clean) > 80:
        raise ValueError("Conversation title must be between 1 and 80 characters")
    with _db() as db:
        cursor = db.execute(
            "UPDATE conversations SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (clean, conversation_id),
        )
    return cursor.rowcount > 0


def move_conversation(conversation_id: str, project_id: str | None) -> bool:
    with _db() as db:
        if not db.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone():
            return False
        if project_id and not db.execute("SELECT 1 FROM projects WHERE id = ?", (project_id,)).fetchone():
            raise ValueError("Project not found")
        db.execute(
            "UPDATE conversations SET project_id = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (project_id, conversation_id),
        )
    return True


def delete_project(project_id: str) -> bool:
    with _db() as db:
        cursor = db.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        if cursor.rowcount:
            db.execute("UPDATE conversations SET project_id = NULL WHERE project_id = ?", (project_id,))
    return cursor.rowcount > 0


def add_memory(content: str) -> dict[str, str]:
    clean = content.strip()
    if not clean:
        raise ValueError("Memory content cannot be empty")
    identifier = str(uuid.uuid4())
    with _db() as db:
        count = db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        if count >= 500:
            raise ValueError("Memory store is full (500 items). Delete old items first.")
        db.execute("INSERT INTO memories(id, content) VALUES (?, ?)", (identifier, clean))
    return {"id": identifier, "content": clean}


def list_memories() -> list[dict[str, str]]:
    with _db() as db:
        rows = db.execute("SELECT id, content, created_at FROM memories ORDER BY created_at DESC, rowid DESC").fetchall()
    return [dict(row) for row in rows]


def delete_memory(memory_id: str) -> bool:
    with _db() as db:
        cursor = db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
    return cursor.rowcount > 0


def delete_conversation(conversation_id: str) -> bool:
    with _db() as db:
        cursor = db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
    return cursor.rowcount > 0
