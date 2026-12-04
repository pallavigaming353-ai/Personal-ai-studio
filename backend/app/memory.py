"""Local SQLite persistence for ASTRA conversations and user-approved memories."""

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
        CREATE INDEX IF NOT EXISTS idx_turns_conversation
            ON turns(conversation_id, id);
        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL CHECK(length(content) <= 2000),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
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


def create_conversation(conversation_id: str | None = None) -> str:
    identifier = conversation_id or str(uuid.uuid4())
    try:
        uuid.UUID(identifier)
    except (ValueError, TypeError) as exc:
        raise ValueError("conversation_id must be a valid UUID") from exc
    with _db() as db:
        db.execute("INSERT OR IGNORE INTO conversations(id) VALUES (?)", (identifier,))
    return identifier


def save_turn(conversation_id: str, role: str, content: str) -> None:
    if role not in {"user", "assistant"}:
        raise ValueError("Unsupported conversation role")
    with _db() as db:
        db.execute("INSERT OR IGNORE INTO conversations(id) VALUES (?)", (conversation_id,))
        db.execute(
            "INSERT INTO turns(conversation_id, role, content) VALUES (?, ?, ?)",
            (conversation_id, role, content),
        )
        db.execute(
            "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (conversation_id,),
        )


def recent_turns(conversation_id: str, limit: int = 12) -> list[dict[str, str]]:
    with _db() as db:
        rows = db.execute(
            """
            SELECT role, content FROM (
                SELECT id, role, content FROM turns
                WHERE conversation_id = ?
                ORDER BY id DESC LIMIT ?
            ) ORDER BY id ASC
            """,
            (conversation_id, limit),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in rows]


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
        rows = db.execute(
            "SELECT id, content, created_at FROM memories ORDER BY created_at DESC, rowid DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def delete_memory(memory_id: str) -> bool:
    with _db() as db:
        cursor = db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
    return cursor.rowcount > 0


def delete_conversation(conversation_id: str) -> bool:
    with _db() as db:
        cursor = db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
    return cursor.rowcount > 0
