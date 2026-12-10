"""PostgreSQL-backed, tenant-scoped ASTRA workspace data.

Every operation requires an internal ASTRA owner ID resolved from a verified
Clerk session. No function accepts a client-supplied owner ID from request data.
"""
from __future__ import annotations

import uuid
from contextlib import contextmanager
from typing import Iterator

import psycopg
from psycopg.rows import dict_row

from .config import get_settings


class WorkspaceStoreError(ValueError):
    pass


@contextmanager
def _db() -> Iterator:
    settings = get_settings()
    if not settings.database_url:
        raise RuntimeError("ASTRA PostgreSQL storage is not configured.")
    with psycopg.connect(settings.database_url, row_factory=dict_row, connect_timeout=10) as db:
        yield db


def initialize_store() -> None:
    """Apply idempotent PostgreSQL schema migrations for tenant-owned workspace data."""
    with _db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_identities (
                id TEXT PRIMARY KEY,
                clerk_user_id TEXT NOT NULL UNIQUE,
                email TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                last_login_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        db.execute("ALTER TABLE astra_identities ALTER COLUMN email DROP NOT NULL")
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_workspaces (
                id UUID PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                name TEXT NOT NULL CHECK(char_length(name) BETWEEN 1 AND 120),
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_projects (
                id UUID PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                name TEXT NOT NULL CHECK(char_length(name) BETWEEN 1 AND 80),
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_conversations (
                id UUID PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                workspace_id UUID REFERENCES astra_workspaces(id) ON DELETE SET NULL,
                project_id UUID REFERENCES astra_projects(id) ON DELETE SET NULL,
                title TEXT NOT NULL DEFAULT 'New chat',
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        db.execute("""
            ALTER TABLE astra_conversations
            ADD COLUMN IF NOT EXISTS project_id UUID REFERENCES astra_projects(id) ON DELETE SET NULL
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_turns (
                id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                conversation_id UUID NOT NULL REFERENCES astra_conversations(id) ON DELETE CASCADE,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK(role IN ('user','assistant')),
                content TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_memories (
                id UUID PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                content TEXT NOT NULL CHECK(char_length(content) <= 2000),
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        for statement in (
            "CREATE INDEX IF NOT EXISTS idx_astra_workspaces_owner ON astra_workspaces(owner_id,updated_at DESC)",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_astra_workspaces_owner_name ON astra_workspaces(owner_id,name)",
            "CREATE INDEX IF NOT EXISTS idx_astra_projects_owner ON astra_projects(owner_id,updated_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_astra_conversations_owner_updated ON astra_conversations(owner_id,updated_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_astra_conversations_project_owner ON astra_conversations(owner_id,project_id,updated_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_astra_turns_owner_conversation ON astra_turns(owner_id,conversation_id,id)",
            "CREATE INDEX IF NOT EXISTS idx_astra_memories_owner_created ON astra_memories(owner_id,created_at DESC)",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_astra_workspaces_id_owner_unique ON astra_workspaces(id,owner_id)",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_astra_projects_id_owner_unique ON astra_projects(id,owner_id)",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_astra_conversations_id_owner_unique ON astra_conversations(id,owner_id)",
        ):
            db.execute(statement)
        constraint_names = (
            "fk_astra_conversations_workspace_owner",
            "fk_astra_conversations_project_owner",
            "fk_astra_turns_conversation_owner",
        )
        existing_constraints = {
            row["conname"] for row in db.execute(
                "SELECT conname::text AS conname FROM pg_constraint WHERE conname::text = ANY(%s)",
                (list(constraint_names),),
            ).fetchall()
        }
        if "fk_astra_conversations_workspace_owner" not in existing_constraints:
            db.execute("""
                ALTER TABLE astra_conversations
                ADD CONSTRAINT fk_astra_conversations_workspace_owner
                FOREIGN KEY(workspace_id,owner_id) REFERENCES astra_workspaces(id,owner_id)
            """)
        if "fk_astra_conversations_project_owner" not in existing_constraints:
            db.execute("""
                ALTER TABLE astra_conversations
                ADD CONSTRAINT fk_astra_conversations_project_owner
                FOREIGN KEY(project_id,owner_id) REFERENCES astra_projects(id,owner_id)
            """)
        if "fk_astra_turns_conversation_owner" not in existing_constraints:
            db.execute("""
                ALTER TABLE astra_turns
                ADD CONSTRAINT fk_astra_turns_conversation_owner
                FOREIGN KEY(conversation_id,owner_id)
                REFERENCES astra_conversations(id,owner_id) ON DELETE CASCADE
            """)


def _owner(owner_id: str) -> str:
    if not owner_id or len(owner_id) > 64:
        raise WorkspaceStoreError("Authenticated ASTRA owner is required.")
    return owner_id


def create_conversation(conversation_id: str | None = None, title: str = "New chat",
                        project_id: str | None = None, *, owner_id: str) -> str:
    owner = _owner(owner_id)
    identifier = conversation_id or str(uuid.uuid4())
    try:
        conversation_uuid = uuid.UUID(identifier)
        project_uuid = uuid.UUID(project_id) if project_id else None
    except (ValueError, TypeError) as exc:
        raise WorkspaceStoreError("Conversation and project IDs must be valid UUIDs") from exc
    with _db() as db:
        if project_id and not db.execute(
            "SELECT 1 FROM astra_projects WHERE id=%s AND owner_id=%s", (project_uuid, owner)
        ).fetchone():
            raise WorkspaceStoreError("Project not found")
        existing = db.execute(
            "SELECT id FROM astra_conversations WHERE id=%s AND owner_id=%s", (conversation_uuid, owner)
        ).fetchone()
        if existing:
            return identifier
        collision = db.execute("SELECT 1 FROM astra_conversations WHERE id=%s", (conversation_uuid,)).fetchone()
        if collision:
            raise WorkspaceStoreError("Conversation not found")
        workspace = db.execute(
            "SELECT id FROM astra_workspaces WHERE owner_id=%s AND name='Personal workspace' LIMIT 1",
            (owner,),
        ).fetchone()
        db.execute(
            "INSERT INTO astra_conversations(id,owner_id,workspace_id,title,project_id) VALUES(%s,%s,%s,%s,%s)",
            (conversation_uuid, owner, workspace["id"] if workspace else None, title[:80] or "New chat", project_uuid),
        )
    return identifier


def save_turn(conversation_id: str, role: str, content: str, *, owner_id: str) -> None:
    owner = _owner(owner_id)
    if role not in {"user", "assistant"}:
        raise WorkspaceStoreError("Unsupported conversation role")
    conversation_uuid = uuid.UUID(conversation_id)
    with _db() as db:
        row = db.execute(
            "SELECT title FROM astra_conversations WHERE id=%s AND owner_id=%s FOR UPDATE",
            (conversation_uuid, owner),
        ).fetchone()
        if not row:
            raise WorkspaceStoreError("Conversation not found")
        if row["title"] == "New chat" and role == "user":
            title = " ".join(content.strip().split())[:72] or "New chat"
            db.execute(
                "UPDATE astra_conversations SET title=%s,updated_at=NOW() WHERE id=%s AND owner_id=%s",
                (title, conversation_uuid, owner),
            )
        db.execute(
            "INSERT INTO astra_turns(conversation_id,owner_id,role,content) VALUES(%s,%s,%s,%s)",
            (conversation_uuid, owner, role, content),
        )
        db.execute(
            "UPDATE astra_conversations SET updated_at=NOW() WHERE id=%s AND owner_id=%s",
            (conversation_uuid, owner),
        )


def recent_turns(conversation_id: str, limit: int = 12, *, owner_id: str) -> list[dict[str, str]]:
    owner = _owner(owner_id)
    conversation_uuid = uuid.UUID(conversation_id)
    with _db() as db:
        rows = db.execute(
            """SELECT role,content FROM (
                 SELECT id,role,content FROM astra_turns
                 WHERE conversation_id=%s AND owner_id=%s ORDER BY id DESC LIMIT %s
               ) recent ORDER BY id ASC""",
            (conversation_uuid, owner, max(1, min(limit, 100))),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in rows]


def get_conversation(conversation_id: str, *, owner_id: str) -> dict | None:
    owner = _owner(owner_id)
    conversation_uuid = uuid.UUID(conversation_id)
    with _db() as db:
        row = db.execute(
            """SELECT id,title,project_id,created_at,updated_at FROM astra_conversations
               WHERE id=%s AND owner_id=%s""", (conversation_uuid, owner)
        ).fetchone()
        if not row:
            return None
        turns = db.execute(
            """SELECT role,content,created_at FROM astra_turns
               WHERE conversation_id=%s AND owner_id=%s ORDER BY id""",
            (conversation_uuid, owner),
        ).fetchall()
    return {**dict(row), "turns": [dict(turn) for turn in turns]}


def list_conversations(project_id: str | None = None, *, owner_id: str) -> list[dict]:
    owner = _owner(owner_id)
    params: list = [owner]
    where = "c.owner_id=%s"
    if project_id == "none":
        where += " AND c.project_id IS NULL"
    elif project_id:
        where += " AND c.project_id=%s"
        params.append(uuid.UUID(project_id))
    with _db() as db:
        rows = db.execute(
            f"""SELECT c.id,c.title,c.project_id,c.created_at,c.updated_at,
                (SELECT t.content FROM astra_turns t
                 WHERE t.conversation_id=c.id AND t.owner_id=c.owner_id
                 ORDER BY t.id DESC LIMIT 1) AS preview
                FROM astra_conversations c WHERE {where}
                ORDER BY c.updated_at DESC""",
            params,
        ).fetchall()
    return [dict(row) for row in rows]


def create_project(name: str, *, owner_id: str) -> dict:
    owner = _owner(owner_id)
    clean = " ".join(name.strip().split())
    if not clean or len(clean) > 80:
        raise WorkspaceStoreError("Project name must be between 1 and 80 characters")
    identifier = uuid.uuid4()
    with _db() as db:
        db.execute("INSERT INTO astra_projects(id,owner_id,name) VALUES(%s,%s,%s)",
                   (identifier, owner, clean))
    return {"id": str(identifier), "name": clean}


def list_projects(*, owner_id: str) -> list[dict]:
    owner = _owner(owner_id)
    with _db() as db:
        rows = db.execute(
            """SELECT p.id,p.name,p.created_at,p.updated_at,
               (SELECT COUNT(*) FROM astra_conversations c
                WHERE c.project_id=p.id AND c.owner_id=p.owner_id) AS conversation_count
               FROM astra_projects p WHERE p.owner_id=%s
               ORDER BY p.updated_at DESC,p.name""", (owner,)
        ).fetchall()
    return [dict(row) for row in rows]


def rename_conversation(conversation_id: str, title: str, *, owner_id: str) -> bool:
    owner = _owner(owner_id)
    clean = " ".join(title.strip().split())
    if not clean or len(clean) > 80:
        raise WorkspaceStoreError("Conversation title must be between 1 and 80 characters")
    conversation_uuid = uuid.UUID(conversation_id)
    with _db() as db:
        result = db.execute(
            "UPDATE astra_conversations SET title=%s,updated_at=NOW() WHERE id=%s AND owner_id=%s",
            (clean, conversation_uuid, owner),
        )
    return result.rowcount > 0


def move_conversation(conversation_id: str, project_id: str | None, *, owner_id: str) -> bool:
    owner = _owner(owner_id)
    conversation_uuid = uuid.UUID(conversation_id)
    project_uuid = uuid.UUID(project_id) if project_id else None
    with _db() as db:
        exists = db.execute(
            "SELECT 1 FROM astra_conversations WHERE id=%s AND owner_id=%s",
            (conversation_uuid, owner),
        ).fetchone()
        if not exists:
            return False
        if project_id and not db.execute(
            "SELECT 1 FROM astra_projects WHERE id=%s AND owner_id=%s", (project_uuid, owner)
        ).fetchone():
            raise WorkspaceStoreError("Project not found")
        db.execute(
            "UPDATE astra_conversations SET project_id=%s,updated_at=NOW() WHERE id=%s AND owner_id=%s",
            (project_uuid, conversation_uuid, owner),
        )
    return True


def delete_project(project_id: str, *, owner_id: str) -> bool:
    owner = _owner(owner_id)
    project_uuid = uuid.UUID(project_id)
    with _db() as db:
        db.execute(
            "UPDATE astra_conversations SET project_id=NULL,updated_at=NOW() WHERE project_id=%s AND owner_id=%s",
            (project_uuid, owner),
        )
        result = db.execute("DELETE FROM astra_projects WHERE id=%s AND owner_id=%s", (project_uuid, owner))
    return result.rowcount > 0


def add_memory(content: str, *, owner_id: str) -> dict[str, str]:
    owner = _owner(owner_id)
    clean = content.strip()
    if not clean or len(clean) > 2000:
        raise WorkspaceStoreError("Memory content must contain 1 to 2000 characters")
    identifier = uuid.uuid4()
    with _db() as db:
        count = db.execute("SELECT COUNT(*) AS count FROM astra_memories WHERE owner_id=%s", (owner,)).fetchone()["count"]
        if count >= 500:
            raise WorkspaceStoreError("Memory store is full (500 items). Delete old items first.")
        db.execute("INSERT INTO astra_memories(id,owner_id,content) VALUES(%s,%s,%s)",
                   (identifier, owner, clean))
    return {"id": str(identifier), "content": clean}


def list_memories(*, owner_id: str) -> list[dict[str, str]]:
    owner = _owner(owner_id)
    with _db() as db:
        rows = db.execute(
            "SELECT id,content,created_at FROM astra_memories WHERE owner_id=%s ORDER BY created_at DESC,id DESC",
            (owner,),
        ).fetchall()
    return [dict(row) for row in rows]


def delete_memory(memory_id: str, *, owner_id: str) -> bool:
    owner = _owner(owner_id)
    memory_uuid = uuid.UUID(memory_id)
    with _db() as db:
        result = db.execute("DELETE FROM astra_memories WHERE id=%s AND owner_id=%s", (memory_uuid, owner))
    return result.rowcount > 0


def delete_conversation(conversation_id: str, *, owner_id: str) -> bool:
    owner = _owner(owner_id)
    conversation_uuid = uuid.UUID(conversation_id)
    with _db() as db:
        result = db.execute(
            "DELETE FROM astra_conversations WHERE id=%s AND owner_id=%s", (conversation_uuid, owner)
        )
    return result.rowcount > 0
