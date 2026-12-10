"""PostgreSQL-backed, owner-scoped documentary render jobs."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
import uuid

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .config import get_settings


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _owner(owner_id: str) -> str:
    if not owner_id or len(owner_id) > 64:
        raise ValueError("Authenticated ASTRA owner is required.")
    return owner_id


def _connect():
    settings = get_settings()
    if not settings.database_url:
        raise RuntimeError("ASTRA PostgreSQL storage is not configured.")
    return psycopg.connect(settings.database_url, row_factory=dict_row, connect_timeout=10)


def initialize_video_job_store() -> None:
    with _connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_video_jobs (
                job_id UUID PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                status TEXT NOT NULL,
                stage TEXT NOT NULL,
                progress INTEGER NOT NULL DEFAULT 0 CHECK(progress BETWEEN 0 AND 100),
                error TEXT,
                output_path TEXT,
                filename TEXT,
                metadata_json JSONB,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS idx_astra_video_jobs_owner_created
            ON astra_video_jobs(owner_id,created_at DESC)
        """)
        db.execute("""
            UPDATE astra_video_jobs
            SET status='interrupted', stage='Backend restarted',
                error='The backend restarted before this render finished.', updated_at=NOW()
            WHERE status IN ('queued','running','cancelling')
        """)


def create_video_job(job_id: str, *, owner_id: str) -> None:
    owner = _owner(owner_id)
    job_uuid = uuid.UUID(job_id)
    with _connect() as db:
        db.execute(
            """INSERT INTO astra_video_jobs(job_id,owner_id,status,stage,progress)
               VALUES(%s,%s,'queued','Waiting for renderer',0)""",
            (job_uuid, owner),
        )


def update_video_job(job_id: str, *, owner_id: str, **fields: Any) -> None:
    owner = _owner(owner_id)
    job_uuid = uuid.UUID(job_id)
    allowed = {"status", "stage", "progress", "error", "output_path", "filename", "metadata"}
    updates = {key: value for key, value in fields.items() if key in allowed}
    if not updates:
        return
    assignments = []
    values: list[Any] = []
    for key, value in updates.items():
        column = "metadata_json" if key == "metadata" else key
        assignments.append(f"{column}=%s")
        values.append(Jsonb(value) if key == "metadata" else value)
    assignments.append("updated_at=NOW()")
    values.extend([job_uuid, owner])
    with _connect() as db:
        db.execute(
            f"UPDATE astra_video_jobs SET {', '.join(assignments)} WHERE job_id=%s AND owner_id=%s",
            values,
        )


def get_video_job(job_id: str, *, owner_id: str) -> dict[str, Any] | None:
    owner = _owner(owner_id)
    job_uuid = uuid.UUID(job_id)
    with _connect() as db:
        row = db.execute(
            "SELECT * FROM astra_video_jobs WHERE job_id=%s AND owner_id=%s",
            (job_uuid, owner),
        ).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["metadata"] = item.pop("metadata_json")
    return item


def list_video_jobs(*, owner_id: str) -> list[dict[str, Any]]:
    owner = _owner(owner_id)
    with _connect() as db:
        rows = db.execute(
            "SELECT * FROM astra_video_jobs WHERE owner_id=%s ORDER BY created_at DESC",
            (owner,),
        ).fetchall()
    jobs = []
    for row in rows:
        item = dict(row)
        item["metadata"] = item.pop("metadata_json")
        jobs.append(item)
    return jobs


def prune_video_jobs(keep: int = 50, *, owner_id: str) -> None:
    owner = _owner(owner_id)
    with _connect() as db:
        db.execute("""
            DELETE FROM astra_video_jobs
            WHERE owner_id=%s
              AND status IN ('completed','failed','cancelled','interrupted')
              AND job_id NOT IN (
                SELECT job_id FROM astra_video_jobs
                WHERE owner_id=%s ORDER BY created_at DESC LIMIT %s
              )
        """, (owner, owner, max(1, min(keep, 500))))
