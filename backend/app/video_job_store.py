from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .video import VIDEO_JOBS_DIR


DB_PATH = VIDEO_JOBS_DIR / "jobs.sqlite3"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    VIDEO_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_video_job_store() -> None:
    with _connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS video_jobs (
                job_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                stage TEXT NOT NULL,
                progress INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                output_path TEXT,
                filename TEXT,
                metadata_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        db.execute("CREATE INDEX IF NOT EXISTS idx_video_jobs_status ON video_jobs(status)")
        # A process cannot safely resume an FFmpeg subprocess after a restart.
        db.execute("""
            UPDATE video_jobs
            SET status='interrupted', stage='Backend restarted',
                error='The backend restarted before this render finished. Start a new render.',
                updated_at=?
            WHERE status IN ('queued','running','cancelling')
        """, (_now(),))


def create_video_job(job_id: str) -> None:
    now = _now()
    with _connect() as db:
        db.execute(
            "INSERT INTO video_jobs(job_id,status,stage,progress,created_at,updated_at) VALUES(?,?,?,?,?,?)",
            (job_id, "queued", "Waiting for renderer", 0, now, now),
        )


def update_video_job(job_id: str, **fields: Any) -> None:
    allowed = {"status", "stage", "progress", "error", "output_path", "filename", "metadata"}
    updates = {key: value for key, value in fields.items() if key in allowed}
    if not updates:
        return
    values = []
    assignments = []
    for key, value in updates.items():
        column = "metadata_json" if key == "metadata" else key
        assignments.append(f"{column}=?")
        values.append(json.dumps(value, ensure_ascii=False) if key == "metadata" else value)
    assignments.append("updated_at=?")
    values.extend([_now(), job_id])
    with _connect() as db:
        db.execute(f"UPDATE video_jobs SET {', '.join(assignments)} WHERE job_id=?", values)


def get_video_job(job_id: str) -> dict[str, Any] | None:
    with _connect() as db:
        row = db.execute("SELECT * FROM video_jobs WHERE job_id=?", (job_id,)).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["metadata"] = json.loads(item.pop("metadata_json")) if item.get("metadata_json") else None
    return item


def list_video_jobs() -> list[dict[str, Any]]:
    with _connect() as db:
        rows = db.execute("SELECT job_id FROM video_jobs ORDER BY created_at DESC").fetchall()
    return [job for row in rows if (job := get_video_job(row["job_id"])) is not None]


def prune_video_jobs(keep: int = 50) -> None:
    with _connect() as db:
        db.execute("""
            DELETE FROM video_jobs
            WHERE status IN ('completed','failed','cancelled','interrupted')
              AND job_id NOT IN (
                SELECT job_id FROM video_jobs ORDER BY created_at DESC LIMIT ?
              )
        """, (keep,))
