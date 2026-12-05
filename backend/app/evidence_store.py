"""Local evidence ledger for source provenance and claim tracking.

Records are user-supplied/imported evidence only. Creating a record never verifies
its authenticity or independently establishes a claim.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .config import get_settings

DB_PATH = Path(get_settings().workspace_dir).resolve() / "astra_evidence.sqlite3"


class EvidenceLedgerError(ValueError):
    pass


@contextmanager
def _db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=15)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA busy_timeout=15000")
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def initialize_evidence_store() -> None:
    with _db() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS evidence_sources (
            id TEXT PRIMARY KEY,
            project_id TEXT,
            source_type TEXT NOT NULL CHECK(source_type IN ('url','text','file_reference')),
            canonical_url TEXT,
            publisher TEXT,
            title TEXT,
            content TEXT NOT NULL,
            content_sha256 TEXT NOT NULL,
            published_at TEXT,
            accessed_at TEXT NOT NULL,
            provenance_note TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS evidence_claims (
            id TEXT PRIMARY KEY,
            project_id TEXT,
            text TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN
              ('UNVERIFIED','SUPPORTED','CONTRADICTED','CONTEXT_REQUIRED','DISPUTED','STALE')),
            rationale TEXT NOT NULL DEFAULT '',
            source_ids_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_evidence_sources_project
          ON evidence_sources(project_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_evidence_claims_project
          ON evidence_claims(project_id, created_at);
        """)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_project(project_id: str | None) -> str | None:
    if project_id is None:
        return None
    try:
        return str(uuid.UUID(project_id))
    except (ValueError, TypeError) as exc:
        raise EvidenceLedgerError("project_id must be a valid UUID") from exc


def add_source(*, source_type: str, content: str, canonical_url: str | None = None,
               publisher: str | None = None, title: str | None = None,
               published_at: str | None = None, provenance_note: str = "",
               project_id: str | None = None) -> dict[str, Any]:
    if source_type not in {"url", "text", "file_reference"}:
        raise EvidenceLedgerError("Unsupported source_type")
    clean = content.strip()
    if not clean or len(clean) > 100_000:
        raise EvidenceLedgerError("Source content must be between 1 and 100000 characters")
    if source_type == "url":
        parsed = urlparse(canonical_url or "")
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise EvidenceLedgerError("URL sources require an absolute HTTP(S) URL")
    elif canonical_url:
        raise EvidenceLedgerError("canonical_url is only valid for URL sources")
    if published_at:
        try:
            datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise EvidenceLedgerError("published_at must be an ISO-8601 timestamp") from exc
    project = _clean_project(project_id)
    import hashlib
    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()
    identifier, now = str(uuid.uuid4()), _now()
    record = {"id": identifier, "project_id": project, "source_type": source_type,
              "canonical_url": canonical_url, "publisher": publisher, "title": title,
              "content": clean, "content_sha256": digest, "published_at": published_at,
              "accessed_at": now if source_type == "url" else None,
              "provenance_note": provenance_note, "created_at": now,
              "inspection_status": "USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED"}
    with _db() as db:
        db.execute("""INSERT INTO evidence_sources
          (id,project_id,source_type,canonical_url,publisher,title,content,content_sha256,
           published_at,accessed_at,provenance_note,created_at)
          VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
          (identifier, project, source_type, canonical_url, publisher, title, clean,
           digest, published_at, record["accessed_at"], provenance_note, now))
    return record


def list_sources(project_id: str | None = None) -> list[dict[str, Any]]:
    project = _clean_project(project_id)
    with _db() as db:
        if project is None:
            rows = db.execute("""SELECT id,project_id,source_type,canonical_url,publisher,title,
              content_sha256,published_at,accessed_at,provenance_note,created_at
              FROM evidence_sources ORDER BY created_at DESC""").fetchall()
        else:
            rows = db.execute("""SELECT id,project_id,source_type,canonical_url,publisher,title,
              content_sha256,published_at,accessed_at,provenance_note,created_at
              FROM evidence_sources WHERE project_id=? ORDER BY created_at DESC""", (project,)).fetchall()
    return [{**dict(row), "inspection_status": "USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED"} for row in rows]


def get_source(source_id: str) -> dict[str, Any] | None:
    with _db() as db:
        row = db.execute("SELECT * FROM evidence_sources WHERE id=?", (source_id,)).fetchone()
    if not row:
        return None
    return {**dict(row), "inspection_status": "USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED"}


def add_claim(*, text: str, source_ids: list[str], status: str = "UNVERIFIED",
              rationale: str = "", project_id: str | None = None) -> dict[str, Any]:
    clean = text.strip()
    allowed = {"UNVERIFIED","SUPPORTED","CONTRADICTED","CONTEXT_REQUIRED","DISPUTED","STALE"}
    if not clean or len(clean) > 4000:
        raise EvidenceLedgerError("Claim text must be between 1 and 4000 characters")
    if status not in allowed:
        raise EvidenceLedgerError("Invalid evidence status")
    if len(source_ids) > 100 or len(set(source_ids)) != len(source_ids):
        raise EvidenceLedgerError("source_ids must be unique and contain at most 100 items")
    project = _clean_project(project_id)
    identifier, now = str(uuid.uuid4()), _now()
    with _db() as db:
        for source_id in source_ids:
            source = db.execute("SELECT project_id FROM evidence_sources WHERE id=?", (source_id,)).fetchone()
            if not source:
                raise EvidenceLedgerError(f"Evidence source not found: {source_id}")
            if source["project_id"] != project:
                raise EvidenceLedgerError("Claim and evidence source must belong to the same project")
        db.execute("""INSERT INTO evidence_claims
          (id,project_id,text,status,rationale,source_ids_json,created_at,updated_at)
          VALUES (?,?,?,?,?,?,?,?)""",
          (identifier, project, clean, status, rationale, json.dumps(source_ids), now, now))
    return {"id": identifier, "project_id": project, "text": clean, "status": status,
            "rationale": rationale, "source_ids": source_ids, "created_at": now,
            "updated_at": now}


def list_claims(project_id: str | None = None) -> list[dict[str, Any]]:
    project = _clean_project(project_id)
    with _db() as db:
        if project is None:
            rows = db.execute("SELECT * FROM evidence_claims ORDER BY created_at DESC").fetchall()
        else:
            rows = db.execute("SELECT * FROM evidence_claims WHERE project_id=? ORDER BY created_at DESC",
                              (project,)).fetchall()
    return [{**dict(row), "source_ids": json.loads(row["source_ids_json"])} for row in rows]



def update_claim(claim_id: str, *, status: str, rationale: str | None = None) -> dict[str, Any] | None:
    allowed = {"UNVERIFIED","SUPPORTED","CONTRADICTED","CONTEXT_REQUIRED","DISPUTED","STALE"}
    if status not in allowed:
        raise EvidenceLedgerError("Invalid evidence status")
    now = _now()
    with _db() as db:
        row = db.execute("SELECT * FROM evidence_claims WHERE id=?", (claim_id,)).fetchone()
        if not row:
            return None
        next_rationale = row["rationale"] if rationale is None else rationale
        db.execute("UPDATE evidence_claims SET status=?, rationale=?, updated_at=? WHERE id=?",
                   (status, next_rationale, now, claim_id))
        result = db.execute("SELECT * FROM evidence_claims WHERE id=?", (claim_id,)).fetchone()
    return {**dict(result), "source_ids": json.loads(result["source_ids_json"])}
