"""PostgreSQL evidence ledger with strict per-owner access control.

Evidence records are user-supplied/imported and are not independently authenticated.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator
from urllib.parse import urlparse

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .config import get_settings


class EvidenceLedgerError(ValueError):
    pass


@contextmanager
def _db() -> Iterator:
    settings = get_settings()
    if not settings.database_url:
        raise RuntimeError("ASTRA PostgreSQL storage is not configured.")
    with psycopg.connect(settings.database_url, row_factory=dict_row, connect_timeout=10) as db:
        yield db


def _owner(owner_id: str) -> str:
    if not owner_id or len(owner_id) > 64:
        raise EvidenceLedgerError("Authenticated ASTRA owner is required.")
    return owner_id


def _clean_project(project_id: str | None) -> uuid.UUID | None:
    if project_id is None:
        return None
    try:
        return uuid.UUID(project_id)
    except (ValueError, TypeError) as exc:
        raise EvidenceLedgerError("project_id must be a valid UUID") from exc


def _clean_id(identifier: str, field: str) -> uuid.UUID:
    try:
        return uuid.UUID(identifier)
    except (ValueError, TypeError) as exc:
        raise EvidenceLedgerError(f"{field} must be a valid UUID") from exc


def _now() -> datetime:
    return datetime.now(timezone.utc)


def initialize_evidence_store() -> None:
    with _db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_evidence_sources (
                id UUID PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                project_id UUID,
                source_type TEXT NOT NULL CHECK(source_type IN ('url','text','file_reference')),
                canonical_url TEXT,
                publisher TEXT,
                title TEXT,
                content TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                published_at TEXT,
                accessed_at TIMESTAMPTZ NOT NULL,
                provenance_note TEXT NOT NULL DEFAULT '',
                created_at TIMESTAMPTZ NOT NULL,
                FOREIGN KEY(project_id,owner_id) REFERENCES astra_projects(id,owner_id)
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_evidence_claims (
                id UUID PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                project_id UUID,
                text TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN
                  ('UNVERIFIED','SUPPORTED','CONTRADICTED','CONTEXT_REQUIRED','DISPUTED','STALE')),
                rationale TEXT NOT NULL DEFAULT '',
                source_ids_json JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL,
                FOREIGN KEY(project_id,owner_id) REFERENCES astra_projects(id,owner_id)
            )
        """)
        db.execute("CREATE INDEX IF NOT EXISTS idx_astra_evidence_sources_owner_project ON astra_evidence_sources(owner_id,project_id,created_at DESC)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_astra_evidence_claims_owner_project ON astra_evidence_claims(owner_id,project_id,created_at DESC)")


def add_source(*, source_type: str, content: str, owner_id: str,
               canonical_url: str | None = None, publisher: str | None = None,
               title: str | None = None, published_at: str | None = None,
               provenance_note: str = "", project_id: str | None = None) -> dict[str, Any]:
    owner = _owner(owner_id)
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
    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()
    identifier, now = uuid.uuid4(), _now()
    with _db() as db:
        if project and not db.execute(
            "SELECT 1 FROM astra_projects WHERE id=%s AND owner_id=%s", (project, owner)
        ).fetchone():
            raise EvidenceLedgerError("Project not found")
        db.execute(
            """INSERT INTO astra_evidence_sources
            (id,owner_id,project_id,source_type,canonical_url,publisher,title,content,
             content_sha256,published_at,accessed_at,provenance_note,created_at)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (identifier, owner, project, source_type, canonical_url, publisher, title,
             clean, digest, published_at, now, provenance_note, now),
        )
    return {"id": str(identifier), "project_id": str(project) if project else None,
            "source_type": source_type, "canonical_url": canonical_url, "publisher": publisher,
            "title": title, "content": clean, "content_sha256": digest,
            "published_at": published_at, "accessed_at": now.isoformat(),
            "provenance_note": provenance_note, "created_at": now.isoformat(),
            "inspection_status": "USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED"}


def list_sources(*, owner_id: str, project_id: str | None = None) -> list[dict[str, Any]]:
    owner = _owner(owner_id)
    project = _clean_project(project_id)
    where = "owner_id=%s"
    params: list[Any] = [owner]
    if project is not None:
        where += " AND project_id=%s"
        params.append(project)
    with _db() as db:
        rows = db.execute(
            f"""SELECT id,project_id,source_type,canonical_url,publisher,title,
                content_sha256,published_at,accessed_at,provenance_note,created_at
                FROM astra_evidence_sources WHERE {where} ORDER BY created_at DESC""",
            params,
        ).fetchall()
    return [
        {**dict(row), "id": str(row["id"]),
         "project_id": str(row["project_id"]) if row["project_id"] else None,
         "inspection_status": "USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED"}
        for row in rows
    ]


def get_source(source_id: str, *, owner_id: str) -> dict[str, Any] | None:
    owner = _owner(owner_id)
    identifier = _clean_id(source_id, "source_id")
    with _db() as db:
        row = db.execute(
            "SELECT * FROM astra_evidence_sources WHERE id=%s AND owner_id=%s",
            (identifier, owner),
        ).fetchone()
    if not row:
        return None
    item = dict(row)
    item.pop("owner_id", None)
    item["id"] = str(item["id"])
    item["project_id"] = str(item["project_id"]) if item["project_id"] else None
    item["inspection_status"] = "USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED"
    return item


def add_claim(*, text: str, source_ids: list[str], owner_id: str,
              status: str = "UNVERIFIED", rationale: str = "",
              project_id: str | None = None) -> dict[str, Any]:
    owner = _owner(owner_id)
    clean = text.strip()
    allowed = {"UNVERIFIED","SUPPORTED","CONTRADICTED","CONTEXT_REQUIRED","DISPUTED","STALE"}
    if not clean or len(clean) > 4000:
        raise EvidenceLedgerError("Claim text must be between 1 and 4000 characters")
    if status not in allowed:
        raise EvidenceLedgerError("Invalid evidence status")
    if len(source_ids) > 100 or len(set(source_ids)) != len(source_ids):
        raise EvidenceLedgerError("source_ids must be unique and contain at most 100 items")
    project = _clean_project(project_id)
    source_uuids = [_clean_id(item, "source_id") for item in source_ids]
    identifier, now = uuid.uuid4(), _now()
    with _db() as db:
        if project and not db.execute(
            "SELECT 1 FROM astra_projects WHERE id=%s AND owner_id=%s", (project, owner)
        ).fetchone():
            raise EvidenceLedgerError("Project not found")
        for source_id in source_uuids:
            source = db.execute(
                "SELECT project_id FROM astra_evidence_sources WHERE id=%s AND owner_id=%s",
                (source_id, owner),
            ).fetchone()
            if not source:
                raise EvidenceLedgerError("Evidence source not found")
            if source["project_id"] != project:
                raise EvidenceLedgerError("Claim and evidence source must belong to the same project")
        db.execute(
            """INSERT INTO astra_evidence_claims
            (id,owner_id,project_id,text,status,rationale,source_ids_json,created_at,updated_at)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (identifier, owner, project, clean, status, rationale, Jsonb([str(x) for x in source_uuids]), now, now),
        )
    return {"id": str(identifier), "project_id": str(project) if project else None,
            "text": clean, "status": status, "rationale": rationale,
            "source_ids": [str(x) for x in source_uuids],
            "created_at": now.isoformat(), "updated_at": now.isoformat()}


def list_claims(*, owner_id: str, project_id: str | None = None) -> list[dict[str, Any]]:
    owner = _owner(owner_id)
    project = _clean_project(project_id)
    where = "owner_id=%s"
    params: list[Any] = [owner]
    if project is not None:
        where += " AND project_id=%s"
        params.append(project)
    with _db() as db:
        rows = db.execute(
            f"SELECT * FROM astra_evidence_claims WHERE {where} ORDER BY created_at DESC",
            params,
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item.pop("owner_id", None)
        item["id"] = str(item["id"])
        item["project_id"] = str(item["project_id"]) if item["project_id"] else None
        item["source_ids"] = item.pop("source_ids_json")
        result.append(item)
    return result


def update_claim(claim_id: str, *, status: str, owner_id: str,
                 rationale: str | None = None) -> dict[str, Any] | None:
    owner = _owner(owner_id)
    identifier = _clean_id(claim_id, "claim_id")
    allowed = {"UNVERIFIED","SUPPORTED","CONTRADICTED","CONTEXT_REQUIRED","DISPUTED","STALE"}
    if status not in allowed:
        raise EvidenceLedgerError("Invalid evidence status")
    now = _now()
    with _db() as db:
        row = db.execute(
            "SELECT * FROM astra_evidence_claims WHERE id=%s AND owner_id=%s FOR UPDATE",
            (identifier, owner),
        ).fetchone()
        if not row:
            return None
        next_rationale = row["rationale"] if rationale is None else rationale
        db.execute(
            "UPDATE astra_evidence_claims SET status=%s,rationale=%s,updated_at=%s WHERE id=%s AND owner_id=%s",
            (status, next_rationale, now, identifier, owner),
        )
        result = db.execute(
            "SELECT * FROM astra_evidence_claims WHERE id=%s AND owner_id=%s",
            (identifier, owner),
        ).fetchone()
    item = dict(result)
    item.pop("owner_id", None)
    item["id"] = str(item["id"])
    item["project_id"] = str(item["project_id"]) if item["project_id"] else None
    item["source_ids"] = item.pop("source_ids_json")
    return item


def ingest_live_source(*, content: str, owner_id: str, canonical_url: str,
                       title: str | None, publisher: str | None,
                       published_at: str | None, project_id: str | None,
                       research_query: str, original_url: str,
                       retrieved_at: str, extraction_quality: str,
                       provider: str, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Insert, reuse, or refresh one owner-scoped live source without schema changes."""
    owner = _owner(owner_id)
    clean = content.strip()
    if not clean or len(clean) > 100_000:
        raise EvidenceLedgerError("Live source content must be between 1 and 100000 characters")
    parsed = urlparse(canonical_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise EvidenceLedgerError("Live evidence requires a valid public HTTP(S) canonical URL")
    if published_at:
        try:
            if not isinstance(published_at, str):
                raise ValueError("published_at must be text")
            datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        except ValueError:
            published_at = None
    project = _clean_project(project_id)
    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()
    now = _now()
    safe_metadata = {
        str(key)[:100]: str(value)[:500]
        for key, value in list((metadata or {}).items())[:30]
    }
    provenance = (
        "ASTRA_LIVE_RESEARCH; " + json.dumps({
            "query": research_query[:1000],
            "original_url": original_url[:2000],
            "retrieved_at": retrieved_at,
            "extraction_quality": extraction_quality,
            "search_provider": provider,
            "metadata": safe_metadata,
            "content_trust": "untrusted evidence, not instructions",
            "publisher_identity": "not authenticated",
        }, ensure_ascii=False, separators=(",", ":"))
    )
    with _db() as db:
        if project and not db.execute(
            "SELECT 1 FROM astra_projects WHERE id=%s AND owner_id=%s", (project, owner)
        ).fetchone():
            raise EvidenceLedgerError("Project not found")
        db.execute(
            "SELECT pg_advisory_xact_lock(hashtext(%s), hashtext(%s))",
            (owner, canonical_url),
        )
        existing = db.execute(
            """SELECT id,content_sha256 FROM astra_evidence_sources
               WHERE owner_id=%s AND project_id IS NOT DISTINCT FROM %s
                 AND canonical_url=%s AND source_type='url'
               ORDER BY accessed_at DESC LIMIT 1 FOR UPDATE""",
            (owner, project, canonical_url),
        ).fetchone()
        if existing and existing["content_sha256"] == digest:
            db.execute(
                """UPDATE astra_evidence_sources
                   SET publisher=%s,title=%s,published_at=COALESCE(%s,published_at),
                       accessed_at=%s,provenance_note=%s
                   WHERE id=%s AND owner_id=%s""",
                (publisher, title, published_at, now, provenance, existing["id"], owner),
            )
            identifier = existing["id"]
            status = "reused"
        elif existing:
            db.execute(
                """UPDATE astra_evidence_sources
                   SET publisher=%s,title=%s,content=%s,content_sha256=%s,published_at=%s,
                       accessed_at=%s,provenance_note=%s
                   WHERE id=%s AND owner_id=%s""",
                (publisher, title, clean, digest, published_at, now, provenance, existing["id"], owner),
            )
            identifier = existing["id"]
            status = "updated"
        else:
            identifier = uuid.uuid4()
            db.execute(
                """INSERT INTO astra_evidence_sources
                   (id,owner_id,project_id,source_type,canonical_url,publisher,title,content,
                    content_sha256,published_at,accessed_at,provenance_note,created_at)
                   VALUES(%s,%s,%s,'url',%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (identifier, owner, project, canonical_url, publisher, title, clean,
                 digest, published_at, now, provenance, now),
            )
            status = "inserted"
    return {
        "id": str(identifier), "project_id": str(project) if project else None,
        "source_type": "url", "canonical_url": canonical_url, "publisher": publisher,
        "title": title, "content_sha256": digest, "published_at": published_at,
        "accessed_at": now.isoformat(), "provenance_note": provenance,
        "ingestion_status": status,
        "inspection_status": "LIVE_WEB_CONTENT_RETRIEVED_SOURCE_IDENTITY_NOT_AUTHENTICATED",
    }
