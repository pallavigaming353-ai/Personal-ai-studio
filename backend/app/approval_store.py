"""SQLite-backed approval requests and atomic one-time token consumption.

The store records decisions only; it deliberately does not execute external actions.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .config import get_settings
from .contracts import (
    APPROVAL_REQUIRED_ACTIONS,
    ApprovalStatus,
    PolicyDecision,
    evaluate_action,
    parameters_digest,
)

DB_PATH = Path(get_settings().workspace_dir).resolve() / "astra_approvals.sqlite3"
TOKEN_TTL_MINUTES = 5


class ApprovalStoreError(ValueError):
    pass


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=15, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA busy_timeout = 15000")
    return db


@contextmanager
def _db():
    connection = _connect()
    try:
        yield connection
    finally:
        connection.close()


def initialize_approval_store() -> None:
    with _db() as db:
        db.execute("PRAGMA journal_mode = WAL")
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS schema_version (
                version INTEGER NOT NULL
            );
            INSERT INTO schema_version(version)
            SELECT 1 WHERE NOT EXISTS (SELECT 1 FROM schema_version);
            CREATE TABLE IF NOT EXISTS approval_requests (
                id TEXT PRIMARY KEY,
                action_type TEXT NOT NULL,
                target TEXT NOT NULL,
                parameters_json TEXT NOT NULL,
                parameters_sha256 TEXT NOT NULL,
                scope_json TEXT NOT NULL,
                estimated_cost REAL NOT NULL CHECK(estimated_cost >= 0),
                currency TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('PENDING','APPROVED','REJECTED','EXPIRED','REVOKED','CONSUMED')),
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                decided_at TEXT
            );
            CREATE TABLE IF NOT EXISTS approval_tokens (
                id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL REFERENCES approval_requests(id),
                token_hash TEXT NOT NULL UNIQUE,
                cost_ceiling REAL NOT NULL CHECK(cost_ceiling >= 0),
                expires_at TEXT NOT NULL,
                revoked_at TEXT,
                consumed_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_approval_status ON approval_requests(status, created_at);
            CREATE INDEX IF NOT EXISTS idx_approval_token_request ON approval_tokens(request_id);
            CREATE TABLE IF NOT EXISTS approval_audit (
                id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                actor_id TEXT NOT NULL,
                occurred_at TEXT NOT NULL,
                request_id TEXT,
                action_type TEXT,
                outcome TEXT NOT NULL,
                details_json TEXT NOT NULL
            );
            """
        )


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ApprovalStoreError("Timezone-aware timestamps are required")
    return value.astimezone(timezone.utc).isoformat()


def _audit(db, event: str, actor: str, request_id: str | None, action: str | None,
           outcome: str, details: dict[str, Any] | None = None) -> None:
    db.execute(
        """INSERT INTO approval_audit
        (id,event_type,actor_id,occurred_at,request_id,action_type,outcome,details_json)
        VALUES (?,?,?,?,?,?,?,?)""",
        (str(uuid.uuid4()), event, actor, _iso(_now()), request_id, action, outcome,
         json.dumps(details or {}, sort_keys=True, separators=(",", ":"), allow_nan=False)),
    )


def create_request(*, action_type: str, target: str, parameters: dict[str, Any],
                   scope: tuple[str, ...], estimated_cost: float | None,
                   currency: str = "USD", actor_id: str = "local-user") -> dict:
    decision = evaluate_action(action_type, estimated_cost)
    if decision is not PolicyDecision.REQUIRE_APPROVAL:
        raise ApprovalStoreError(f"Action cannot enter approval flow: {decision.value}")
    if not target.strip() or len(target) > 2048:
        raise ApprovalStoreError("A valid action target is required")
    if len(scope) > 50 or any(not s or len(s) > 256 for s in scope):
        raise ApprovalStoreError("Invalid approval scope")
    if len(currency) != 3 or not currency.isalpha():
        raise ApprovalStoreError("Currency must be a three-letter code")
    try:
        params_json = json.dumps(parameters, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=False, allow_nan=False)
        scope_json = json.dumps(list(scope), separators=(",", ":"), ensure_ascii=False)
        digest = parameters_digest(parameters)
    except (TypeError, ValueError) as exc:
        raise ApprovalStoreError("Parameters must be finite JSON-compatible data") from exc
    now = _now()
    expires = now + timedelta(minutes=15)
    identifier = str(uuid.uuid4())
    with _db() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            """INSERT INTO approval_requests
            VALUES (?,?,?,?,?,?,?,?,?,?,?,NULL)""",
            (identifier, action_type, target, params_json, digest, scope_json,
             float(estimated_cost), currency.upper(), ApprovalStatus.PENDING.value,
             _iso(now), _iso(expires)),
        )
        _audit(db, "APPROVAL_REQUESTED", actor_id, identifier, action_type, "PENDING",
               {"target": target, "scope": list(scope), "estimated_cost": estimated_cost,
                "currency": currency.upper()})
        db.commit()
    return {"id": identifier, "action_type": action_type, "target": target,
            "parameters": parameters, "scope": list(scope), "estimated_cost": estimated_cost,
            "currency": currency.upper(), "status": "PENDING", "expires_at": _iso(expires)}


def decide_request(request_id: str, *, approve: bool, actor_id: str = "local-user") -> dict:
    raw_token = secrets.token_urlsafe(32) if approve else None
    token_id = str(uuid.uuid4()) if approve else None
    now = _now()
    with _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM approval_requests WHERE id=?", (request_id,)).fetchone()
        if not row:
            db.rollback()
            raise ApprovalStoreError("Approval request not found")
        if row["status"] != ApprovalStatus.PENDING.value:
            db.rollback()
            raise ApprovalStoreError(f"Approval request is not pending (status={row['status']})")
        if now >= datetime.fromisoformat(row["expires_at"]):
            db.execute("UPDATE approval_requests SET status='EXPIRED', decided_at=? WHERE id=?",
                       (_iso(now), request_id))
            _audit(db, "APPROVAL_EXPIRED", actor_id, request_id, row["action_type"], "EXPIRED")
            db.commit()
            raise ApprovalStoreError("Approval request has expired")
        status = ApprovalStatus.APPROVED.value if approve else ApprovalStatus.REJECTED.value
        db.execute("UPDATE approval_requests SET status=?, decided_at=? WHERE id=?",
                   (status, _iso(now), request_id))
        if approve:
            token_expires = min(datetime.fromisoformat(row["expires_at"]), now + timedelta(minutes=TOKEN_TTL_MINUTES))
            token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
            db.execute(
                """INSERT INTO approval_tokens(id,request_id,token_hash,cost_ceiling,expires_at)
                VALUES (?,?,?,?,?)""",
                (token_id, request_id, token_hash, row["estimated_cost"], _iso(token_expires)),
            )
        _audit(db, "APPROVAL_DECIDED", actor_id, request_id, row["action_type"], status)
        db.commit()
    result = {"id": request_id, "status": status}
    if approve:
        result["token"] = raw_token
        result["token_id"] = token_id
        result["token_expires_at"] = _iso(token_expires)
    return result


def revoke_token(token_id: str, actor_id: str = "local-user") -> bool:
    now = _iso(_now())
    with _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            """SELECT t.request_id,r.action_type FROM approval_tokens t
            JOIN approval_requests r ON r.id=t.request_id WHERE t.id=?""", (token_id,)
        ).fetchone()
        if not row:
            db.rollback()
            return False
        cursor = db.execute(
            "UPDATE approval_tokens SET revoked_at=? WHERE id=? AND revoked_at IS NULL AND consumed_at IS NULL",
            (now, token_id),
        )
        if cursor.rowcount:
            db.execute("UPDATE approval_requests SET status='REVOKED' WHERE id=? AND status='APPROVED'",
                       (row["request_id"],))
            _audit(db, "APPROVAL_TOKEN_REVOKED", actor_id, row["request_id"],
                   row["action_type"], "REVOKED", {"token_id": token_id})
        db.commit()
    return cursor.rowcount > 0


def consume_token(*, raw_token: str, action_type: str, target: str,
                  parameters: dict[str, Any], scope: tuple[str, ...],
                  estimated_cost: float | None, actor_id: str = "local-user") -> dict:
    if not raw_token or len(raw_token) > 256:
        raise ApprovalStoreError("Invalid approval token")
    if evaluate_action(action_type, estimated_cost) is not PolicyDecision.REQUIRE_APPROVAL:
        raise ApprovalStoreError("Action is not eligible for approval-token execution")
    digest = parameters_digest(parameters)
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    now = _now()
    with _connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            """SELECT t.*,r.action_type,r.target,r.parameters_sha256,r.scope_json,r.status,r.id AS rid
            FROM approval_tokens t JOIN approval_requests r ON r.id=t.request_id
            WHERE t.token_hash=?""", (token_hash,)
        ).fetchone()
        if not row:
            db.rollback()
            raise ApprovalStoreError("Approval token is invalid")
        valid = (
            row["revoked_at"] is None and row["consumed_at"] is None
            and now < datetime.fromisoformat(row["expires_at"])
            and row["status"] == ApprovalStatus.APPROVED.value
            and row["action_type"] == action_type and row["target"] == target
            and row["parameters_sha256"] == digest
            and row["scope_json"] == json.dumps(list(scope), separators=(",", ":"), ensure_ascii=False)
            and estimated_cost is not None and 0 <= estimated_cost <= row["cost_ceiling"]
        )
        if not valid:
            _audit(db, "APPROVAL_TOKEN_REJECTED", actor_id, row["rid"], action_type,
                   "DENIED", {"target": target})
            db.commit()
            raise ApprovalStoreError("Approval token does not match, is expired, revoked, or already used")
        cursor = db.execute(
            "UPDATE approval_tokens SET consumed_at=? WHERE id=? AND consumed_at IS NULL AND revoked_at IS NULL",
            (_iso(now), row["id"]),
        )
        if cursor.rowcount != 1:
            db.rollback()
            raise ApprovalStoreError("Approval token was already consumed")
        db.execute("UPDATE approval_requests SET status='CONSUMED' WHERE id=?", (row["rid"],))
        _audit(db, "APPROVAL_TOKEN_CONSUMED", actor_id, row["rid"], action_type,
               "CONSUMED", {"target": target})
        db.commit()
    return {"authorized": True, "approval_request_id": row["rid"],
            "action_type": action_type, "target": target, "status": "CONSUMED"}
