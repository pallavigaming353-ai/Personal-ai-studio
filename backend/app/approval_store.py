"""PostgreSQL-backed, owner-scoped approval requests and one-time tokens.

This store records authorization decisions only; it never executes external actions.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .config import get_settings
from .contracts import ApprovalStatus, PolicyDecision, evaluate_action, parameters_digest

TOKEN_TTL_MINUTES = 5


class ApprovalStoreError(ValueError):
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
        raise ApprovalStoreError("Authenticated ASTRA owner is required.")
    return owner_id


def _uuid(value: str, field: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except (ValueError, TypeError) as exc:
        raise ApprovalStoreError(f"{field} must be a valid UUID") from exc


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def initialize_approval_store() -> None:
    with _db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_approval_requests (
                id UUID PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                action_type TEXT NOT NULL,
                target TEXT NOT NULL,
                parameters_json JSONB NOT NULL,
                parameters_sha256 TEXT NOT NULL,
                scope_json JSONB NOT NULL,
                estimated_cost DOUBLE PRECISION NOT NULL CHECK(estimated_cost >= 0),
                currency TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('PENDING','APPROVED','REJECTED','EXPIRED','REVOKED','CONSUMED')),
                created_at TIMESTAMPTZ NOT NULL,
                expires_at TIMESTAMPTZ NOT NULL,
                decided_at TIMESTAMPTZ
            )
        """)
        db.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_astra_approval_requests_id_owner ON astra_approval_requests(id,owner_id)")
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_approval_tokens (
                id UUID PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                request_id UUID NOT NULL,
                token_hash TEXT NOT NULL UNIQUE,
                cost_ceiling DOUBLE PRECISION NOT NULL CHECK(cost_ceiling >= 0),
                expires_at TIMESTAMPTZ NOT NULL,
                revoked_at TIMESTAMPTZ,
                consumed_at TIMESTAMPTZ,
                FOREIGN KEY(request_id,owner_id)
                    REFERENCES astra_approval_requests(id,owner_id) ON DELETE CASCADE
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_approval_audit (
                id UUID PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                event_type TEXT NOT NULL,
                actor_id TEXT NOT NULL,
                occurred_at TIMESTAMPTZ NOT NULL,
                request_id UUID,
                action_type TEXT,
                outcome TEXT NOT NULL,
                details_json JSONB NOT NULL
            )
        """)
        db.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_astra_approval_requests_id_owner ON astra_approval_requests(id,owner_id)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_astra_approval_requests_owner_status ON astra_approval_requests(owner_id,status,created_at DESC)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_astra_approval_tokens_owner_request ON astra_approval_tokens(owner_id,request_id)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_astra_approval_audit_owner_time ON astra_approval_audit(owner_id,occurred_at DESC)")


def _audit(db, event: str, owner: str, actor: str, request_id: uuid.UUID | None,
           action: str | None, outcome: str, details: dict[str, Any] | None = None) -> None:
    db.execute(
        """INSERT INTO astra_approval_audit
        (id,owner_id,event_type,actor_id,occurred_at,request_id,action_type,outcome,details_json)
        VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
        (uuid.uuid4(), owner, event, actor, _now(), request_id, action, outcome, Jsonb(details or {})),
    )


def create_request(*, action_type: str, target: str, parameters: dict[str, Any],
                   scope: tuple[str, ...], estimated_cost: float | None,
                   currency: str = "USD", owner_id: str, actor_id: str | None = None) -> dict:
    owner = _owner(owner_id)
    actor = actor_id or owner
    decision = evaluate_action(action_type, estimated_cost)
    if decision is not PolicyDecision.REQUIRE_APPROVAL:
        raise ApprovalStoreError(f"Action cannot enter approval flow: {decision.value}")
    if not target.strip() or len(target) > 2048:
        raise ApprovalStoreError("A valid action target is required")
    if len(scope) > 50 or any(not item or len(item) > 256 for item in scope):
        raise ApprovalStoreError("Invalid approval scope")
    if len(currency) != 3 or not currency.isalpha():
        raise ApprovalStoreError("Currency must be a three-letter code")
    try:
        params_json = json.loads(_dump(parameters))
        scope_json = list(scope)
        digest = parameters_digest(parameters)
    except (TypeError, ValueError) as exc:
        raise ApprovalStoreError("Parameters must be finite JSON-compatible data") from exc
    now = _now()
    expires = now + timedelta(minutes=15)
    identifier = uuid.uuid4()
    with _db() as db:
        db.execute(
            """INSERT INTO astra_approval_requests
            (id,owner_id,action_type,target,parameters_json,parameters_sha256,scope_json,
             estimated_cost,currency,status,created_at,expires_at)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (identifier, owner, action_type, target, Jsonb(params_json), digest,
             Jsonb(scope_json), float(estimated_cost), currency.upper(),
             ApprovalStatus.PENDING.value, now, expires),
        )
        _audit(db, "APPROVAL_REQUESTED", owner, actor, identifier, action_type, "PENDING",
               {"target": target, "scope": list(scope), "estimated_cost": estimated_cost,
                "currency": currency.upper()})
    return {"id": str(identifier), "action_type": action_type, "target": target,
            "parameters": parameters, "scope": list(scope), "estimated_cost": estimated_cost,
            "currency": currency.upper(), "status": "PENDING", "expires_at": expires.isoformat()}


def decide_request(request_id: str, *, approve: bool, owner_id: str,
                   actor_id: str | None = None) -> dict:
    owner = _owner(owner_id)
    actor = actor_id or owner
    request_uuid = _uuid(request_id, "request_id")
    raw_token = secrets.token_urlsafe(32) if approve else None
    token_id = uuid.uuid4() if approve else None
    now = _now()
    expired = False
    token_expires = None
    status = None
    action_type = None
    with _db() as db:
        row = db.execute(
            "SELECT * FROM astra_approval_requests WHERE id=%s AND owner_id=%s FOR UPDATE",
            (request_uuid, owner),
        ).fetchone()
        if not row:
            raise ApprovalStoreError("Approval request not found")
        action_type = row["action_type"]
        if row["status"] != ApprovalStatus.PENDING.value:
            raise ApprovalStoreError(f"Approval request is not pending (status={row['status']})")
        if now >= row["expires_at"]:
            db.execute(
                "UPDATE astra_approval_requests SET status='EXPIRED',decided_at=%s WHERE id=%s AND owner_id=%s",
                (now, request_uuid, owner),
            )
            _audit(db, "APPROVAL_EXPIRED", owner, actor, request_uuid, action_type, "EXPIRED")
            expired = True
        else:
            status = ApprovalStatus.APPROVED.value if approve else ApprovalStatus.REJECTED.value
            db.execute(
                "UPDATE astra_approval_requests SET status=%s,decided_at=%s WHERE id=%s AND owner_id=%s",
                (status, now, request_uuid, owner),
            )
            if approve:
                token_expires = min(row["expires_at"], now + timedelta(minutes=TOKEN_TTL_MINUTES))
                token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
                db.execute(
                    """INSERT INTO astra_approval_tokens
                    (id,owner_id,request_id,token_hash,cost_ceiling,expires_at)
                    VALUES(%s,%s,%s,%s,%s,%s)""",
                    (token_id, owner, request_uuid, token_hash, row["estimated_cost"], token_expires),
                )
            _audit(db, "APPROVAL_DECIDED", owner, actor, request_uuid, action_type, status)
    if expired:
        raise ApprovalStoreError("Approval request has expired")
    result = {"id": request_id, "status": status}
    if approve:
        result.update({"token": raw_token, "token_id": str(token_id),
                       "token_expires_at": token_expires.isoformat()})
    return result


def revoke_token(token_id: str, *, owner_id: str, actor_id: str | None = None) -> bool:
    owner = _owner(owner_id)
    actor = actor_id or owner
    token_uuid = _uuid(token_id, "token_id")
    now = _now()
    with _db() as db:
        row = db.execute(
            """SELECT t.request_id,r.action_type FROM astra_approval_tokens t
               JOIN astra_approval_requests r ON r.id=t.request_id AND r.owner_id=t.owner_id
               WHERE t.id=%s AND t.owner_id=%s FOR UPDATE OF t""",
            (token_uuid, owner),
        ).fetchone()
        if not row:
            return False
        cursor = db.execute(
            """UPDATE astra_approval_tokens SET revoked_at=%s
               WHERE id=%s AND owner_id=%s AND revoked_at IS NULL AND consumed_at IS NULL""",
            (now, token_uuid, owner),
        )
        if cursor.rowcount:
            db.execute(
                "UPDATE astra_approval_requests SET status='REVOKED' WHERE id=%s AND owner_id=%s AND status='APPROVED'",
                (row["request_id"], owner),
            )
            _audit(db, "APPROVAL_TOKEN_REVOKED", owner, actor, row["request_id"],
                   row["action_type"], "REVOKED", {"token_id": token_id})
    return cursor.rowcount > 0


def consume_token(*, raw_token: str, action_type: str, target: str,
                  parameters: dict[str, Any], scope: tuple[str, ...],
                  estimated_cost: float | None, owner_id: str,
                  actor_id: str | None = None) -> dict:
    owner = _owner(owner_id)
    actor = actor_id or owner
    if not raw_token or len(raw_token) > 256:
        raise ApprovalStoreError("Invalid approval token")
    if evaluate_action(action_type, estimated_cost) is not PolicyDecision.REQUIRE_APPROVAL:
        raise ApprovalStoreError("Action is not eligible for approval-token execution")
    digest = parameters_digest(parameters)
    token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    now = _now()
    denied = False
    request_id = None
    with _db() as db:
        row = db.execute(
            """SELECT t.*,r.action_type,r.target,r.parameters_sha256,r.scope_json,r.status,r.id AS rid
               FROM astra_approval_tokens t
               JOIN astra_approval_requests r ON r.id=t.request_id AND r.owner_id=t.owner_id
               WHERE t.token_hash=%s AND t.owner_id=%s FOR UPDATE OF t,r""",
            (token_hash, owner),
        ).fetchone()
        if not row:
            raise ApprovalStoreError("Approval token is invalid")
        request_id = row["rid"]
        valid = (
            row["revoked_at"] is None and row["consumed_at"] is None
            and now < row["expires_at"]
            and row["status"] == ApprovalStatus.APPROVED.value
            and row["action_type"] == action_type and row["target"] == target
            and row["parameters_sha256"] == digest
            and row["scope_json"] == list(scope)
            and estimated_cost is not None and 0 <= estimated_cost <= row["cost_ceiling"]
        )
        if not valid:
            _audit(db, "APPROVAL_TOKEN_REJECTED", owner, actor, request_id, action_type,
                   "DENIED", {"target": target})
            denied = True
        else:
            cursor = db.execute(
                """UPDATE astra_approval_tokens SET consumed_at=%s
                   WHERE id=%s AND owner_id=%s AND consumed_at IS NULL AND revoked_at IS NULL""",
                (now, row["id"], owner),
            )
            if cursor.rowcount != 1:
                raise ApprovalStoreError("Approval token was already consumed")
            db.execute(
                "UPDATE astra_approval_requests SET status='CONSUMED' WHERE id=%s AND owner_id=%s",
                (request_id, owner),
            )
            _audit(db, "APPROVAL_TOKEN_CONSUMED", owner, actor, request_id, action_type,
                   "CONSUMED", {"target": target})
    if denied:
        raise ApprovalStoreError("Approval token does not match, is expired, revoked, or already used")
    return {"authorized": True, "approval_request_id": str(request_id),
            "action_type": action_type, "target": target, "status": "CONSUMED"}
