"""Deterministic, side-effect-free approval policy primitives.

This module does not execute tools or issue tokens. It defines the contracts and
matching rules that a persistence-backed approval service must enforce.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TaskStatus(str, Enum):
    PLANNED = "PLANNED"
    RUNNING = "RUNNING"
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class EvidenceStatus(str, Enum):
    UNVERIFIED = "UNVERIFIED"
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    CONTEXT_REQUIRED = "CONTEXT_REQUIRED"
    DISPUTED = "DISPUTED"
    STALE = "STALE"


class LanguageCapabilityStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    LIMITED = "LIMITED"
    UNSUPPORTED = "UNSUPPORTED"
    NOT_EVALUATED = "NOT_EVALUATED"


class ApprovalStatus(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    REVOKED = "REVOKED"
    CONSUMED = "CONSUMED"


class TaskContract(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    workspace: Literal["intelligence", "documentary"]
    objective: str = Field(min_length=1, max_length=4000)
    status: TaskStatus = TaskStatus.PLANNED
    language: str | None = Field(default=None, max_length=64)
    project_id: str | None = Field(default=None, max_length=128)


class SourceContract(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    canonical_url: str | None = Field(default=None, max_length=2048)
    publisher: str | None = Field(default=None, max_length=256)
    title: str | None = Field(default=None, max_length=512)
    published_at: datetime | None = None
    accessed_at: datetime | None = None
    inspected_content: bool = False


class ClaimContract(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=4000)
    status: EvidenceStatus = EvidenceStatus.UNVERIFIED
    source_ids: tuple[str, ...] = ()
    rationale: str = Field(default="", max_length=4000)


class LanguageCapabilityContract(StrictModel):
    language_tag: str = Field(min_length=2, max_length=64)
    script: str | None = Field(default=None, max_length=32)
    task: Literal["chat", "retrieval", "translation", "transliteration", "asr", "alignment", "tts", "ocr", "subtitles"]
    status: LanguageCapabilityStatus = LanguageCapabilityStatus.NOT_EVALUATED
    limitations: str = Field(default="", max_length=2000)
    evaluated_at: datetime | None = None
    evidence_reference: str | None = Field(default=None, max_length=512)


class ApprovalRequestContract(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    action_type: str = Field(min_length=1, max_length=128)
    target: str = Field(min_length=1, max_length=2048)
    parameters: dict[str, Any]
    parameters_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    scope: tuple[str, ...] = ()
    estimated_cost: float | None = Field(default=None, ge=0)
    currency: str | None = Field(default=None, min_length=3, max_length=3)
    status: ApprovalStatus = ApprovalStatus.PENDING
    expires_at: datetime


class ApprovalTokenContract(StrictModel):
    token_id: str = Field(min_length=1, max_length=128)
    approval_request_id: str = Field(min_length=1, max_length=128)
    action_type: str
    target: str
    parameters_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    scope: tuple[str, ...] = ()
    cost_ceiling: float | None = Field(default=None, ge=0)
    expires_at: datetime
    revoked: bool = False
    consumed: bool = False


class AuditEventContract(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    event_type: str = Field(min_length=1, max_length=128)
    actor_id: str = Field(min_length=1, max_length=128)
    occurred_at: datetime
    approval_request_id: str | None = None
    action_type: str | None = None
    outcome: str = Field(min_length=1, max_length=128)
    details: dict[str, Any] = Field(default_factory=dict)


# Explicit allow-list: unknown actions are never treated as harmless.
READ_ONLY_ACTIONS = frozenset({
    "research.search",
    "research.fetch",
    "project.read",
})
APPROVAL_REQUIRED_ACTIONS = frozenset({
    "message.send",
    "content.publish",
    "content.upload",
    "external.account.modify",
    "repository.write",
    "cloud.resource.modify",
    "security.active_test",
    "data.delete",
    "data.external_share",
    "model.paid_call",
    "media.paid_generation",
    "purchase.create",
})


class PolicyDecision(str, Enum):
    ALLOW_READ_ONLY = "ALLOW_READ_ONLY"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"
    DENY_UNKNOWN_ACTION = "DENY_UNKNOWN_ACTION"
    DENY_UNKNOWN_COST = "DENY_UNKNOWN_COST"


def evaluate_action(action_type: str, estimated_cost: float | None = 0.0) -> PolicyDecision:
    """Classify an action; this function never authorizes execution of writes."""
    if action_type in READ_ONLY_ACTIONS:
        return PolicyDecision.ALLOW_READ_ONLY
    if action_type not in APPROVAL_REQUIRED_ACTIONS:
        return PolicyDecision.DENY_UNKNOWN_ACTION
    if estimated_cost is None:
        return PolicyDecision.DENY_UNKNOWN_COST
    if estimated_cost < 0:
        return PolicyDecision.DENY_UNKNOWN_COST
    return PolicyDecision.REQUIRE_APPROVAL


def parameters_digest(parameters: dict[str, Any]) -> str:
    """Stable SHA-256 binding for JSON-compatible action parameters."""
    encoded = json.dumps(
        parameters, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def approval_token_matches(
    token: ApprovalTokenContract,
    *,
    action_type: str,
    target: str,
    parameters: dict[str, Any],
    scope: tuple[str, ...],
    estimated_cost: float | None,
    now: datetime | None = None,
) -> bool:
    """Check exact action binding. Caller must atomically consume the token."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None or token.expires_at.tzinfo is None:
        return False
    if token.revoked or token.consumed or current >= token.expires_at:
        return False
    if estimated_cost is None or estimated_cost < 0:
        return False
    if token.cost_ceiling is None or estimated_cost > token.cost_ceiling:
        return False
    return (
        token.action_type == action_type
        and token.target == target
        and token.parameters_sha256 == parameters_digest(parameters)
        and token.scope == scope
    )
