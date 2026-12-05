from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from app.contracts import (
    ApprovalTokenContract,
    PolicyDecision,
    approval_token_matches,
    evaluate_action,
    parameters_digest,
)


def make_token(**overrides):
    values = {
        "token_id": "tok-1",
        "approval_request_id": "approval-1",
        "action_type": "repository.write",
        "target": "owner/repo:feature",
        "parameters_sha256": parameters_digest({"path": "README.md", "content": "safe"}),
        "scope": ("repo:owner/repo",),
        "cost_ceiling": 0.0,
        "expires_at": datetime.now(timezone.utc) + timedelta(minutes=5),
    }
    values.update(overrides)
    return ApprovalTokenContract(**values)


def test_read_only_allowlisted_action_does_not_need_approval():
    assert evaluate_action("research.search") is PolicyDecision.ALLOW_READ_ONLY


def test_write_action_requires_approval():
    assert evaluate_action("repository.write", 0.0) is PolicyDecision.REQUIRE_APPROVAL


def test_unknown_action_is_denied_by_default():
    assert evaluate_action("shell.execute") is PolicyDecision.DENY_UNKNOWN_ACTION


def test_paid_action_with_unknown_cost_is_denied():
    assert evaluate_action("model.paid_call", None) is PolicyDecision.DENY_UNKNOWN_COST


def test_token_matches_only_exact_bound_action():
    token = make_token()
    assert approval_token_matches(
        token,
        action_type="repository.write",
        target="owner/repo:feature",
        parameters={"path": "README.md", "content": "safe"},
        scope=("repo:owner/repo",),
        estimated_cost=0.0,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"action_type": "content.publish"},
        {"target": "owner/other:main"},
        {"parameters": {"path": "README.md", "content": "changed"}},
        {"scope": ("repo:other/repo",)},
        {"estimated_cost": 0.01},
    ],
)
def test_token_rejects_changed_action_binding(changes):
    token = make_token()
    args = {
        "action_type": "repository.write",
        "target": "owner/repo:feature",
        "parameters": {"path": "README.md", "content": "safe"},
        "scope": ("repo:owner/repo",),
        "estimated_cost": 0.0,
    }
    args.update(changes)
    assert not approval_token_matches(token, **args)


def test_expired_revoked_and_consumed_tokens_are_rejected():
    base = datetime.now(timezone.utc)
    args = {
        "action_type": "repository.write",
        "target": "owner/repo:feature",
        "parameters": {"path": "README.md", "content": "safe"},
        "scope": ("repo:owner/repo",),
        "estimated_cost": 0.0,
        "now": base,
    }
    assert not approval_token_matches(make_token(expires_at=base), **args)
    assert not approval_token_matches(make_token(revoked=True), **args)
    assert not approval_token_matches(make_token(consumed=True), **args)


def test_naive_datetime_token_is_rejected():
    token = make_token(expires_at=datetime.now() + timedelta(minutes=5))
    assert not approval_token_matches(
        token,
        action_type="repository.write",
        target="owner/repo:feature",
        parameters={"path": "README.md", "content": "safe"},
        scope=("repo:owner/repo",),
        estimated_cost=0.0,
    )


def test_contracts_reject_unknown_fields():
    with pytest.raises(ValidationError):
        ApprovalTokenContract(
            token_id="tok",
            approval_request_id="req",
            action_type="repository.write",
            target="repo",
            parameters_sha256="0" * 64,
            expires_at=datetime.now(timezone.utc),
            surprise="not allowed",
        )
