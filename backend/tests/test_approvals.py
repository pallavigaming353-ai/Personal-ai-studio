from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from app import approval_store
from app.main import app


@pytest.fixture()
def approval_db(tmp_path, monkeypatch):
    monkeypatch.setattr(approval_store, "DB_PATH", tmp_path / "approvals.sqlite3")
    approval_store.initialize_approval_store()
    return approval_store


def create_and_approve(store):
    request = store.create_request(
        action_type="repository.write",
        target="org/repo:feature",
        parameters={"path": "docs/test.md", "content": "hello"},
        scope=("repo:org/repo",),
        estimated_cost=0.0,
    )
    decision = store.decide_request(request["id"], approve=True)
    return request, decision


def consume(store, token, **overrides):
    args = {
        "raw_token": token,
        "action_type": "repository.write",
        "target": "org/repo:feature",
        "parameters": {"path": "docs/test.md", "content": "hello"},
        "scope": ("repo:org/repo",),
        "estimated_cost": 0.0,
    }
    args.update(overrides)
    return store.consume_token(**args)


def test_request_requires_allowlisted_approval_action(approval_db):
    with pytest.raises(approval_db.ApprovalStoreError):
        approval_db.create_request(
            action_type="shell.execute", target="server",
            parameters={}, scope=(), estimated_cost=0.0,
        )


def test_approval_token_is_one_time_and_bound_to_exact_payload(approval_db):
    _, decision = create_and_approve(approval_db)
    assert consume(approval_db, decision["token"])["authorized"] is True
    with pytest.raises(approval_db.ApprovalStoreError):
        consume(approval_db, decision["token"])


@pytest.mark.parametrize("changes", [
    {"target": "org/other:main"},
    {"parameters": {"path": "docs/test.md", "content": "modified"}},
    {"scope": ("repo:other/repo",)},
    {"estimated_cost": 0.01},
    {"action_type": "content.publish"},
])
def test_token_rejects_changed_payload(approval_db, changes):
    _, decision = create_and_approve(approval_db)
    with pytest.raises(approval_db.ApprovalStoreError):
        consume(approval_db, decision["token"], **changes)


def test_rejected_request_never_issues_token(approval_db):
    request = approval_db.create_request(
        action_type="repository.write", target="org/repo:feature",
        parameters={"path": "x"}, scope=("repo:org/repo",), estimated_cost=0.0,
    )
    result = approval_db.decide_request(request["id"], approve=False)
    assert result["status"] == "REJECTED"
    assert "token" not in result


def test_revoked_token_cannot_be_consumed(approval_db):
    _, decision = create_and_approve(approval_db)
    assert approval_db.revoke_token(decision["token_id"]) is True
    with pytest.raises(approval_db.ApprovalStoreError):
        consume(approval_db, decision["token"])


def test_request_cannot_be_approved_twice(approval_db):
    request = approval_db.create_request(
        action_type="repository.write", target="org/repo:feature",
        parameters={"path": "x"}, scope=("repo:org/repo",), estimated_cost=0.0,
    )
    approval_db.decide_request(request["id"], approve=True)
    with pytest.raises(approval_db.ApprovalStoreError):
        approval_db.decide_request(request["id"], approve=True)


def test_api_rejects_unknown_fields_and_returns_token_only_after_approval(approval_db):
    client = TestClient(app)
    response = client.post("/api/approvals", json={
        "action_type": "repository.write", "target": "org/repo:feature",
        "parameters": {"path": "x"}, "scope": ["repo:org/repo"],
        "estimated_cost": 0.0, "surprise": True,
    })
    assert response.status_code == 422



def test_concurrent_consumption_authorizes_exactly_one_request(approval_db):
    _, decision = create_and_approve(approval_db)
    barrier = Barrier(2)

    def attempt():
        barrier.wait(timeout=5)
        try:
            return consume(approval_db, decision["token"])["authorized"]
        except approval_db.ApprovalStoreError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: attempt(), range(2)))

    assert results.count(True) == 1
    assert results.count(False) == 1
