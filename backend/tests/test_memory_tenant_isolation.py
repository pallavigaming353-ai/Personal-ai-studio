"""Integration tests for cross-user workspace isolation.

Set ASTRA_TEST_DATABASE_URL to a disposable ASTRA-schema PostgreSQL database.
"""
from __future__ import annotations

import os
import uuid
from types import SimpleNamespace

from cryptography.fernet import Fernet

import psycopg
from psycopg.rows import dict_row
import pytest

from app import approval_store, clerk_auth, connectors, evidence_store, memory, native_monitor, research, video_job_store


@pytest.fixture
def owners(monkeypatch):
    database_url = os.getenv("ASTRA_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("ASTRA_TEST_DATABASE_URL is not configured")
    monkeypatch.setattr(memory, "get_settings", lambda: SimpleNamespace(database_url=database_url))
    monkeypatch.setattr(video_job_store, "get_settings", lambda: SimpleNamespace(database_url=database_url))
    monkeypatch.setattr(approval_store, "get_settings", lambda: SimpleNamespace(database_url=database_url))
    monkeypatch.setattr(evidence_store, "get_settings", lambda: SimpleNamespace(database_url=database_url))
    connector_settings = SimpleNamespace(database_url=database_url, astra_connector_encryption_key=Fernet.generate_key().decode(), astra_connector_allowed_hosts="api.example.invalid")
    monkeypatch.setattr(connectors, "get_settings", lambda: connector_settings)
    memory.initialize_store()
    video_job_store.initialize_video_job_store()
    approval_store.initialize_approval_store()
    evidence_store.initialize_evidence_store()
    connectors.initialize_connector_store()
    owner_a, owner_b = str(uuid.uuid4()), str(uuid.uuid4())
    with psycopg.connect(database_url) as db:
        db.execute(
            "INSERT INTO astra_identities(id,clerk_user_id,email) VALUES(%s,%s,%s),(%s,%s,%s)",
            (owner_a, "user_test_" + owner_a, "tenant-a@example.invalid",
             owner_b, "user_test_" + owner_b, "tenant-b@example.invalid"),
        )
    try:
        yield owner_a, owner_b
    finally:
        with psycopg.connect(database_url) as db:
            db.execute("DELETE FROM astra_identities WHERE id = ANY(%s)", ([owner_a, owner_b],))


def test_workspace_records_are_isolated_between_owners(owners):
    owner_a, owner_b = owners
    project = memory.create_project("Tenant A project", owner_id=owner_a)
    conversation = memory.create_conversation(project_id=project["id"], owner_id=owner_a)
    memory.save_turn(conversation, "user", "private tenant A content", owner_id=owner_a)
    private_memory = memory.add_memory("tenant A secret context", owner_id=owner_a)

    assert memory.list_projects(owner_id=owner_b) == []
    assert memory.list_conversations(owner_id=owner_b) == []
    assert memory.list_memories(owner_id=owner_b) == []
    assert memory.get_conversation(conversation, owner_id=owner_b) is None
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        with psycopg.connect(os.environ["ASTRA_TEST_DATABASE_URL"]) as db:
            db.execute(
                "INSERT INTO astra_turns(conversation_id,owner_id,role,content) VALUES(%s,%s,'user','cross-tenant write')",
                (conversation, owner_b),
            )
    assert memory.rename_conversation(conversation, "cross-tenant edit", owner_id=owner_b) is False
    assert memory.move_conversation(conversation, None, owner_id=owner_b) is False
    assert memory.delete_conversation(conversation, owner_id=owner_b) is False
    assert memory.delete_memory(private_memory["id"], owner_id=owner_b) is False

    own_conversation = memory.get_conversation(conversation, owner_id=owner_a)
    assert own_conversation is not None
    assert own_conversation["turns"][0]["content"] == "private tenant A content"
    assert memory.list_memories(owner_id=owner_a)[0]["content"] == "tenant A secret context"


def test_project_cannot_be_attached_across_owners(owners):
    owner_a, owner_b = owners
    project = memory.create_project("Tenant A project", owner_id=owner_a)
    with pytest.raises(memory.WorkspaceStoreError, match="Project not found"):
        memory.create_conversation(project_id=project["id"], owner_id=owner_b)


def test_video_jobs_are_isolated_between_owners(owners):
    owner_a, owner_b = owners
    job_id = str(uuid.uuid4())
    video_job_store.create_video_job(job_id, owner_id=owner_a)
    video_job_store.update_video_job(job_id, owner_id=owner_a, status="completed", filename="tenant-a.mp4")

    assert video_job_store.get_video_job(job_id, owner_id=owner_b) is None
    assert video_job_store.list_video_jobs(owner_id=owner_b) == []
    video_job_store.update_video_job(job_id, owner_id=owner_b, status="failed")
    own_job = video_job_store.get_video_job(job_id, owner_id=owner_a)
    assert own_job["filename"] == "tenant-a.mp4"
    assert own_job["status"] == "completed"


def test_first_clerk_login_creates_private_workspace(monkeypatch):
    database_url = os.getenv("ASTRA_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("ASTRA_TEST_DATABASE_URL is not configured")
    monkeypatch.setattr(clerk_auth, "get_settings", lambda: SimpleNamespace(database_url=database_url))
    monkeypatch.setattr(memory, "get_settings", lambda: SimpleNamespace(database_url=database_url))
    memory.initialize_store()
    clerk_id = "user_test_" + str(uuid.uuid4())
    identity = clerk_auth.resolve_astra_identity({"sub": clerk_id, "email": "new-user@example.invalid"})
    try:
        with psycopg.connect(database_url, row_factory=dict_row) as db:
            rows = db.execute(
                "SELECT id,owner_id,name FROM astra_workspaces WHERE owner_id=%s",
                (identity["id"],),
            ).fetchall()
        assert len(rows) == 1
        assert rows[0]["name"] == "Personal workspace"
        assert rows[0]["owner_id"] == identity["id"]
    finally:
        with psycopg.connect(database_url) as db:
            db.execute("DELETE FROM astra_identities WHERE id=%s", (identity["id"],))


def test_approval_requests_and_tokens_are_owner_scoped(owners):
    owner_a, owner_b = owners
    parameters = {"repository": "private/repo", "branch": "feature"}
    scope = ("repository:private/repo",)
    request = approval_store.create_request(
        action_type="repository.write", target="private/repo",
        parameters=parameters, scope=scope, estimated_cost=0.0,
        owner_id=owner_a,
    )
    with pytest.raises(approval_store.ApprovalStoreError, match="not found"):
        approval_store.decide_request(request["id"], approve=True, owner_id=owner_b)

    approved = approval_store.decide_request(request["id"], approve=True, owner_id=owner_a)
    with pytest.raises(approval_store.ApprovalStoreError, match="invalid"):
        approval_store.consume_token(
            raw_token=approved["token"], action_type="repository.write",
            target="private/repo", parameters=parameters, scope=scope,
            estimated_cost=0.0, owner_id=owner_b,
        )
    consumed = approval_store.consume_token(
        raw_token=approved["token"], action_type="repository.write",
        target="private/repo", parameters=parameters, scope=scope,
        estimated_cost=0.0, owner_id=owner_a,
    )
    assert consumed["authorized"] is True


def test_evidence_sources_and_claims_are_owner_scoped(owners):
    owner_a, owner_b = owners
    source = evidence_store.add_source(
        source_type="text", content="Private source text", owner_id=owner_a,
        provenance_note="User-provided test evidence",
    )
    assert evidence_store.list_sources(owner_id=owner_b) == []
    assert research.search_local_evidence("Private source text", owner_id=owner_b) == []
    assert research.search_local_evidence("Private source text", owner_id=owner_a)
    assert evidence_store.get_source(source["id"], owner_id=owner_b) is None
    with pytest.raises(evidence_store.EvidenceLedgerError, match="not found"):
        evidence_store.add_claim(
            text="Cross-tenant claim", source_ids=[source["id"]],
            owner_id=owner_b,
        )
    claim = evidence_store.add_claim(
        text="Owner A claim", source_ids=[source["id"]], owner_id=owner_a,
    )
    assert evidence_store.list_claims(owner_id=owner_b) == []
    assert evidence_store.update_claim(
        claim["id"], status="SUPPORTED", owner_id=owner_b,
    ) is None
    own_claims = evidence_store.list_claims(owner_id=owner_a)
    assert len(own_claims) == 1
    assert own_claims[0]["text"] == "Owner A claim"


def test_connectors_and_encrypted_secrets_are_owner_scoped(owners):
    owner_a, owner_b = owners
    connector = connectors.create_connector(
        name="PrivateAPI", base_url="https://api.example.invalid",
        auth_type="bearer", secret="owner-a-secret", owner_id=owner_a,
    )
    assert connectors.list_connectors(owner_id=owner_b) == []
    assert connectors._connector(connector["id"], owner_id=owner_b, include_secret=True) is None
    assert connectors.delete_connector(connector["id"], owner_id=owner_b) is False

    tool = connectors.create_tool(
        connector["id"], name="ReadHealth", description="Read service health",
        method="GET", path="/health",
        input_schema={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        owner_id=owner_a, read_only=True,
    )
    assert connectors.list_tools(connector["id"], owner_id=owner_b) == []
    own_connector = connectors._connector(connector["id"], owner_id=owner_a, include_secret=True)
    assert own_connector["secret"] == "owner-a-secret"
    assert connectors.list_tools(connector["id"], owner_id=owner_a)[0]["id"] == tool["id"]



def test_native_monitor_is_deny_by_default_and_admin_only(monkeypatch):
    from fastapi import HTTPException

    settings = SimpleNamespace(astra_admin_clerk_user_ids="")
    monkeypatch.setattr(native_monitor, "get_settings", lambda: settings)
    normal_user = SimpleNamespace(state=SimpleNamespace(astra_user={
        "id": str(uuid.uuid4()), "clerk_user_id": "user_regular",
    }))
    with pytest.raises(HTTPException) as denied_unconfigured:
        native_monitor._require_native_admin(normal_user)
    assert denied_unconfigured.value.status_code == 403

    settings.astra_admin_clerk_user_ids = "user_admin_1,user_admin_2"
    with pytest.raises(HTTPException) as denied_regular:
        native_monitor._require_native_admin(normal_user)
    assert denied_regular.value.status_code == 403

    admin_user = SimpleNamespace(state=SimpleNamespace(astra_user={
        "id": str(uuid.uuid4()), "clerk_user_id": "user_admin_2",
    }))
    assert native_monitor._require_native_admin(admin_user) is None
