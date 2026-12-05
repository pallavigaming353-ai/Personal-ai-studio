import pytest
from fastapi.testclient import TestClient

from app import evidence_store
from app.main import app


@pytest.fixture()
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence_store, "DB_PATH", tmp_path / "evidence.sqlite3")
    evidence_store.initialize_evidence_store()
    return evidence_store


def test_source_is_persisted_with_content_hash_and_nonverification_status(ledger):
    source = ledger.add_source(source_type="text", content="  Original source text  ",
                               title="User supplied")
    fetched = ledger.get_source(source["id"])
    assert fetched["content"] == "Original source text"
    assert fetched["content_sha256"] == source["content_sha256"]
    assert fetched["inspection_status"] == "USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED"


def test_url_source_requires_absolute_http_url(ledger):
    with pytest.raises(ledger.EvidenceLedgerError):
        ledger.add_source(source_type="url", canonical_url="javascript:alert(1)", content="text")


def test_claim_cannot_reference_missing_source(ledger):
    with pytest.raises(ledger.EvidenceLedgerError, match="not found"):
        ledger.add_claim(text="A claim", source_ids=["missing"])


def test_claim_and_source_project_scope_must_match(ledger):
    import uuid
    project_a, project_b = str(uuid.uuid4()), str(uuid.uuid4())
    source = ledger.add_source(source_type="text", content="evidence", project_id=project_a)
    with pytest.raises(ledger.EvidenceLedgerError, match="same project"):
        ledger.add_claim(text="claim", source_ids=[source["id"]], project_id=project_b)


def test_claim_defaults_to_unverified_and_links_source(ledger):
    source = ledger.add_source(source_type="text", content="source text")
    claim = ledger.add_claim(text="Claim from supplied evidence", source_ids=[source["id"]])
    assert claim["status"] == "UNVERIFIED"
    assert claim["source_ids"] == [source["id"]]


def test_evidence_api_rejects_unknown_fields_and_invalid_source_url(ledger):
    client = TestClient(app)
    response = client.post("/api/evidence/sources", json={
        "source_type": "url", "canonical_url": "file:///etc/passwd",
        "content": "not fetched", "unexpected": True,
    })
    assert response.status_code == 422


def test_evidence_api_creates_and_lists_claims(ledger):
    client = TestClient(app)
    source = client.post("/api/evidence/sources", json={
        "source_type": "text", "content": "User supplied excerpt"
    })
    assert source.status_code == 200
    claim = client.post("/api/evidence/claims", json={
        "text": "An atomic claim", "source_ids": [source.json()["id"]]
    })
    assert claim.status_code == 200
    assert claim.json()["status"] == "UNVERIFIED"
    assert client.get("/api/evidence/claims").json()["items"][0]["id"] == claim.json()["id"]


def test_claim_status_can_be_updated_by_explicit_review(ledger):
    claim = ledger.add_claim(text="Claim requiring review", source_ids=[])
    reviewed = ledger.update_claim(claim["id"], status="CONTEXT_REQUIRED",
                                   rationale="The excerpt lacks date and jurisdiction.")
    assert reviewed["status"] == "CONTEXT_REQUIRED"
    assert reviewed["rationale"] == "The excerpt lacks date and jurisdiction."


def test_claim_status_update_rejects_unknown_status(ledger):
    claim = ledger.add_claim(text="Claim", source_ids=[])
    with pytest.raises(ledger.EvidenceLedgerError, match="Invalid evidence status"):
        ledger.update_claim(claim["id"], status="CONFIRMED")


def test_evidence_api_allows_explicit_claim_review(ledger):
    with TestClient(app) as client:
        created = client.post("/api/evidence/claims", json={"text": "Claim to review"})
        assert created.status_code == 200
        reviewed = client.patch(f"/api/evidence/claims/{created.json()['id']}", json={
            "status": "DISPUTED", "rationale": "Conflicting source material needs review."
        })
        assert reviewed.status_code == 200
        assert reviewed.json()["status"] == "DISPUTED"
