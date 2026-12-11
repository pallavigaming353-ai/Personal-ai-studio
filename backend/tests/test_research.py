import hashlib
import uuid

import pytest

from app import evidence_store
from app.research import plan_research, run_research, search_local_evidence


@pytest.fixture()
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence_store, "DB_PATH", tmp_path / "evidence.sqlite3")
    evidence_store.initialize_evidence_store()
    return evidence_store


def test_research_plan_is_transparent_about_local_only_retrieval():
    plan = plan_research("How did the UPI payment fraud operate?")
    assert plan["queries"][0] == "How did the UPI payment fraud operate?"
    assert plan["live_web_retrieval"] is False
    assert "primary_source_records" in plan["research_dimensions"]


def test_local_retrieval_returns_provenance_and_keyword_matches(ledger):
    source = ledger.add_source(
        source_type="text", title="UPI fraud advisory",
        content="The advisory describes UPI payment fraud and remote access applications."
    )
    matches = search_local_evidence("UPI payment fraud", limit=10)
    assert matches[0]["source_id"] == source["id"]
    assert matches[0]["inspection_status"] == "USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED"


def test_project_filter_does_not_return_other_project_sources(ledger):
    project_a, project_b = str(uuid.uuid4()), str(uuid.uuid4())
    ledger.add_source(source_type="text", content="UPI fraud evidence",
                      project_id=project_a)
    assert search_local_evidence("UPI fraud", project_b) == []


def test_run_research_does_not_claim_completion_without_evidence(ledger):
    result = run_research("Investigate a new malware campaign")
    assert result["source_count"] == 0
    assert result["research_status"] == "NO_LOCAL_EVIDENCE_RESEARCH_NOT_COMPLETED"
    assert result["live_web_retrieval"] is False


def test_research_rejects_invalid_limits():
    with pytest.raises(ValueError):
        plan_research("Question", max_queries=99)
    with pytest.raises(ValueError):
        search_local_evidence("Question", limit=0)


def test_retrieval_includes_ranked_snippets_and_offsets(ledger):
    source = ledger.add_source(
        source_type="text", title="UPI payment fraud",
        content="Background context. UPI payment fraud can involve remote access applications. Further notes."
    )
    result = search_local_evidence("UPI payment fraud remote access")
    assert result[0]["source_id"] == source["id"]
    assert result[0]["retrieval_score"] > 0
    snippet = result[0]["snippets"][0]
    assert "remote access" in snippet["text"]
    assert snippet["start_offset"] < snippet["end_offset"]



def test_local_retrieval_excludes_content_when_stored_hash_does_not_match(monkeypatch):
    original = "The original UPI fraud advisory."
    source = {
        "id": "source-1",
        "title": "Tampered advisory",
        "publisher": None,
        "canonical_url": None,
        "provenance_note": "",
        "content_sha256": hashlib.sha256(original.encode("utf-8")).hexdigest(),
    }
    monkeypatch.setattr("app.research.list_sources", lambda **kwargs: [source])
    monkeypatch.setattr(
        "app.research.get_source",
        lambda *args, **kwargs: {"content": "Changed content about UPI fraud."},
    )
    failures = []

    results = search_local_evidence(
        "UPI fraud", owner_id="owner-1", integrity_failures=failures
    )

    assert results == []
    assert failures[0]["status"] == "CONTENT_HASH_MISMATCH"
    assert failures[0]["source_id"] == "source-1"
