import hashlib
import uuid

import pytest

from app import research, research_live
from app.web_search import SearchUnavailable


@pytest.fixture()
def ledger(monkeypatch):
    records = []

    def add_source(*, source_type="text", title=None, content="", project_id=None, owner_id="owner-1"):
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        item = {
            "id": str(uuid.uuid4()), "owner_id": owner_id,
            "project_id": project_id, "source_type": source_type,
            "title": title, "publisher": None, "canonical_url": None,
            "provenance_note": "", "content_sha256": digest,
            "published_at": None, "accessed_at": "2026-12-11T00:00:00+00:00",
        }
        records.append({**item, "content": content})
        return item

    def list_sources(*, owner_id, project_id=None):
        return [
            {key: value for key, value in item.items() if key != "content"}
            for item in records
            if item["owner_id"] == owner_id
            and (project_id is None or item["project_id"] == project_id)
        ]

    def get_source(source_id, *, owner_id):
        for item in records:
            if item["id"] == source_id and item["owner_id"] == owner_id:
                return {"content": item["content"]}
        return None

    monkeypatch.setattr(research, "list_sources", list_sources)
    monkeypatch.setattr(research, "get_source", get_source)
    return add_source


def test_research_plan_is_transparent_about_planned_queries():
    plan = research.plan_research("How did the UPI payment fraud operate?")
    assert plan["queries"][0] == "How did the UPI payment fraud operate?"
    assert plan["live_web_retrieval"] is False
    assert "primary_source_records" in plan["research_dimensions"]


def test_local_retrieval_returns_provenance_and_keyword_matches(ledger):
    source = ledger(
        source_type="text", title="UPI fraud advisory",
        content="The advisory describes UPI payment fraud and remote access applications."
    )
    matches = research.search_local_evidence("UPI payment fraud", limit=10, owner_id="owner-1")
    assert matches[0]["source_id"] == source["id"]
    assert matches[0]["inspection_status"] == "USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED"


def test_project_filter_does_not_return_other_project_sources(ledger):
    project_a, project_b = str(uuid.uuid4()), str(uuid.uuid4())
    ledger(content="UPI fraud evidence", project_id=project_a)
    assert research.search_local_evidence(
        "UPI fraud", project_b, owner_id="owner-1"
    ) == []


def test_run_research_reports_unconfigured_provider_without_fabricating_results(monkeypatch):
    monkeypatch.setattr(
        research_live, "discover",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            SearchUnavailable("No live search provider is configured.")
        ),
    )
    monkeypatch.setattr(research_live, "search_local_evidence", lambda *args, **kwargs: [])
    result = research.run_research(
        "Investigate a new malware campaign", owner_id="owner-1"
    )
    assert result["source_count"] == 0
    assert result["research_status"] == "LIVE_SEARCH_NOT_CONFIGURED_OR_UNAVAILABLE"
    assert result["live_web_retrieval"] is False


def test_research_rejects_invalid_limits():
    with pytest.raises(ValueError):
        research.plan_research("Question", max_queries=99)
    with pytest.raises(ValueError):
        research.search_local_evidence("Question", limit=0, owner_id="owner-1")


def test_retrieval_includes_ranked_snippets_and_offsets(ledger):
    source = ledger(
        source_type="text", title="UPI payment fraud",
        content="Background context. UPI payment fraud can involve remote access applications. Further notes."
    )
    result = research.search_local_evidence(
        "UPI payment fraud remote access", owner_id="owner-1"
    )
    assert result[0]["source_id"] == source["id"]
    assert result[0]["retrieval_score"] > 0
    snippet = result[0]["snippets"][0]
    assert "remote access" in snippet["text"]
    assert snippet["start_offset"] < snippet["end_offset"]


def test_local_retrieval_excludes_content_when_stored_hash_does_not_match(monkeypatch):
    original = "The original UPI fraud advisory."
    source = {
        "id": "source-1", "title": "Tampered advisory",
        "publisher": None, "canonical_url": None, "provenance_note": "",
        "source_type": "text", "published_at": None,
        "accessed_at": "2026-12-11T00:00:00+00:00",
        "content_sha256": hashlib.sha256(original.encode("utf-8")).hexdigest(),
    }
    monkeypatch.setattr(research, "list_sources", lambda **kwargs: [source])
    monkeypatch.setattr(
        research, "get_source",
        lambda *args, **kwargs: {"content": "Changed content about UPI fraud."},
    )
    failures = []
    results = research.search_local_evidence(
        "UPI fraud", owner_id="owner-1", integrity_failures=failures
    )
    assert results == []
    assert failures[0]["status"] == "CONTENT_HASH_MISMATCH"
    assert failures[0]["source_id"] == "source-1"
