from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_review_runs_audit_then_revision_without_changing_chat(monkeypatch):
    calls = []

    async def fake_chat(messages, model=None):
        calls.append(messages)
        return "Audit: claim A is UNVERIFIED." if len(calls) == 1 else "Revised: [UNVERIFIED] claim A."

    monkeypatch.setattr("app.verification.chat", fake_chat)
    response = client.post(
        "/api/verification/review",
        json={"draft": "This is a sufficiently long draft containing a factual claim.", "evidence": ""},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(calls) == 2
    assert body["evidence_supplied"] is False
    assert body["status"] == "MODEL_ASSISTED_REVIEW_NOT_INDEPENDENT_VERIFICATION"
    assert "[UNVERIFIED]" in body["revised_draft"]


def test_review_rejects_too_short_draft():
    response = client.post("/api/verification/review", json={"draft": "Too short"})
    assert response.status_code == 422


def test_review_passes_only_user_supplied_evidence_to_audit(monkeypatch):
    captured = {}

    async def fake_chat(messages, model=None):
        captured.setdefault("calls", []).append(messages[-1]["content"])
        return "Audit" if len(captured["calls"]) == 1 else "Revision"

    monkeypatch.setattr("app.verification.chat", fake_chat)
    response = client.post(
        "/api/verification/review",
        json={
            "draft": "A sufficiently long factual draft that needs checking.",
            "evidence": "Evidence excerpt: the service returned HTTP 401.",
        },
    )
    assert response.status_code == 200
    assert "Evidence excerpt: the service returned HTTP 401." in captured["calls"][0]
    assert response.json()["evidence_supplied"] is True
