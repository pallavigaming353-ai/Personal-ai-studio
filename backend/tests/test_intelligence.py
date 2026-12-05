from uuid import uuid4

from fastapi.testclient import TestClient

from app.main import app
from app import memory

client = TestClient(app)


def test_chat_persists_conversation_and_reuses_recent_context(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "memory.sqlite3")
    captured = []

    async def fake_chat(messages, model=None):
        captured.append(messages)
        return f"response-{len(captured)}"

    monkeypatch.setattr("app.main.chat", fake_chat)

    first = client.post("/api/chat", json={"message": "Remember this project is ASTRA."})
    assert first.status_code == 200
    conversation_id = first.json()["conversation_id"]

    second = client.post(
        "/api/chat",
        json={"message": "What is my project called?", "conversation_id": conversation_id},
    )
    assert second.status_code == 200
    assert second.json()["conversation_id"] == conversation_id
    assert {"role": "user", "content": "Remember this project is ASTRA."} in captured[1]
    assert {"role": "assistant", "content": "response-1"} in captured[1]


def test_user_managed_memory_is_included_in_assistant_context(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "memory.sqlite3")
    saved = client.post("/api/memory", json={"content": "My channel is Decode Cyber Crime."})
    assert saved.status_code == 200

    async def fake_chat(messages, model=None):
        assert "My channel is Decode Cyber Crime." in messages[0]["content"]
        return "Memory context received."

    monkeypatch.setattr("app.main.chat", fake_chat)
    response = client.post("/api/chat", json={"message": "What is my channel?"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Memory context received."


def test_memory_can_be_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "memory.sqlite3")
    saved = client.post("/api/memory", json={"content": "Temporary preference"})
    memory_id = saved.json()["id"]

    deleted = client.delete(f"/api/memory/{memory_id}")
    assert deleted.status_code == 200
    assert client.get("/api/memory").json()["count"] == 0


def test_chat_rejects_invalid_conversation_id():
    response = client.post(
        "/api/chat",
        json={"message": "Hello", "conversation_id": "not-a-uuid"},
    )
    assert response.status_code == 422


def test_failed_model_call_still_persists_user_message(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "memory.sqlite3")

    async def failing_chat(messages, model=None):
        from app.runtime import OllamaError\n        raise OllamaError("provider timeout")

    monkeypatch.setattr("app.main.chat", failing_chat)
    response = client.post("/api/chat", json={"message": "Please save this before inference."})
    assert response.status_code == 503
    items = client.get("/api/conversations").json()["items"]
    assert len(items) == 1
    detail = client.get(f"/api/conversations/{items[0]['id']}").json()
    assert detail["turns"] == [{
        "role": "user", "content": "Please save this before inference.",
        "created_at": detail["turns"][0]["created_at"],
    }]
