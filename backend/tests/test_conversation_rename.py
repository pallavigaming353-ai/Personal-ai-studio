from fastapi.testclient import TestClient

from app import memory
from app.main import app


def test_conversation_can_be_renamed_and_title_is_persisted(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "memory.sqlite3")
    with TestClient(app) as client:
        created = client.post("/api/conversations", json={"title": "New chat"})
        assert created.status_code == 200
        conversation_id = created.json()["id"]

        renamed = client.patch(
            f"/api/conversations/{conversation_id}",
            json={"title": "  ASTRA   Plugin Work  "},
        )
        assert renamed.status_code == 200
        assert renamed.json()["title"] == "ASTRA   Plugin Work"

        detail = client.get(f"/api/conversations/{conversation_id}")
        assert detail.status_code == 200
        assert detail.json()["title"] == "ASTRA Plugin Work"


def test_conversation_rename_rejects_blank_title(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "memory.sqlite3")
    with TestClient(app) as client:
        created = client.post("/api/conversations", json={"title": "New chat"})
        response = client.patch(
            f"/api/conversations/{created.json()['id']}",
            json={"title": "   "},
        )
        assert response.status_code == 422
