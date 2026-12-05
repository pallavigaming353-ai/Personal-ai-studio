from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app import memory
from app.main import app

client = TestClient(app)


def test_projects_and_conversation_history_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "workspace.sqlite3")

    project = client.post("/api/projects", json={"name": "Decode Cyber Crime"})
    assert project.status_code == 200
    project_id = project.json()["id"]

    created = client.post(
        "/api/conversations",
        json={"title": "New chat", "project_id": project_id},
    )
    assert created.status_code == 200
    conversation_id = created.json()["id"]

    memory.save_turn(conversation_id, "user", "Explain prompt injection")
    memory.save_turn(conversation_id, "assistant", "It is an input trust-boundary attack.")

    listing = client.get("/api/conversations")
    assert listing.status_code == 200
    assert listing.json()["items"][0]["title"] == "Explain prompt injection"
    assert listing.json()["items"][0]["project_id"] == project_id

    detail = client.get(f"/api/conversations/{conversation_id}")
    assert detail.status_code == 200
    assert [turn["role"] for turn in detail.json()["turns"]] == ["user", "assistant"]

    moved = client.patch(
        f"/api/conversations/{conversation_id}/project",
        json={"project_id": None},
    )
    assert moved.status_code == 200
    assert client.get("/api/conversations", params={"project_id": "none"}).json()["items"][0]["id"] == conversation_id


def test_project_delete_keeps_conversations_in_all_chats(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "workspace.sqlite3")
    project = client.post("/api/projects", json={"name": "Temporary"}).json()
    conversation = client.post(
        "/api/conversations",
        json={"title": "Keep this chat", "project_id": project["id"]},
    ).json()

    deleted = client.delete(f"/api/projects/{project['id']}")
    assert deleted.status_code == 200

    detail = client.get(f"/api/conversations/{conversation['id']}")
    assert detail.status_code == 200
    assert detail.json()["project_id"] is None


def test_invalid_project_assignment_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "workspace.sqlite3")
    conversation = client.post("/api/conversations", json={"title": "Chat"}).json()

    response = client.patch(
        f"/api/conversations/{conversation['id']}/project",
        json={"project_id": str(uuid4())},
    )
    assert response.status_code == 404
