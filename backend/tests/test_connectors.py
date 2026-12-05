import asyncio
from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from app import connectors
from app.main import app


@pytest.fixture()
def connector_db(tmp_path, monkeypatch):
    monkeypatch.setattr(connectors, "DB_PATH", tmp_path / "connectors.sqlite3")
    key = Fernet.generate_key().decode("ascii")
    monkeypatch.setattr(connectors, "get_settings", lambda: SimpleNamespace(
        astra_connector_encryption_key=key,
        astra_connector_allowed_hosts="api.example.com",
    ))
    connectors.initialize_connector_store()
    return connectors


def create_api_connector(store):
    return store.create_connector(
        name="demo_api", base_url="https://api.example.com/v1",
        auth_type="bearer", secret="secret-value-never-return-this",
    )


def test_connector_secret_is_encrypted_and_never_returned(connector_db):
    item = create_api_connector(connector_db)
    assert "secret" not in item
    assert item["auth_configured"] is True
    with connector_db._db() as db:
        row = db.execute("SELECT encrypted_secret FROM connectors WHERE id=?",
                         (item["id"],)).fetchone()
    assert b"secret-value-never-return-this" not in bytes(row["encrypted_secret"])
    assert connector_db._connector(item["id"], include_secret=True)["secret"] == "secret-value-never-return-this"


@pytest.mark.parametrize("url", [
    "http://api.example.com",
    "https://localhost/api",
    "https://127.0.0.1/api",
    "https://user:pass@api.example.com",
    "https://api.example.com/path?token=secret",
])
def test_connector_rejects_unsafe_base_urls(connector_db, url):
    with pytest.raises(connector_db.ConnectorStoreError):
        connector_db.create_connector(name="bad_api", base_url=url, auth_type="none", secret=None)


def test_tool_registration_requires_strict_schema_and_declared_path_parameters(connector_db):
    connector = connector_db.create_connector(
        name="read_api", base_url="https://api.example.com", auth_type="none", secret=None,
    )
    with pytest.raises(connector_db.ConnectorStoreError, match="path parameter"):
        connector_db.create_tool(
            connector["id"], name="get_item", description="Get one item",
            method="GET", path="/items/{item_id}",
            input_schema={"type": "object", "properties": {}, "required": [],
                          "additionalProperties": False},
        )
    with pytest.raises(connector_db.ConnectorStoreError, match="additionalProperties"):
        connector_db.create_tool(
            connector["id"], name="get_items", description="List items",
            method="GET", path="/items",
            input_schema={"type": "object", "properties": {}, "required": [],
                          "additionalProperties": True},
        )


def test_write_tool_requires_approval_before_any_network_request(connector_db, monkeypatch):
    connector = create_api_connector(connector_db)
    connector_db.create_tool(
        connector["id"], name="create_item", description="Create an item",
        method="POST", path="/items",
        input_schema={"type": "object", "properties": {"name": {"type": "string"}},
                      "required": ["name"], "additionalProperties": False},
    )
    monkeypatch.setattr(connector_db, "_assert_public_destination",
                        lambda host: pytest.fail("Network must not be reached before approval"))
    with pytest.raises(connector_db.ConnectorStoreError, match="approve an ASTRA approval"):
        asyncio.run(connector_db.invoke_tool(
            connector["id"], "create_item", {"name": "test"}, None,
        ))


def test_read_only_tool_registration_and_validation(connector_db):
    connector = connector_db.create_connector(
        name="read_api", base_url="https://api.example.com", auth_type="none", secret=None,
    )
    tool = connector_db.create_tool(
        connector["id"], name="get_item", description="Get one item",
        method="GET", path="/items/{item_id}", read_only=True,
        input_schema={"type": "object",
                      "properties": {"item_id": {"type": "string"}},
                      "required": ["item_id"], "additionalProperties": False},
    )
    assert tool["approval_required"] is False
    with pytest.raises(connector_db.ConnectorStoreError, match="Missing required"):
        connector_db._validate_arguments(tool["input_schema"], {})
    with pytest.raises(connector_db.ConnectorStoreError, match="undeclared"):
        connector_db._validate_arguments(tool["input_schema"], {"item_id": "1", "admin": True})


def test_connector_disable_and_delete_cascade_tools(connector_db):
    connector = connector_db.create_connector(
        name="read_api", base_url="https://api.example.com", auth_type="none", secret=None,
    )
    connector_db.create_tool(
        connector["id"], name="get_items", description="List items",
        method="GET", path="/items",
        input_schema={"type": "object", "properties": {}, "required": [],
                      "additionalProperties": False},
    )
    assert connector_db.set_connector_enabled(connector["id"], False)
    assert connector_db._connector(connector["id"])["enabled"] == 0
    assert connector_db.delete_connector(connector["id"])
    assert connector_db.list_tools(connector["id"]) == []


def test_connector_api_rejects_unknown_fields_and_lists_safe_metadata(connector_db):
    with TestClient(app) as client:
        bad = client.post("/api/connectors", json={
            "name": "bad_api", "base_url": "https://api.example.com",
            "auth_type": "none", "secret": None, "unexpected": True,
        })
        assert bad.status_code == 422
        created = client.post("/api/connectors", json={
            "name": "public_api", "base_url": "https://api.example.com",
            "auth_type": "none", "secret": None,
        })
        assert created.status_code == 201
        assert "secret" not in created.json()
        listed = client.get("/api/connectors")
        assert listed.status_code == 200
        assert listed.json()["items"][0]["name"] == "public_api"


def test_connector_hostname_must_be_explicitly_allowlisted(connector_db):
    with pytest.raises(connector_db.ConnectorStoreError, match="ASTRA_CONNECTOR_ALLOWED_HOSTS"):
        connector_db.create_connector(
            name="other_api", base_url="https://unapproved.example.net",
            auth_type="none", secret=None,
        )


def test_connector_rejects_reserved_api_key_header(connector_db):
    with pytest.raises(connector_db.ConnectorStoreError, match="reserved"):
        connector_db.create_connector(
            name="header_api", base_url="https://api.example.com",
            auth_type="api_key", secret="token", auth_header="Host",
        )


def test_tool_catalog_exposes_enabled_tool_schemas_without_credentials(connector_db):
    connector = create_api_connector(connector_db)
    connector_db.create_tool(
        connector["id"], name="get_user", description="Read profile",
        method="GET", path="/user", read_only=True,
        input_schema={"type": "object", "properties": {}, "required": [],
                      "additionalProperties": False},
    )
    with TestClient(app) as client:
        response = client.get("/api/connectors/catalog")
        assert response.status_code == 200
        item = response.json()["items"][0]
        assert item["function"]["name"] == "demo_api__get_user"
        assert item["approval_required"] is False
        assert "secret" not in response.text


def test_get_tool_is_not_implicitly_read_only(connector_db, monkeypatch):
    connector = connector_db.create_connector(
        name="read_api", base_url="https://api.example.com", auth_type="none", secret=None,
    )
    tool = connector_db.create_tool(
        connector["id"], name="get_items", description="List items",
        method="GET", path="/items",
        input_schema={"type": "object", "properties": {}, "required": [],
                      "additionalProperties": False},
    )
    assert tool["approval_required"] is True
    monkeypatch.setattr(connector_db, "_assert_public_destination",
                        lambda host: pytest.fail("Approval must be checked before network access"))
    with pytest.raises(connector_db.ConnectorStoreError, match="approve an ASTRA approval"):
        asyncio.run(connector_db.invoke_tool(connector["id"], "get_items", {}, None))


def test_non_get_tool_cannot_be_marked_read_only(connector_db):
    connector = connector_db.create_connector(
        name="write_api", base_url="https://api.example.com", auth_type="none", secret=None,
    )
    with pytest.raises(connector_db.ConnectorStoreError, match="Only GET"):
        connector_db.create_tool(
            connector["id"], name="create_item", description="Create item",
            method="POST", path="/items", read_only=True,
            input_schema={"type": "object", "properties": {}, "required": [],
                          "additionalProperties": False},
        )
