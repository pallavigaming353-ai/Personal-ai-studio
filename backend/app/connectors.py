"""Secure, user-managed REST plugin connectors for ASTRA.

Credentials are encrypted at rest and never returned by API responses. Connector
requests are HTTPS-only, reject private/reserved DNS targets, do not follow
redirects, and require one-time approval tokens for every non-GET operation.
"""
from __future__ import annotations

import ipaddress
import json
import math
import re
import socket
import uuid
from contextlib import contextmanager
from typing import Any
from datetime import datetime, timezone

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from urllib.parse import urlsplit

import httpx
from cryptography.fernet import Fernet, InvalidToken
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .approval_store import ApprovalStoreError, consume_token
from .config import get_settings

router = APIRouter(prefix="/api/connectors", tags=["connectors"])
""Secure, user-managed REST plugin connectors for ASTRA.

Credentials are encrypted at rest and never returned by API responses. Connector
requests are HTTPS-only, reject private/reserved DNS targets, do not follow
redirects, and require one-time approval tokens for every non-GET operation.
"""
from __future__ import annotations

import ipaddress
import json
import math
import re
import socket
import uuid
from contextlib import contextmanager
from typing import Any
from datetime import datetime, timezone

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from urllib.parse import urlsplit

import httpx
from cryptography.fernet import Fernet, InvalidToken
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from .approval_store import ApprovalStoreError, consume_token
from .config import get_settings

router = APIRouter(prefix="/api/connectors", tags=["connectors"])
_NAME = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]{1,63}$")
_HEADER = re.compile(r"^[A-Za-z0-9-]{1,64}$")
_ALLOWED_TYPES = {"string", "integer", "number", "boolean"}
_ALLOWED_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}


class ConnectorStoreError(ValueError):
    pass

def _owner(owner_id: str) -> str:
    if not owner_id or len(owner_id) > 64:
        raise ConnectorStoreError("Authenticated ASTRA owner is required.")
    return owner_id


def _connect():
    settings = get_settings()
    if not settings.database_url:
        raise RuntimeError("ASTRA PostgreSQL storage is not configured.")
    return psycopg.connect(settings.database_url, row_factory=dict_row, connect_timeout=10)


@contextmanager
def _db():
    connection = _connect()
    try:
        yield connection
    finally:
        connection.close()


def initialize_connector_store() -> None:
    with _db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_connectors (
                id UUID PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                base_url TEXT NOT NULL,
                auth_type TEXT NOT NULL CHECK(auth_type IN ('none','bearer','api_key')),
                auth_header TEXT,
                encrypted_secret BYTEA,
                enabled BOOLEAN NOT NULL DEFAULT TRUE,
                created_at TIMESTAMPTZ NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL,
                UNIQUE(owner_id,name),
                UNIQUE(id,owner_id)
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_connector_tools (
                id UUID PRIMARY KEY,
                connector_id UUID NOT NULL,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                description TEXT NOT NULL,
                method TEXT NOT NULL,
                path TEXT NOT NULL,
                input_schema_json JSONB NOT NULL,
                read_only BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TIMESTAMPTZ NOT NULL,
                UNIQUE(connector_id,name),
                FOREIGN KEY(connector_id,owner_id)
                    REFERENCES astra_connectors(id,owner_id) ON DELETE CASCADE
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS astra_connector_audit (
                id UUID PRIMARY KEY,
                owner_id TEXT NOT NULL REFERENCES astra_identities(id) ON DELETE CASCADE,
                connector_id UUID NOT NULL,
                tool_name TEXT NOT NULL,
                method TEXT NOT NULL,
                outcome TEXT NOT NULL,
                occurred_at TIMESTAMPTZ NOT NULL,
                details_json JSONB NOT NULL
            )
        """)
        db.execute("CREATE INDEX IF NOT EXISTS idx_astra_connectors_owner ON astra_connectors(owner_id,name)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_astra_connector_tools_owner ON astra_connector_tools(owner_id,connector_id,name)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_astra_connector_audit_owner_time ON astra_connector_audit(owner_id,occurred_at DESC)")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _cipher() -> Fernet:
    raw = get_settings().astra_connector_encryption_key.strip()
    if not raw:
        raise ConnectorStoreError(
            "Connector credential encryption is not configured. Set ASTRA_CONNECTOR_ENCRYPTION_KEY."
        )
    try:
        return Fernet(raw.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise ConnectorStoreError(
            "ASTRA_CONNECTOR_ENCRYPTION_KEY must be a valid Fernet key."
        ) from exc


def _validate_base_url(value: str) -> str:
    parsed = urlsplit(value.strip())
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise ConnectorStoreError("Connector base URL must be HTTPS and cannot contain credentials, query or fragment.")
    host = parsed.hostname.rstrip(".").lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".local", ".internal", ".localhost")):
        raise ConnectorStoreError("Local and internal connector hosts are not allowed.")
    if any(part in {".", ".."} for part in parsed.path.split("/")):
        raise ConnectorStoreError("Connector base URL cannot contain dot-segment paths.")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise ConnectorStoreError("Connector base URL must use a public DNS hostname, not an IP address.")
    if len(value) > 2048:
        raise ConnectorStoreError("Connector base URL is too long.")
    allowed_hosts = {
        item.strip().rstrip(".").lower()
        for item in get_settings().astra_connector_allowed_hosts.split(",")
        if item.strip()
    }
    if host not in allowed_hosts:
        raise ConnectorStoreError("Connector hostname is not in ASTRA_CONNECTOR_ALLOWED_HOSTS.")
    return value.strip().rstrip("/")


def _assert_public_destination(host: str) -> None:
    try:
        records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ConnectorStoreError("Connector host could not be resolved.") from exc
    addresses = {record[4][0] for record in records}
    if not addresses:
        raise ConnectorStoreError("Connector host did not resolve to an address.")
    for raw in addresses:
        address = ipaddress.ip_address(raw.split("%", 1)[0])
        if not address.is_global:
            raise ConnectorStoreError("Connector host resolves to a private, reserved or non-public address.")


def _public_connector(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(row["id"]), "name": row["name"], "base_url": row["base_url"],
        "auth_type": row["auth_type"], "auth_configured": bool(row["encrypted_secret"]) or row["auth_type"] == "none",
        "enabled": bool(row["enabled"]), "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def list_connectors(*, owner_id: str) -> list[dict[str, Any]]:
    owner_id = _owner(owner_id)
    with _db() as db:
        rows = db.execute("SELECT * FROM astra_connectors WHERE owner_id=%s ORDER BY LOWER(name)", (owner_id,)).fetchall()
    return [_public_connector(row) for row in rows]


def create_connector(*, name: str, base_url: str, auth_type: str,
                     secret: str | None, owner_id: str, auth_header: str = "X-API-Key") -> dict:
    owner_id = _owner(owner_id)
    clean_name = name.strip()
    if not _NAME.fullmatch(clean_name):
        raise ConnectorStoreError("Connector name must start with a letter and contain 2–64 letters, numbers, '_' or '-'.")
    url = _validate_base_url(base_url)
    if auth_type not in {"none", "bearer", "api_key"}:
        raise ConnectorStoreError("auth_type must be none, bearer or api_key.")
    if auth_type == "none" and secret:
        raise ConnectorStoreError("Do not provide a secret for an unauthenticated connector.")
    if auth_type != "none" and (not secret or len(secret) > 8192 or any(ord(ch) < 32 for ch in secret)):
        raise ConnectorStoreError("A credential of 1–8192 characters without control characters is required.")
    if (not _HEADER.fullmatch(auth_header)
            or auth_header.lower() in {"host", "content-length", "connection", "transfer-encoding",
                                       "proxy-authorization", "cookie", "set-cookie", "accept",
                                       "content-type"}):
        raise ConnectorStoreError("API key header name is invalid or reserved.")
    encrypted = _cipher().encrypt(secret.encode("utf-8")) if secret else None
    now, identifier = datetime.now(timezone.utc), uuid.uuid4()
    with _db() as db:
        try:
            db.execute(
                """INSERT INTO astra_connectors
                (id,owner_id,name,base_url,auth_type,auth_header,encrypted_secret,enabled,created_at,updated_at)
                VALUES (%s,%s,%s,%s,%s,%s,%s,TRUE,%s,%s)""",
                (identifier, owner_id, clean_name, url, auth_type,
                 auth_header if auth_type == "api_key" else None, encrypted, now, now),
            )
        except psycopg.errors.UniqueViolation as exc:
            raise ConnectorStoreError("A connector with this name already exists.") from exc
        row = db.execute("SELECT * FROM astra_connectors WHERE id=%s AND owner_id=%s",
                         (identifier, owner_id)).fetchone()
    return _public_connector(row)


def _connector(connector_id: str, *, owner_id: str, include_secret: bool = False) -> dict[str, Any] | None:
    owner_id = _owner(owner_id)
    try:
        connector_uuid = uuid.UUID(connector_id)
    except (ValueError, TypeError):
        return None
    with _db() as db:
        row = db.execute("SELECT * FROM astra_connectors WHERE id=%s AND owner_id=%s",
                         (connector_uuid, owner_id)).fetchone()
    if not row:
        return None
    result = dict(row)
    if include_secret and result["encrypted_secret"]:
        try:
            result["secret"] = _cipher().decrypt(bytes(result["encrypted_secret"])).decode("utf-8")
        except (InvalidToken, UnicodeDecodeError) as exc:
            raise ConnectorStoreError("Stored connector credential cannot be decrypted. Check the encryption key.") from exc
    return result


def set_connector_enabled(connector_id: str, enabled: bool, *, owner_id: str) -> bool:
    owner_id = _owner(owner_id)
    try:
        connector_uuid = uuid.UUID(connector_id)
    except (ValueError, TypeError):
        return False
    with _db() as db:
        cursor = db.execute(
            "UPDATE astra_connectors SET enabled=%s,updated_at=%s WHERE id=%s AND owner_id=%s",
            (enabled, datetime.now(timezone.utc), connector_uuid, owner_id),
        )
    return cursor.rowcount == 1


def delete_connector(connector_id: str, *, owner_id: str) -> bool:
    owner_id = _owner(owner_id)
    try:
        connector_uuid = uuid.UUID(connector_id)
    except (ValueError, TypeError):
        return False
    with _db() as db:
        cursor = db.execute("DELETE FROM astra_connectors WHERE id=%s AND owner_id=%s",
                            (connector_uuid, owner_id))
    return cursor.rowcount == 1


def _validate_tool_schema(schema: dict) -> dict:
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ConnectorStoreError("Tool input_schema must be a JSON object schema.")
    if schema.get("additionalProperties", False) is not False:
        raise ConnectorStoreError("Tool schemas must set additionalProperties to false.")
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    if not isinstance(properties, dict) or len(properties) > 40:
        raise ConnectorStoreError("Tool schema may contain at most 40 properties.")
    if (not isinstance(required, list) or len(required) > 40
            or any(not isinstance(item, str) for item in required)
            or not set(required).issubset(properties)):
        raise ConnectorStoreError("Tool schema required fields must refer to declared properties.")
    normalized = {}
    for key, spec in properties.items():
        if not isinstance(key, str) or not _NAME.fullmatch(key) or not isinstance(spec, dict):
            raise ConnectorStoreError("Tool property names and definitions are invalid.")
        if spec.get("type") not in _ALLOWED_TYPES:
            raise ConnectorStoreError("Tool properties support only string, integer, number and boolean types.")
        item = {"type": spec["type"]}
        if "description" in spec:
            if not isinstance(spec["description"], str) or len(spec["description"]) > 500:
                raise ConnectorStoreError("Tool property description is invalid.")
            item["description"] = spec["description"]
        if "enum" in spec:
            if not isinstance(spec["enum"], list) or len(spec["enum"]) > 100:
                raise ConnectorStoreError("Tool enum must be a list of at most 100 values.")
            item["enum"] = spec["enum"]
        normalized[key] = item
    return {"type": "object", "properties": normalized, "required": required, "additionalProperties": False}


def _validate_path(path: str) -> str:
    if (not path.startswith("/") or path.startswith("//") or len(path) > 1024
            or "?" in path or "#" in path or "%" in path or "\\" in path
            or any(part in {".", ".."} for part in path.split("/"))):
        raise ConnectorStoreError("Tool path must be a safe relative API path beginning with '/'.")
    placeholders = re.findall(r"\{([a-zA-Z][a-zA-Z0-9_-]{0,63})\}", path)
    if "{" in re.sub(r"\{[a-zA-Z][a-zA-Z0-9_-]{0,63}\}", "", path) or "}" in re.sub(r"\{[a-zA-Z][a-zA-Z0-9_-]{0,63}\}", "", path):
        raise ConnectorStoreError("Tool path contains an invalid path parameter.")
    if len(placeholders) != len(set(placeholders)):
        raise ConnectorStoreError("Tool path parameters must be unique.")
    return path


def create_tool(connector_id: str, *, name: str, description: str,
                method: str, path: str, input_schema: dict, owner_id: str, read_only: bool = False) -> dict:
    owner_id = _owner(owner_id)
    connector = _connector(connector_id, owner_id=owner_id)
    if not connector:
        raise ConnectorStoreError("Connector not found.")
    clean_name = name.strip()
    if not _NAME.fullmatch(clean_name):
        raise ConnectorStoreError("Tool name must start with a letter and contain 2–64 letters, numbers, '_' or '-'.")
    verb = method.upper()
    if verb not in _ALLOWED_METHODS:
        raise ConnectorStoreError("Tool method must be GET, POST, PUT, PATCH or DELETE.")
    if read_only and verb != "GET":
        raise ConnectorStoreError("Only GET tools can be explicitly marked read-only.")
    if len(f"{connector['name']}__{clean_name}") > 64:
        raise ConnectorStoreError("Connector-prefixed tool name must not exceed 64 characters.")
    clean_path = _validate_path(path)
    schema = _validate_tool_schema(input_schema)
    placeholders = set(re.findall(r"\{([a-zA-Z][a-zA-Z0-9_-]{0,63})\}", clean_path))
    if not placeholders.issubset(set(schema["required"])):
        raise ConnectorStoreError("Every path parameter must be declared as a required input_schema property.")
    if not isinstance(description, str) or not description.strip() or len(description) > 1000:
        raise ConnectorStoreError("Tool description must contain 1–1000 characters.")
    identifier, now = uuid.uuid4(), datetime.now(timezone.utc)
    with _db() as db:
        try:
            db.execute(
                """INSERT INTO astra_connector_tools
                (id,connector_id,owner_id,name,description,method,path,input_schema_json,read_only,created_at)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (identifier, uuid.UUID(connector_id), owner_id, clean_name, description.strip(),
                 verb, clean_path, Jsonb(schema), read_only, now),
            )
        except psycopg.errors.UniqueViolation as exc:
            raise ConnectorStoreError("A tool with this name already exists on the connector.") from exc
    return {"id": str(identifier), "connector_id": connector_id, "name": clean_name,
            "description": description.strip(), "method": verb, "path": clean_path,
            "input_schema": schema, "read_only": read_only, "approval_required": not read_only}


def list_tools(connector_id: str, *, owner_id: str) -> list[dict]:
    owner_id = _owner(owner_id)
    try:
        connector_uuid = uuid.UUID(connector_id)
    except (ValueError, TypeError):
        return []
    with _db() as db:
        rows = db.execute("SELECT * FROM astra_connector_tools WHERE connector_id=%s AND owner_id=%s ORDER BY name",
                          (connector_uuid, owner_id)).fetchall()
    return [{
        "id": str(row["id"]), "connector_id": str(row["connector_id"]), "name": row["name"],
        "description": row["description"], "method": row["method"], "path": row["path"],
        "input_schema": row["input_schema_json"],
        "read_only": bool(row["read_only"]),
        "approval_required": not bool(row["read_only"]),
    } for row in rows]


def _validate_arguments(schema: dict, arguments: dict) -> None:
    if not isinstance(arguments, dict):
        raise ConnectorStoreError("Tool arguments must be a JSON object.")
    properties = schema["properties"]
    if set(arguments) - set(properties):
        raise ConnectorStoreError("Tool arguments contain undeclared fields.")
    missing = set(schema["required"]) - set(arguments)
    if missing:
        raise ConnectorStoreError("Missing required tool arguments: " + ", ".join(sorted(missing)))
    for key, value in arguments.items():
        spec = properties[key]
        kind = spec["type"]
        valid = (
            isinstance(value, str) if kind == "string" else
            isinstance(value, bool) if kind == "boolean" else
            isinstance(value, int) and not isinstance(value, bool) if kind == "integer" else
            isinstance(value, (int, float)) and not isinstance(value, bool) if kind == "number" else False
        )
        if not valid:
            raise ConnectorStoreError(f"Tool argument '{key}' must be {kind}.")
        if kind == "number" and not math.isfinite(value):
            raise ConnectorStoreError(f"Tool argument '{key}' must be a finite number.")
        if "enum" in spec and value not in spec["enum"]:
            raise ConnectorStoreError(f"Tool argument '{key}' is not an allowed value.")
    try:
        encoded_arguments = json.dumps(arguments, ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ConnectorStoreError("Tool arguments must be finite JSON-compatible values.") from exc
    if len(encoded_arguments.encode("utf-8")) > 65536:
        raise ConnectorStoreError("Tool arguments exceed the 64 KB limit.")


def _audit(owner_id: str, connector_id: str, tool_name: str, method: str,
           outcome: str, details: dict) -> None:
    with _db() as db:
        db.execute(
            """INSERT INTO astra_connector_audit
            (id,owner_id,connector_id,tool_name,method,outcome,occurred_at,details_json)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s)""",
            (uuid.uuid4(), owner_id, uuid.UUID(connector_id), tool_name, method,
             outcome, _now(), Jsonb(details)),
        )


async def invoke_tool(connector_id: str, tool_name: str, arguments: dict,
                      approval_token: str | None = None, *, owner_id: str) -> dict:
    owner_id = _owner(owner_id)
    connector = _connector(connector_id, owner_id=owner_id, include_secret=True)
    if not connector:
        raise ConnectorStoreError("Connector not found.")
    if not connector["enabled"]:
        raise ConnectorStoreError("Connector is disabled.")
    with _db() as db:
        tool = db.execute(
            "SELECT * FROM astra_connector_tools WHERE connector_id=%s AND owner_id=%s AND name=%s",
            (uuid.UUID(connector_id), owner_id, tool_name),
        ).fetchone()
    if not tool:
        raise ConnectorStoreError("Connector tool not found.")
    schema = tool["input_schema_json"]
    _validate_arguments(schema, arguments)
    method = tool["method"]
    target = f"connector:{connector_id}:{tool_name}"
    action_parameters = {"method": method, "path": tool["path"], "arguments": arguments}
    scope = (f"connector:{connector_id}",)
    if not bool(tool["read_only"]):
        if not approval_token:
            raise ConnectorStoreError(
                "This connector action changes external data. Create and approve an ASTRA approval request first."
            )
        try:
            consume_token(
                raw_token=approval_token, action_type="external.account.modify",
                target=target, parameters=action_parameters, scope=scope,
                estimated_cost=0.0, owner_id=owner_id,
            )
        except ApprovalStoreError as exc:
            raise ConnectorStoreError(str(exc)) from exc

    host = urlsplit(connector["base_url"]).hostname
    _assert_public_destination(host)
    path = tool["path"]
    for key in re.findall(r"\{([a-zA-Z][a-zA-Z0-9_-]{0,63})\}", path):
        from urllib.parse import quote
        path = path.replace("{" + key + "}", quote(str(arguments[key]), safe=""))
    base = connector["base_url"].rstrip("/")
    url = base + path
    path_keys = set(re.findall(r"\{([a-zA-Z][a-zA-Z0-9_-]{0,63})\}", tool["path"]))
    remaining_arguments = {key: value for key, value in arguments.items() if key not in path_keys}
    headers = {"Accept": "application/json"}
    secret = connector.get("secret")
    if connector["auth_type"] == "bearer":
        headers["Authorization"] = "Bearer " + secret
    elif connector["auth_type"] == "api_key":
        headers[connector["auth_header"]] = secret
    params = remaining_arguments if method == "GET" else None
    body = remaining_arguments if method != "GET" else None
    try:
        async with httpx.AsyncClient(timeout=20, follow_redirects=False, trust_env=False) as client:
            async with client.stream(method, url, headers=headers, params=params, json=body) as response:
                status_code = response.status_code
                if 300 <= status_code < 400:
                    raise ConnectorStoreError("Connector redirects are blocked for security.")
                if status_code >= 400:
                    _audit(owner_id, connector_id, tool_name, method, "HTTP_ERROR", {"status": status_code})
                    raise ConnectorStoreError(f"Connector request failed with HTTP {status_code}.")
                content = bytearray()
                async for chunk in response.aiter_bytes():
                    content.extend(chunk)
                    if len(content) > 1_000_000:
                        raise ConnectorStoreError("Connector response exceeded the 1 MB limit.")
                response_type = response.headers.get("content-type", "")
        try:
            payload = json.loads(bytes(content)) if "json" in response_type.lower() else bytes(content).decode("utf-8", errors="replace")[:64000]
        except (ValueError, UnicodeDecodeError):
            payload = bytes(content).decode("utf-8", errors="replace")[:64000]
        _audit(owner_id, connector_id, tool_name, method, "SUCCESS", {"status": status_code})
        return {"connector_id": connector_id, "tool": tool_name,
                "status_code": status_code, "result": payload}
    except (httpx.HTTPError, OSError) as exc:
        _audit(owner_id, connector_id, tool_name, method, "NETWORK_ERROR", {})
        raise ConnectorStoreError("Connector request failed. Check its public HTTPS endpoint and availability.") from exc


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConnectorCreate(StrictModel):
    name: str = Field(min_length=2, max_length=64)
    base_url: str = Field(min_length=10, max_length=2048)
    auth_type: str = Field(default="none", pattern="^(none|bearer|api_key)$")
    secret: str | None = Field(default=None, max_length=8192)
    auth_header: str = Field(default="X-API-Key", min_length=1, max_length=64)


class ConnectorEnabled(StrictModel):
    enabled: bool


class ToolCreate(StrictModel):
    name: str = Field(min_length=2, max_length=64)
    description: str = Field(min_length=1, max_length=1000)
    method: str = Field(pattern="^(?i:get|post|put|patch|delete)$")
    path: str = Field(min_length=1, max_length=1024)
    input_schema: dict
    read_only: bool = False


class ToolInvoke(StrictModel):
    arguments: dict = Field(default_factory=dict)
    approval_token: str | None = Field(default=None, min_length=20, max_length=256)


@router.get("")
def get_connectors(request: Request):
    return {"items": list_connectors(owner_id=request.state.astra_user["id"])}


@router.post("", status_code=201)
def add_connector(request: ConnectorCreate, http_request: Request):
    try:
        return create_connector(**request.model_dump(), owner_id=http_request.state.astra_user["id"])
    except ConnectorStoreError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.patch("/{connector_id}")
def update_connector(connector_id: str, request: ConnectorEnabled, http_request: Request):
    if not set_connector_enabled(connector_id, request.enabled, owner_id=http_request.state.astra_user["id"]):
        raise HTTPException(status_code=404, detail="Connector not found.")
    return {"id": connector_id, "enabled": request.enabled}


@router.delete("/{connector_id}")
def remove_connector(connector_id: str, request: Request):
    if not delete_connector(connector_id, owner_id=request.state.astra_user["id"]):
        raise HTTPException(status_code=404, detail="Connector not found.")
    return {"deleted": True, "id": connector_id}


@router.get("/catalog")
def get_tool_catalog(request: Request):
    """Return safe model-facing function definitions; never includes connector secrets."""
    owner_id = request.state.astra_user["id"]
    catalog = []
    for connector in list_connectors(owner_id=owner_id):
        if not connector["enabled"]:
            continue
        for tool in list_tools(connector["id"], owner_id=owner_id):
            catalog.append({
                "type": "function",
                "function": {
                    "name": f"{connector['name']}__{tool['name']}",
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                },
                "connector_id": connector["id"],
                "tool_name": tool["name"],
                "method": tool["method"],
                "path": tool["path"],
                "approval_required": tool["approval_required"],
            })
    return {"items": catalog, "count": len(catalog)}


@router.get("/{connector_id}/tools")
def get_tools(connector_id: str, request: Request):
    owner_id = request.state.astra_user["id"]
    if not _connector(connector_id, owner_id=owner_id):
        raise HTTPException(status_code=404, detail="Connector not found.")
    return {"items": list_tools(connector_id, owner_id=owner_id)}


@router.post("/{connector_id}/tools", status_code=201)
def add_tool(connector_id: str, request: ToolCreate, http_request: Request):
    try:
        return create_tool(connector_id, **request.model_dump(), owner_id=http_request.state.astra_user["id"])
    except ConnectorStoreError as exc:
        code = 404 if "not found" in str(exc).lower() else 422
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@router.post("/{connector_id}/tools/{tool_name}/invoke")
async def run_tool(connector_id: str, tool_name: str, request: ToolInvoke, http_request: Request):
    try:
        return await invoke_tool(
            connector_id, tool_name, request.arguments, request.approval_token,
            owner_id=http_request.state.astra_user["id"],
        )
    except ConnectorStoreError as exc:
        message = str(exc)
        code = 404 if "not found" in message.lower() else 403 if "approval" in message.lower() or "token" in message.lower() else 422
        raise HTTPException(status_code=code, detail=message) from exc
