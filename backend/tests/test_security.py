import asyncio
from types import SimpleNamespace

from fastapi import Request
from fastapi.responses import PlainTextResponse

from app import main
from app.config import Settings


def make_request(path="/api/models", method="GET", client=("203.0.113.10", 12345), headers=None):
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "https",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": headers or [],
            "client": client,
            "server": ("astra.example", 443),
        }
    )


async def next_ok(_request):
    return PlainTextResponse("ok")


def test_remote_api_fails_closed_when_access_key_is_missing(monkeypatch):
    monkeypatch.setattr(main, "settings", SimpleNamespace(astra_access_key=""))
    response = asyncio.run(main.protect_remote_api(make_request(), next_ok))
    assert response.status_code == 503
    assert "ASTRA_ACCESS_KEY" in response.body.decode()


def test_remote_api_rejects_incorrect_access_key(monkeypatch):
    monkeypatch.setattr(main, "settings", SimpleNamespace(astra_access_key="correct-secret"))
    response = asyncio.run(main.protect_remote_api(make_request(headers=[(b"x-astra-key", b"wrong")]), next_ok))
    assert response.status_code == 401


def test_remote_api_accepts_correct_access_key(monkeypatch):
    monkeypatch.setattr(main, "settings", SimpleNamespace(astra_access_key="correct-secret"))
    response = asyncio.run(main.protect_remote_api(make_request(headers=[(b"x-astra-key", b"correct-secret")]), next_ok))
    assert response.status_code == 200


def test_loopback_api_can_run_without_access_key(monkeypatch):
    monkeypatch.setattr(main, "settings", SimpleNamespace(astra_access_key=""))
    response = asyncio.run(main.protect_remote_api(make_request(client=("127.0.0.1", 8000)), next_ok))
    assert response.status_code == 200


def test_health_and_preflight_do_not_require_api_key(monkeypatch):
    monkeypatch.setattr(main, "settings", SimpleNamespace(astra_access_key=""))
    health = asyncio.run(main.protect_remote_api(make_request(path="/health"), next_ok))
    preflight = asyncio.run(main.protect_remote_api(make_request(method="OPTIONS"), next_ok))
    assert health.status_code == 200
    assert preflight.status_code == 200


def test_cors_origins_are_exact_and_comma_separated():
    settings = Settings(cors_allowed_origins="https://app.example, https://preview.example/")
    assert settings.cors_allowed_origins_list == [
        "https://app.example",
        "https://preview.example",
    ]


def test_api_routes_are_not_duplicated():
    seen = set()
    for route in main.app.routes:
        methods = getattr(route, "methods", None) or set()
        for method in methods:
            key = (method, route.path)
            assert key not in seen, f"Duplicate route: {method} {route.path}"
            seen.add(key)
