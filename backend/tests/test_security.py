import asyncio
import hashlib
from types import SimpleNamespace
from fastapi import Request
from fastapi.responses import PlainTextResponse
from app import main

def make_request(path="/api/models",method="GET",client=("203.0.113.10",12345),headers=None):
    return Request({"type":"http","asgi":{"version":"3.0"},"http_version":"1.1","method":method,
        "scheme":"https","path":path,"raw_path":path.encode(),"query_string":b"",
        "headers":headers or [],"client":client,"server":("astra.example",443)})
async def next_ok(_request): return PlainTextResponse("ok")

def test_remote_api_requires_authenticated_session(monkeypatch):
    monkeypatch.setattr(main.auth_store,"auth_is_configured",lambda:True)
    monkeypatch.setattr(main.auth_store,"get_session",lambda token:None)
    response=asyncio.run(main.protect_remote_api(make_request(),next_ok))
    assert response.status_code==401

def test_valid_session_can_access_model_api(monkeypatch):
    monkeypatch.setattr(main.auth_store,"auth_is_configured",lambda:True)
    session={"user_id":"owner-1","email":"owner@example.com","csrf_hash":hashlib.sha256(b"csrf").hexdigest()}
    monkeypatch.setattr(main.auth_store,"get_session",lambda token:session)
    request=make_request(headers=[(b"cookie",b"astra_session=session-token")])
    response=asyncio.run(main.protect_remote_api(request,next_ok))
    assert response.status_code==200
    assert request.state.astra_user["id"]=="owner-1"

def test_mutating_api_requires_csrf_token(monkeypatch):
    monkeypatch.setattr(main.auth_store,"auth_is_configured",lambda:True)
    monkeypatch.setattr(main.auth_store,"get_session",lambda token:{"user_id":"owner-1","email":"owner@example.com","csrf_hash":hashlib.sha256(b"csrf").hexdigest()})
    request=make_request(path="/api/projects",method="POST",headers=[(b"cookie",b"astra_session=s; astra_csrf=csrf")])
    response=asyncio.run(main.protect_remote_api(request,next_ok))
    assert response.status_code==403

def test_mutating_api_accepts_matching_csrf_token(monkeypatch):
    monkeypatch.setattr(main.auth_store,"auth_is_configured",lambda:True)
    session={"user_id":"owner-1","email":"owner@example.com","csrf_hash":hashlib.sha256(b"csrf").hexdigest()}
    monkeypatch.setattr(main.auth_store,"get_session",lambda token:session)
    request=make_request(path="/api/projects",method="POST",headers=[(b"cookie",b"astra_session=s; astra_csrf=csrf"),(b"x-astra-csrf",b"csrf")])
    response=asyncio.run(main.protect_remote_api(request,next_ok))
    assert response.status_code==200

def test_local_development_remains_available_without_bootstrap_credentials(monkeypatch):
    monkeypatch.setattr(main.auth_store,"auth_is_configured",lambda:False)
    response=asyncio.run(main.protect_remote_api(make_request(client=("127.0.0.1",8000)),next_ok))
    assert response.status_code==200

def test_remote_api_fails_closed_without_bootstrap_credentials(monkeypatch):
    monkeypatch.setattr(main.auth_store,"auth_is_configured",lambda:False)
    response=asyncio.run(main.protect_remote_api(make_request(),next_ok))
    assert response.status_code==503

def test_health_and_auth_routes_remain_public(monkeypatch):
    monkeypatch.setattr(main.auth_store,"auth_is_configured",lambda:True)
    health=asyncio.run(main.protect_remote_api(make_request(path="/health"),next_ok))
    login=asyncio.run(main.protect_remote_api(make_request(path="/api/auth/login",method="POST"),next_ok))
    assert health.status_code==200 and login.status_code==200
