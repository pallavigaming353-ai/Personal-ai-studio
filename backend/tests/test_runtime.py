import asyncio
from types import SimpleNamespace

import pytest

from app import runtime


def test_cloud_provider_requires_api_key(monkeypatch):
    monkeypatch.setattr(
        runtime,
        "get_settings",
        lambda: SimpleNamespace(model_provider="openai_compatible", compatible_api_key="", compatible_model="test-model"),
    )
    with pytest.raises(runtime.OllamaError, match="API key is not configured"):
        asyncio.run(runtime.chat([{"role": "user", "content": "hello"}]))


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setattr(
        runtime,
        "get_settings",
        lambda: SimpleNamespace(model_provider="unknown"),
    )
    with pytest.raises(runtime.OllamaError, match="Unsupported ASTRA model provider"):
        asyncio.run(runtime.chat([{"role": "user", "content": "hello"}]))


def test_local_provider_delegates_to_ollama(monkeypatch):
    async def fake_chat(messages, model=None):
        return "local response"

    monkeypatch.setattr(
        runtime,
        "get_settings",
        lambda: SimpleNamespace(model_provider="ollama", ollama_model="qwen2.5:3b"),
    )
    monkeypatch.setattr(runtime, "ollama_chat", fake_chat)
    result = asyncio.run(runtime.chat([{"role": "user", "content": "hello"}]))
    assert result == "local response"



def test_openai_compatible_provider_uses_explicit_endpoint_without_fallback(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "remote response"}}]}

    class FakeClient:
        def __init__(self, timeout):
            captured["timeout"] = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, headers, json):
            captured.update(url=url, headers=headers, payload=json)
            return FakeResponse()

    monkeypatch.setattr(
        runtime,
        "get_settings",
        lambda: SimpleNamespace(
            model_provider="openai_compatible",
            compatible_api_key="test-secret",
            ollama_model="qwen2.5:3b",
            compatible_api_base_url="https://provider.example/v1/",
            compatible_model="test-model",
            request_timeout_seconds=12,
            model_temperature=0.2,
            model_top_p=0.8,
            model_max_output_tokens=1536,
        ),
    )
    monkeypatch.setattr(runtime.httpx, "AsyncClient", FakeClient)

    result = asyncio.run(runtime.chat([{"role": "user", "content": "hello"}]))

    assert result == "remote response"
    assert captured["url"] == "https://provider.example/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-secret"
    assert captured["payload"]["model"] == "test-model"
    assert captured["payload"]["stream"] is False
    assert captured["payload"]["max_tokens"] == 1536



def test_runtime_rejects_unconfigured_model_override_without_provider_call(monkeypatch):
    called = {"value": False}

    async def fake_chat(messages, model=None):
        called["value"] = True
        return "should not run"

    monkeypatch.setattr(
        runtime,
        "get_settings",
        lambda: SimpleNamespace(
            model_provider="ollama",
            ollama_model="qwen2.5:3b",
        ),
    )
    monkeypatch.setattr(runtime, "ollama_chat", fake_chat)

    with pytest.raises(runtime.OllamaError, match="not the configured model"):
        asyncio.run(runtime.chat([{"role": "user", "content": "hello"}], model="unapproved-model"))

    assert called["value"] is False
