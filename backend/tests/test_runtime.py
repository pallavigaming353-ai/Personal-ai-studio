import asyncio
from types import SimpleNamespace

import pytest

from app import runtime


def test_cloud_provider_requires_api_key(monkeypatch):
    monkeypatch.setattr(
        runtime,
        "get_settings",
        lambda: SimpleNamespace(model_provider="openai_compatible", compatible_api_key=""),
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
        lambda: SimpleNamespace(model_provider="ollama"),
    )
    monkeypatch.setattr(runtime, "ollama_chat", fake_chat)
    result = asyncio.run(runtime.chat([{"role": "user", "content": "hello"}]))
    assert result == "local response"
