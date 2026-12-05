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



def test_cloud_gateway_maps_auth_rate_limit_and_server_errors_safely(monkeypatch):
    class FakeResponse:
        def __init__(self, status):
            self.status_code = status

        def raise_for_status(self):
            import httpx
            request = httpx.Request("POST", "https://provider.example/v1/chat/completions")
            response = httpx.Response(self.status_code, request=request)
            response.raise_for_status()

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    class FakeClient:
        status = 500
        def __init__(self, timeout): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return None
        async def post(self, *args, **kwargs): return FakeResponse(self.status)

    monkeypatch.setattr(runtime, "get_settings", lambda: SimpleNamespace(
        model_provider="openai_compatible", compatible_api_key="secret",
        compatible_model="test-model", compatible_api_base_url="https://provider.example/v1",
        request_timeout_seconds=5, model_temperature=0.2, model_top_p=0.9,
        model_max_output_tokens=512,
    ))
    monkeypatch.setattr(runtime.httpx, "AsyncClient", FakeClient)
    for status, expected in [(401, "authentication failed"), (429, "rate limit"), (503, "request failed")]:
        FakeClient.status = status
        with pytest.raises(runtime.OllamaError, match=expected):
            asyncio.run(runtime.chat([{"role": "user", "content": "hello"}]))


def test_cloud_gateway_rejects_malformed_response_without_leaking_provider_body(monkeypatch):
    class FakeResponse:
        status_code = 200
        def raise_for_status(self): return None
        def json(self): return {"unexpected": "private provider detail"}
    class FakeClient:
        def __init__(self, timeout): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return None
        async def post(self, *args, **kwargs): return FakeResponse()
    monkeypatch.setattr(runtime, "get_settings", lambda: SimpleNamespace(
        model_provider="openai_compatible", compatible_api_key="secret",
        compatible_model="test-model", compatible_api_base_url="https://provider.example/v1",
        request_timeout_seconds=5, model_temperature=0.2, model_top_p=0.9,
        model_max_output_tokens=512,
    ))
    monkeypatch.setattr(runtime.httpx, "AsyncClient", FakeClient)
    with pytest.raises(runtime.OllamaError, match="Cloud model request failed") as error:
        asyncio.run(runtime.chat([{"role": "user", "content": "hello"}]))
    assert "private provider detail" not in str(error.value)


def test_settings_reject_invalid_provider_url_and_timeout():
    from pydantic import ValidationError
    from app.config import Settings
    with pytest.raises(ValidationError):
        Settings(model_provider="mystery")
    with pytest.raises(ValidationError):
        Settings(compatible_api_base_url="file:///tmp/key")
    with pytest.raises(ValidationError):
        Settings(request_timeout_seconds=0)


def test_astra_native_runtime_uses_local_checkpoint_without_external_provider(monkeypatch):
    captured = {}
    def fake_generate(prompt, model_dir, max_new_tokens):
        captured.update(prompt=prompt, model_dir=model_dir, max_new_tokens=max_new_tokens)
        return "native response"
    monkeypatch.setattr(runtime, "get_settings", lambda: SimpleNamespace(
        model_provider="astra_native", native_model_dir="/local/astra",
        model_max_output_tokens=321,
    ))
    monkeypatch.setattr(runtime, "generate_local", fake_generate)
    result = asyncio.run(runtime.chat([
        {"role": "system", "content": "You are ASTRA."},
        {"role": "user", "content": "नमस्ते"},
    ]))
    assert result == "native response"
    assert "<|user|>\nनमस्ते" in captured["prompt"]
    assert captured["model_dir"] == "/local/astra"
    assert captured["max_new_tokens"] == 321


def test_astra_native_rejects_other_model_override(monkeypatch):
    monkeypatch.setattr(runtime, "get_settings", lambda: SimpleNamespace(
        model_provider="astra_native", native_model_dir="/local/astra",
        model_max_output_tokens=128,
    ))
    with pytest.raises(runtime.OllamaError, match="does not match ASTRA Native"):
        asyncio.run(runtime.chat([{"role": "user", "content": "hello"}], model="qwen2.5:3b"))


def test_astra_native_status_reports_missing_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "get_settings", lambda: SimpleNamespace(
        model_provider="astra_native", native_model_dir=str(tmp_path),
    ))
    result = asyncio.run(runtime.list_models())
    assert result["ready"] is False
    assert result["status"] == "checkpoint_missing"
    assert result["models"][0]["status"] == "checkpoint_missing"


def test_astra_native_status_reports_incomplete_checkpoint(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.pt").write_bytes(b"weights")
    monkeypatch.setattr(runtime, "get_settings", lambda: SimpleNamespace(
        model_provider="astra_native", native_model_dir=str(tmp_path),
    ))
    result = asyncio.run(runtime.list_models())
    assert result["ready"] is False
    assert result["status"] == "checkpoint_incomplete"
