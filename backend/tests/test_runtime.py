import asyncio
import hashlib
import json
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



def _write_byte_checkpoint(directory):
    from app import native_model
    config = {
        "vocab_size": native_model.BYTE_VOCAB_SIZE,
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 1,
        "max_seq_len": 32,
        "dropout": 0.0,
        "n_kv_heads": 2,
    }
    weights = b"ASTRA test weights"
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "model.pt").write_bytes(weights)
    manifest = {
        "format_version": native_model.CHECKPOINT_FORMAT_VERSION,
        "architecture": config,
        "tokenizer": {"type": "byte", "vocab_size": native_model.BYTE_VOCAB_SIZE},
        "weights_sha256": hashlib.sha256(weights).hexdigest(),
    }
    (directory / "checkpoint_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_native_checkpoint_inspection_validates_integrity(tmp_path):
    pytest.importorskip("torch")
    from app import native_model
    _write_byte_checkpoint(tmp_path)
    result = native_model.inspect_native_checkpoint(tmp_path)
    assert result["ready"] is True
    assert result["status"] == "checkpoint_present"


def test_native_checkpoint_inspection_rejects_tampered_weights(tmp_path, monkeypatch):
    from app import native_model
    _write_byte_checkpoint(tmp_path)
    monkeypatch.setattr(native_model, "torch", object())
    (tmp_path / "model.pt").write_bytes(b"tampered")
    result = native_model.inspect_native_checkpoint(tmp_path)
    assert result["ready"] is False
    assert result["status"] == "checkpoint_invalid"
    assert "SHA-256" in result["detail"]


def test_native_checkpoint_inspection_reports_missing_runtime_dependency(tmp_path, monkeypatch):
    from app import native_model
    _write_byte_checkpoint(tmp_path)
    monkeypatch.setattr(native_model, "torch", None)
    result = native_model.inspect_native_checkpoint(tmp_path)
    assert result["ready"] is False
    assert result["status"] == "runtime_dependency_missing"


def test_native_checkpoint_inspection_validates_astra_bpe_artifact(tmp_path):
    pytest.importorskip("torch")
    import hashlib
    import json
    from app import native_model
    tokenizer = native_model.ASTRABPETokenizer.train(
        ["namaste ASTRA", "namaste ASTRA", "hello ASTRA"], vocab_size=300
    )
    tokenizer_path = tmp_path / "astra_bpe.json"
    tokenizer.save(tokenizer_path)
    config = {
        "vocab_size": tokenizer.vocab_size,
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 1,
        "max_seq_len": 32,
        "dropout": 0.0,
        "n_kv_heads": 2,
    }
    weights = b"ASTRA BPE checkpoint test"
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "model.pt").write_bytes(weights)
    manifest = {
        "format_version": native_model.CHECKPOINT_FORMAT_VERSION,
        "architecture": config,
        "tokenizer": {
            "type": "astra_bpe",
            "file": "astra_bpe.json",
            "sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
            "vocab_size": tokenizer.vocab_size,
        },
        "weights_sha256": hashlib.sha256(weights).hexdigest(),
    }
    (tmp_path / "checkpoint_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = native_model.inspect_native_checkpoint(tmp_path)
    assert result["ready"] is True
    assert result["status"] == "checkpoint_present"


def test_model_hub_lists_native_and_unconfigured_provider_choices(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "get_settings", lambda: SimpleNamespace(
        model_provider="astra_native",
        native_model_dir=str(tmp_path),
        compatible_api_key="",
        compatible_model="configured-cloud-model",
        ollama_model="qwen2.5:3b",
    ))
    result = asyncio.run(runtime.list_models())
    by_provider = {item["provider"]: item for item in result["models"]}
    assert result["provider"] == "astra_native"
    assert result["ready"] is False
    assert by_provider["astra_native"]["status"] == "checkpoint_missing"
    assert by_provider["openai_compatible"]["ready"] is False
    assert by_provider["openai_compatible"]["status"] == "provider_not_configured"
    assert by_provider["ollama"]["ready"] is False
    assert by_provider["ollama"]["status"] == "provider_not_selected"


def test_model_hub_marks_cloud_ready_only_after_live_endpoint_and_model_check(monkeypatch, tmp_path):
    class FakeResponse:
        status_code = 200
        def raise_for_status(self): return None
        def json(self): return {"data": [{"id": "free-model-id"}]}
    class FakeClient:
        def __init__(self, timeout): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return None
        async def get(self, url, headers):
            assert url == "https://provider.example/v1/models"
            assert headers["Authorization"] == "Bearer test-secret"
            return FakeResponse()
    monkeypatch.setattr(runtime.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(runtime, "get_settings", lambda: SimpleNamespace(
        model_provider="openai_compatible", native_model_dir=str(tmp_path),
        compatible_api_key="test-secret", compatible_api_base_url="https://provider.example/v1",
        compatible_model="free-model-id", request_timeout_seconds=10,
    ))
    result = asyncio.run(runtime.list_models())
    cloud = next(item for item in result["models"] if item["provider"] == "openai_compatible")
    assert cloud["model"] == "free-model-id"
    assert cloud["ready"] is True
    assert cloud["status"] == "ready"
    assert "test-secret" not in str(result)


def test_model_hub_rejects_cloud_when_configured_model_is_not_listed(monkeypatch, tmp_path):
    class FakeResponse:
        status_code = 200
        def raise_for_status(self): return None
        def json(self): return {"data": [{"id": "some-other-model"}]}
    class FakeClient:
        def __init__(self, timeout): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return None
        async def get(self, *args, **kwargs): return FakeResponse()
    monkeypatch.setattr(runtime.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(runtime, "get_settings", lambda: SimpleNamespace(
        model_provider="openai_compatible", native_model_dir=str(tmp_path),
        compatible_api_key="secret", compatible_api_base_url="https://provider.example/v1",
        compatible_model="missing-model", request_timeout_seconds=10,
    ))
    result = asyncio.run(runtime.list_models())
    cloud = next(item for item in result["models"] if item["provider"] == "openai_compatible")
    assert cloud["ready"] is False
    assert cloud["status"] == "model_not_available"


def test_model_hub_reports_ollama_missing_configured_model(monkeypatch, tmp_path):
    async def fake_list_models():
        return {"models": [{"name": "other-model:latest"}]}
    monkeypatch.setattr(runtime, "ollama_list_models", fake_list_models)
    monkeypatch.setattr(runtime, "get_settings", lambda: SimpleNamespace(
        model_provider="ollama",
        native_model_dir=str(tmp_path),
        ollama_model="qwen2.5:3b",
        compatible_api_key="",
        compatible_model="cloud-model",
    ))
    result = asyncio.run(runtime.list_models())
    ollama = next(item for item in result["models"] if item["provider"] == "ollama")
    assert ollama["ready"] is False
    assert ollama["status"] == "model_not_installed"



def test_native_model_directory_can_be_configured_by_environment(monkeypatch, tmp_path):
    from app.config import Settings
    monkeypatch.setenv("ASTRA_NATIVE_MODEL_DIR", str(tmp_path / "native-checkpoint"))
    settings = Settings(_env_file=None)
    assert settings.native_model_dir == str(tmp_path / "native-checkpoint")


def test_live_provider_probe_reports_missing_compatible_credentials(monkeypatch):
    monkeypatch.setattr(runtime, "get_settings", lambda: SimpleNamespace(
        compatible_api_key="", compatible_model="free-test-model",
    ))
    result = asyncio.run(runtime.test_provider("openai_compatible"))
    assert result["ok"] is False
    assert result["status"] == "credentials_missing"
    assert "COMPATIBLE_API_KEY" in result["detail"]


def test_live_provider_probe_reports_missing_native_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "get_settings", lambda: SimpleNamespace(
        native_model_dir=str(tmp_path),
    ))
    result = asyncio.run(runtime.test_provider("astra_native"))
    assert result["ok"] is False
    assert result["trained"] is False
    assert result["status"] == "checkpoint_missing"


def test_live_provider_probe_executes_ollama_inference(monkeypatch):
    async def fake_chat(messages, model=None):
        assert messages[0]["content"] == "Reply with exactly: ASTRA_PROVIDER_OK"
        assert model == "qwen2.5:3b"
        return "ASTRA_PROVIDER_OK"
    monkeypatch.setattr(runtime, "get_settings", lambda: SimpleNamespace(
        ollama_model="qwen2.5:3b",
    ))
    monkeypatch.setattr(runtime, "ollama_chat", fake_chat)
    result = asyncio.run(runtime.test_provider("ollama"))
    assert result["ok"] is True
    assert result["status"] == "passed"
    assert result["response_preview"] == "ASTRA_PROVIDER_OK"
