import asyncio

import pytest

from app import ollama


class FakeResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"message": {"content": "  A precise answer.  "}}


class FakeAsyncClient:
    last_payload = None

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, json):
        FakeAsyncClient.last_payload = json
        return FakeResponse()


def test_chat_uses_configured_quality_parameters(monkeypatch):
    monkeypatch.setattr(ollama.httpx, "AsyncClient", FakeAsyncClient)
    answer = asyncio.run(
        ollama.chat([{"role": "user", "content": "Explain the issue."}])
    )

    assert answer == "A precise answer."
    assert FakeAsyncClient.last_payload["options"] == {
        "num_predict": ollama.get_settings().model_max_output_tokens,
        "temperature": ollama.get_settings().model_temperature,
        "top_p": ollama.get_settings().model_top_p,
        "repeat_penalty": ollama.get_settings().model_repeat_penalty,
    }


def test_chat_rejects_empty_model_response(monkeypatch):
    class EmptyResponse(FakeResponse):
        def json(self):
            return {"message": {"content": "  "}}

    class EmptyClient(FakeAsyncClient):
        async def post(self, url, json):
            return EmptyResponse()

    monkeypatch.setattr(ollama.httpx, "AsyncClient", EmptyClient)

    with pytest.raises(ollama.OllamaError):
        asyncio.run(ollama.chat([{"role": "user", "content": "Hello"}]))
