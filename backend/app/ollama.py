import httpx
from .config import get_settings
class OllamaError(RuntimeError):
    pass
async def list_models() -> dict:
    s = get_settings()
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(f"{s.ollama_base_url.rstrip('/')}/api/tags")
            r.raise_for_status()
            return r.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise OllamaError("Cannot reach Ollama. Start Ollama and confirm port 11434.") from exc
async def chat(messages: list[dict[str, str]], model: str | None = None) -> str:
    s = get_settings()
    payload = {"model": model or s.ollama_model, "messages": messages, "stream": False, "options": {"temperature": 0.6}}
    try:
        async with httpx.AsyncClient(timeout=s.request_timeout_seconds) as c:
            r = await c.post(f"{s.ollama_base_url.rstrip('/')}/api/chat", json=payload)
            r.raise_for_status()
            return r.json()["message"]["content"]
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise OllamaError("Model request failed. Check Ollama, selected model and available RAM.") from exc
