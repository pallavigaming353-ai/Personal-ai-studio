import httpx

from .config import get_settings


class OllamaError(RuntimeError):
    pass


async def list_models() -> dict:
    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(
                f"{settings.ollama_base_url.rstrip('/')}/api/tags"
            )
            response.raise_for_status()
            return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise OllamaError(
            "Cannot reach Ollama. Start Ollama and confirm the configured local endpoint."
        ) from exc


async def chat(messages: list[dict[str, str]], model: str | None = None) -> str:
    settings = get_settings()
    payload = {
        "model": model or settings.ollama_model,
        "messages": messages,
        "stream": False,
        "options": {
            "num_predict": settings.model_max_output_tokens,
            "temperature": settings.model_temperature,
            "top_p": settings.model_top_p,
            "repeat_penalty": settings.model_repeat_penalty,
        },
    }
    try:
        async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
            response = await client.post(
                f"{settings.ollama_base_url.rstrip('/')}/api/chat",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            content = data["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Model returned an empty response")
            return content.strip()
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise OllamaError(
            "Model request failed. Check Ollama, the selected model and available memory."
        ) from exc
