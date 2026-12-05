"""Provider-independent model runtime for ASTRA.

Cloud providers use the OpenAI-compatible Chat Completions contract.
No automatic provider fallback is performed: this prevents unexpected
provider usage or charges.
"""
import httpx

from .config import get_settings
from .ollama import OllamaError, chat as ollama_chat, list_models as ollama_list_models


async def list_models() -> dict:
    settings = get_settings()
    provider = settings.model_provider.strip().lower()
    if provider == "ollama":
        return await ollama_list_models()
    if provider == "openai_compatible":
        if not settings.compatible_api_key:
            raise OllamaError(
                "Cloud model provider is selected but its API key is not configured."
            )
        return {
            "models": [{"name": settings.compatible_model, "model": settings.compatible_model}],
            "provider": "openai_compatible",
        }
    raise OllamaError("Unsupported ASTRA model provider. Use ollama or openai_compatible.")


async def chat(messages: list[dict[str, str]], model: str | None = None) -> str:
    settings = get_settings()
    provider = settings.model_provider.strip().lower()
    configured_model = (
        settings.ollama_model if provider == "ollama"
        else settings.compatible_model if provider == "openai_compatible"
        else None
    )
    if configured_model is None:
        raise OllamaError("Unsupported ASTRA model provider. Use ollama or openai_compatible.")
    if model is not None and model != configured_model:
        raise OllamaError(
            "Requested model is not the configured model for this provider. "
            "Change the server-side model setting explicitly to avoid unintended provider usage."
        )
    if provider == "ollama":
        return await ollama_chat(messages, configured_model)
    if provider != "openai_compatible":
        raise OllamaError("Unsupported ASTRA model provider. Use ollama or openai_compatible.")
    if not settings.compatible_api_key:
        raise OllamaError(
            "Cloud model provider is selected but its API key is not configured."
        )

    endpoint = settings.compatible_api_base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": configured_model,
        "messages": messages,
        "temperature": settings.model_temperature,
        "top_p": settings.model_top_p,
        "stream": False,
        "max_tokens": settings.model_max_output_tokens,
    }
    try:
        async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
            response = await client.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {settings.compatible_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if response.status_code == 401:
                raise OllamaError("Cloud model authentication failed. Check the provider API key.")
            if response.status_code == 429:
                raise OllamaError("Cloud model rate limit reached. Wait and try again.")
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Model returned an empty response")
            return content.strip()
    except OllamaError:
        raise
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise OllamaError(
            "Cloud model request failed. Check provider availability, model ID and API configuration."
        ) from exc
