"""Local-first runtime. ASTRA Native is the default and has no API dependency."""
import asyncio
import httpx
from time import perf_counter

from .runtime_monitor_store import record_event

from .config import get_settings
from .ollama import OllamaError, chat as ollama_chat, list_models as ollama_list_models
from .native_model import NativeModelUnavailable, generate_local, inspect_native_checkpoint


def _native_prompt(messages: list[dict[str, str]]) -> str:
    parts = []
    for message in messages:
        role = message.get("role", "user").strip().lower()
        content = message.get("content", "")
        parts.append(f"<|{role}|>\n{content}\n")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


async def list_models() -> dict:
    settings = get_settings()
    provider = settings.model_provider.strip().lower()
    native_inspection = inspect_native_checkpoint(settings.native_model_dir)
    native_option = {
        "name": "ASTRA Native", "model": "astra-native",
        "ready": native_inspection["ready"],
        "status": native_inspection["status"],
        "detail": native_inspection["detail"],
    }
    if provider == "astra_native":
        return {
            "models": [native_option],
            "provider": "astra_native",
            "ready": native_inspection["ready"],
            "status": native_inspection["status"],
        }
    if provider == "ollama":
        data = await ollama_list_models()
        data["models"] = data.get("models", []) + [native_option]
        data["provider"] = "ollama"
        return data
    if provider == "openai_compatible":
        if not settings.compatible_api_key:
            raise OllamaError("Cloud model provider is selected but its API key is not configured.")
        return {
            "models": [
                {"name": settings.compatible_model, "model": settings.compatible_model},
                native_option,
            ],
            "provider": "openai_compatible",
            "ready": True,
        }
    raise OllamaError("Unsupported ASTRA model provider.")


async def _chat_impl(messages: list[dict[str, str]], model: str | None = None) -> str:
    settings = get_settings()
    provider = settings.model_provider.strip().lower()
    if model == "astra-native" or provider == "astra_native":
        if model not in (None, "astra-native"):
            raise OllamaError("Requested model does not match ASTRA Native.")
        try:
            prompt = _native_prompt(messages)
            return await asyncio.to_thread(
                generate_local, prompt, settings.native_model_dir,
                settings.model_max_output_tokens,
            )
        except NativeModelUnavailable as exc:
            raise OllamaError(str(exc)) from exc
        except (OSError, ValueError, RuntimeError) as exc:
            raise OllamaError("ASTRA Native inference failed. Check its local checkpoint and configuration.") from exc

    configured_model = (
        settings.ollama_model if provider == "ollama"
        else settings.compatible_model if provider == "openai_compatible"
        else None
    )
    if configured_model is None:
        raise OllamaError("Unsupported ASTRA model provider.")
    if model is not None and model != configured_model:
        raise OllamaError(
            "Requested model is not the configured model for this provider. "
            "Change the server-side model setting explicitly."
        )
    if provider == "ollama":
        return await ollama_chat(messages, configured_model)
    if not settings.compatible_api_key:
        raise OllamaError("Cloud model provider is selected but its API key is not configured.")

    endpoint = settings.compatible_api_base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": configured_model, "messages": messages,
        "temperature": settings.model_temperature, "top_p": settings.model_top_p,
        "stream": False, "max_tokens": settings.model_max_output_tokens,
    }
    try:
        async with httpx.AsyncClient(timeout=settings.request_timeout_seconds) as client:
            response = await client.post(
                endpoint,
                headers={"Authorization": f"Bearer {settings.compatible_api_key}",
                         "Content-Type": "application/json"},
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


async def chat(messages: list[dict[str, str]], model: str | None = None) -> str:
    """Run inference and record outcome/latency without storing prompts or answers."""
    settings = get_settings()
    started = perf_counter()
    effective_provider = "astra_native" if model == "astra-native" else settings.model_provider
    try:
        answer = await _chat_impl(messages, model)
    except Exception as exc:
        record_event(
            "failure", (perf_counter() - started) * 1000,
            effective_provider, f"{type(exc).__name__}: {exc}",
        )
        raise
    record_event("success", (perf_counter() - started) * 1000, effective_provider)
    return answer
