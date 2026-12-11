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


async def _probe_compatible_provider(settings) -> dict:
    """Verify the configured OpenAI-compatible endpoint, credentials and model ID."""
    base_url = settings.compatible_api_base_url.rstrip("/")
    timeout = min(float(getattr(settings, "request_timeout_seconds", 15)), 12.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(
                base_url + "/models",
                headers={"Authorization": f"Bearer {settings.compatible_api_key}"},
            )
        if response.status_code in (401, 403):
            return {"ready": False, "status": "authentication_failed",
                    "detail": "Provider rejected the configured API key. Check the key and its permissions."}
        if response.status_code == 429:
            return {"ready": False, "status": "rate_limited",
                    "detail": "Provider rate limit reached during readiness check. Retry later."}
        response.raise_for_status()
        payload = response.json()
        entries = payload.get("data", []) if isinstance(payload, dict) else []
        available = {
            str(item.get("id") or item.get("name") or "")
            for item in entries if isinstance(item, dict)
        }
        model = settings.compatible_model
        if available and model not in available:
            return {"ready": False, "status": "model_not_available",
                    "detail": "Provider is reachable, but the configured model ID was not returned by its models endpoint."}
        if not available:
            return {"ready": False, "status": "model_list_unavailable",
                    "detail": "Provider responded but did not return a compatible model list; readiness cannot be confirmed."}
        return {"ready": True, "status": "ready",
                "detail": "Provider endpoint, API key and configured model were verified."}
    except httpx.HTTPStatusError:
        return {"ready": False, "status": "provider_unavailable",
                "detail": "Provider models endpoint returned an unsuccessful HTTP status."}
    except (httpx.HTTPError, ValueError, TypeError):
        return {"ready": False, "status": "provider_unreachable",
                "detail": "Could not reach or validate the OpenAI-compatible models endpoint."}


async def list_models() -> dict:
    """Return the active model plus explicit, non-selectable provider alternatives.

    A model is selectable only when it is the server-configured provider/model.
    This endpoint never exposes credentials and never claims an unconfigured
    provider is ready.
    """
    settings = get_settings()
    provider = settings.model_provider.strip().lower()
    native_inspection = inspect_native_checkpoint(settings.native_model_dir)
    native_option = {
        "name": "ASTRA Native",
        "model": "astra-native",
        "provider": "astra_native",
        "ready": native_inspection["ready"],
        "status": native_inspection["status"],
        "detail": native_inspection["detail"],
    }
    models = [native_option]
    compatible_key_present = bool(getattr(settings, "compatible_api_key", ""))
    compatible_model = getattr(settings, "compatible_model", "configured cloud model")
    if provider == "openai_compatible" and compatible_key_present:
        compatible_status = await _probe_compatible_provider(settings)
        models.insert(0, {
            "name": compatible_model,
            "model": compatible_model,
            "provider": "openai_compatible",
            **compatible_status,
        })
    else:
        models.append({
            "name": "OpenAI-compatible provider",
            "model": "openai-compatible",
            "provider": "openai_compatible",
            "ready": False,
            "status": "provider_not_configured" if not compatible_key_present else "provider_not_selected",
            "detail": (
                "Configure a server-side API key and set MODEL_PROVIDER=openai_compatible."
                if not compatible_key_present
                else "A server-side API key exists, but MODEL_PROVIDER is not set to openai_compatible."
            ),
        })

    if provider == "ollama":
        configured_ollama_model = getattr(settings, "ollama_model", "qwen2.5:3b")
        try:
            data = await ollama_list_models()
            installed = data.get("models", []) if isinstance(data, dict) else []
            installed_names = {
                str(item.get("model") or item.get("name") or "")
                for item in installed if isinstance(item, dict)
            }
            is_installed = configured_ollama_model in installed_names
            models.insert(0, {
                "name": configured_ollama_model,
                "model": configured_ollama_model,
                "provider": "ollama",
                "ready": is_installed,
                "status": "configured" if is_installed else "model_not_installed",
                "detail": (
                    "Configured Ollama model is installed."
                    if is_installed
                    else "Ollama is reachable, but the configured model is not installed. Pull it in the Ollama runtime first."
                ),
            })
        except OllamaError as exc:
            models.insert(0, {
                "name": configured_ollama_model,
                "model": configured_ollama_model,
                "provider": "ollama",
                "ready": False,
                "status": "runtime_unavailable",
                "detail": str(exc),
            })
    else:
        models.append({
            "name": "Ollama local runtime",
            "model": "ollama",
            "provider": "ollama",
            "ready": False,
            "status": "provider_not_selected",
            "detail": "Set MODEL_PROVIDER=ollama and configure OLLAMA_BASE_URL to a reachable private runtime.",
        })

    active_model = next(
        (item for item in models if item.get("provider") == provider and item.get("ready") is True),
        None,
    )
    if provider == "astra_native":
        active_ready = bool(native_inspection["ready"])
        active_status = native_inspection["status"]
    elif provider in {"ollama", "openai_compatible"}:
        active_ready = bool(active_model)
        active_status = active_model.get("status", "not_ready") if active_model else "not_ready"
    else:
        active_ready = False
        active_status = "unsupported_provider"
    return {
        "models": models,
        "provider": provider,
        "ready": active_ready,
        "status": active_status,
        "active_model": active_model.get("model") if active_model else None,
    }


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


async def test_provider(provider: str) -> dict:
    """Run a small real inference probe against one explicitly requested provider."""
    settings = get_settings()
    started = perf_counter()
    prompt = "Reply with exactly: ASTRA_PROVIDER_OK"
    try:
        if provider == "astra_native":
            inspection = inspect_native_checkpoint(settings.native_model_dir)
            if not inspection.get("ready"):
                return {"ok": False, "provider": provider, "model": "astra-native",
                        "status": inspection.get("status", "unavailable"),
                        "detail": inspection.get("detail", "A validated native checkpoint is required."),
                        "trained": False}
            answer = await asyncio.to_thread(
                generate_local, prompt, settings.native_model_dir, 32
            )
            model_name = "astra-native"
        elif provider == "ollama":
            model_name = settings.ollama_model
            answer = await ollama_chat([{"role": "user", "content": prompt}], model_name)
        elif provider == "openai_compatible":
            model_name = settings.compatible_model
            if not settings.compatible_api_key:
                return {"ok": False, "provider": provider, "model": model_name,
                        "status": "credentials_missing",
                        "detail": "Add COMPATIBLE_API_KEY to the preview service environment.",
                        "trained": None}
            endpoint = settings.compatible_api_base_url.rstrip("/") + "/chat/completions"
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "stream": False,
                "max_tokens": 32,
            }
            timeout = min(float(settings.request_timeout_seconds), 20.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    endpoint,
                    headers={"Authorization": f"Bearer {settings.compatible_api_key}",
                             "Content-Type": "application/json"},
                    json=payload,
                )
                if response.status_code in (401, 403):
                    return {"ok": False, "provider": provider, "model": model_name,
                            "status": "authentication_failed",
                            "detail": "Provider rejected the configured API key or its permissions.",
                            "trained": None}
                if response.status_code == 429:
                    return {"ok": False, "provider": provider, "model": model_name,
                            "status": "rate_limited",
                            "detail": "Provider rate limit reached. Retry later.",
                            "trained": None}
                response.raise_for_status()
                data = response.json()
                answer = data["choices"][0]["message"]["content"]
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("Empty model response")
        else:
            return {"ok": False, "provider": provider, "status": "unsupported_provider",
                    "detail": "Unknown provider."}
        return {"ok": bool(answer.strip()), "provider": provider, "model": model_name,
                "status": "passed" if answer.strip() else "empty_response",
                "latency_ms": round((perf_counter() - started) * 1000),
                "response_preview": answer.strip()[:240],
                "detail": "Live inference request completed." if answer.strip() else "Provider returned an empty response.",
                "trained": True if provider == "astra_native" else None}
    except OllamaError as exc:
        return {"ok": False, "provider": provider,
                "model": getattr(settings, "ollama_model", None) if provider == "ollama" else getattr(settings, "compatible_model", None),
                "status": "inference_failed", "detail": str(exc)[:240],
                "latency_ms": round((perf_counter() - started) * 1000),
                "trained": False if provider == "astra_native" else None}
    except httpx.TimeoutException:
        return {"ok": False, "provider": provider, "model": model_name if "model_name" in locals() else None,
                "status": "timeout", "detail": "Provider did not respond before the test timeout.",
                "latency_ms": round((perf_counter() - started) * 1000), "trained": None}
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError, NativeModelUnavailable, RuntimeError):
        return {"ok": False, "provider": provider, "model": model_name if "model_name" in locals() else None,
                "status": "inference_failed",
                "detail": "Provider request failed or returned an invalid response. Check endpoint, model ID and configuration.",
                "latency_ms": round((perf_counter() - started) * 1000), "trained": None}
