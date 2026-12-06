"""ASTRA Native runtime diagnostics and checkpoint health endpoint."""
from __future__ import annotations

import asyncio
from time import perf_counter

from fastapi import APIRouter, HTTPException

from .config import get_settings
from .native_model import generate_local, inspect_native_checkpoint
from .runtime import _native_prompt
from .runtime_monitor_store import record_event, snapshot


router = APIRouter(prefix="/api/native", tags=["native-monitoring"])


@router.get("/monitor")
def native_monitor():
    settings = get_settings()
    inspection = inspect_native_checkpoint(settings.native_model_dir)
    return {
        "provider": settings.model_provider,
        "checkpoint": inspection,
        "telemetry": snapshot(),
        "telemetry_storage": "process_memory; cleared on restart or redeploy",
    }


@router.post("/smoke-test")
async def native_smoke_test():
    """Run a bounded real ASTRA Native inference, independent of other providers."""
    settings = get_settings()
    started = perf_counter()
    try:
        inspection = inspect_native_checkpoint(settings.native_model_dir)
        if not inspection["ready"]:
            raise RuntimeError(inspection["detail"])

        prompt = _native_prompt([
            {"role": "system", "content": "You are running a short runtime diagnostic."},
            {"role": "user", "content": "Reply with exactly: ASTRA_NATIVE_OK"},
        ])
        answer = await asyncio.to_thread(
            generate_local, prompt, settings.native_model_dir, 32
        )
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("ASTRA Native returned an empty response.")

        elapsed_ms = (perf_counter() - started) * 1000
        record_event("success", elapsed_ms, "astra_native")
        return {
            "status": "completed",
            "elapsed_ms": round(elapsed_ms, 2),
            "answer": answer[:500],
            "note": "This verifies inference execution only, not answer quality.",
        }
    except Exception as exc:
        elapsed_ms = (perf_counter() - started) * 1000
        record_event(
            "failure", elapsed_ms, "astra_native",
            f"{type(exc).__name__}: {exc}",
        )
        raise HTTPException(status_code=503, detail={
            "status": "failed",
            "error": str(exc)[:500],
            "elapsed_ms": round(elapsed_ms, 2),
        }) from exc
