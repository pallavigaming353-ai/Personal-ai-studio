"""Process-local inference telemetry and guarded live smoke-test endpoints."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from .config import get_settings
from .native_model import inspect_native_checkpoint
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
    """Run one short real inference; never substitutes another provider."""
    from .runtime import chat

    prompt = "Reply with exactly: ASTRA_NATIVE_OK"
    started = perf_counter()
    try:
        answer = await chat(
            [{"role": "system", "content": "You are running a short runtime diagnostic."},
             {"role": "user", "content": prompt}],
            "astra-native",
        )
    except Exception as exc:
        detail = str(exc)[:500]
        raise HTTPException(status_code=503, detail={
            "status": "failed", "error": detail,
            "elapsed_ms": round((perf_counter() - started) * 1000, 2),
        }) from exc
    return {
        "status": "completed",
        "elapsed_ms": round((perf_counter() - started) * 1000, 2),
        "answer": answer[:500],
        "note": "This verifies inference execution only, not answer quality.",
    }
