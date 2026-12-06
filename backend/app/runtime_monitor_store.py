"""In-memory, privacy-minimizing inference event counters."""
from collections import deque
from datetime import datetime, timezone
from threading import Lock

_lock = Lock()
_events = deque(maxlen=200)
_totals = {"requests": 0, "successes": 0, "failures": 0}


def record_event(status: str, elapsed_ms: float, provider: str, error: str | None = None) -> None:
    with _lock:
        _totals["requests"] += 1
        _totals["successes" if status == "success" else "failures"] += 1
        _events.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "provider": provider,
            "elapsed_ms": round(elapsed_ms, 2),
            "error": error[:300] if error else None,
        })


def snapshot() -> dict:
    with _lock:
        events = list(_events)
        totals = dict(_totals)
    return {"totals": totals, "recent_events": events[-50:]}
