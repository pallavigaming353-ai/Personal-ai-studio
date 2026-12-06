from app.runtime_monitor_store import record_event, snapshot


def test_inference_telemetry_counts_outcomes_without_prompt_content():
    record_event("success", 12.345, "astra_native")
    record_event("failure", 4.2, "astra_native", "NativeModelUnavailable: checkpoint missing")
    report = snapshot()
    assert report["totals"]["requests"] >= 2
    assert report["totals"]["successes"] >= 1
    assert report["totals"]["failures"] >= 1
    events = report["recent_events"]
    assert events[-1]["status"] == "failure"
    assert events[-1]["elapsed_ms"] == 4.2
    assert "prompt" not in events[-1]
    assert "answer" not in events[-1]
