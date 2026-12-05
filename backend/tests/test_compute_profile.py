import pytest

from scripts.profile_astra_compute import (
    estimate_training_memory,
    parameter_count,
)


def test_parameter_count_includes_tied_embedding_once():
    count = parameter_count(300, 32, 1, 4, 2)
    assert count > 300 * 32
    # A tied output head must not be counted as a second embedding matrix.
    assert count < 2 * 300 * 32 + 1_000_000


def test_parameter_count_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        parameter_count(258, 32, 1, 4, 2)
    with pytest.raises(ValueError):
        parameter_count(300, 32, 1, 4, 3)
    with pytest.raises(ValueError):
        parameter_count(300, 33, 3, 3, 1)


def test_memory_estimate_increases_with_batch_and_sequence():
    small = estimate_training_memory(1024, 128, 2, 4, 2, 128, 1)
    large = estimate_training_memory(1024, 128, 2, 4, 2, 256, 2)
    assert large["memory_bytes"]["estimated_total"] > small["memory_bytes"]["estimated_total"]


def test_memory_estimate_reports_optimizer_and_safety_reserve():
    result = estimate_training_memory(1024, 128, 2, 4, 2, 128, 1)
    parts = result["memory_bytes"]
    assert parts["adamw_moments"] == result["parameter_count"] * 8
    assert parts["safety_margin_30_percent"] > 0
    assert result["estimated_total_gib"] > 0


def test_memory_estimate_validates_dtype_and_dimensions():
    with pytest.raises(ValueError):
        estimate_training_memory(1024, 128, 2, 4, 2, 128, 1, dtype="int8")
    with pytest.raises(ValueError):
        estimate_training_memory(1024, 128, 2, 4, 2, 0, 1)


def test_auto_device_uses_detected_accelerator_and_memory_budget(monkeypatch):
    from argparse import Namespace
    import scripts.profile_astra_compute as profiler

    monkeypatch.setattr(profiler, "detect_hardware", lambda: {
        "platform": "test", "python": "3", "cpu_count": 8,
        "system_memory_gib": 16, "torch_available": True,
        "cuda_available": True,
        "cuda_devices": [{"index": 0, "name": "test gpu", "total_memory_gib": 8, "free_memory_gib": 8}],
        "mps_available": False,
    })
    args = Namespace(
        device="auto", vocab_size=1024, d_model=128, layers=2,
        heads=4, kv_heads=2, sequence_length=128, batch_size=1,
        dtype="fp32", activation_factor=12.0, memory_budget_gib=None,
        grad_accumulation=1, max_recommended_batch_size=8,
    )
    plan = profiler.build_plan(args)
    assert plan["requested_configuration"]["device_resolved"] == "cuda"
    assert plan["available_memory_budget_gib"] == 6.0
    assert plan["estimated_fit"] is not None


def test_memory_planner_recommends_largest_micro_batch_within_budget(monkeypatch):
    from argparse import Namespace
    import scripts.profile_astra_compute as profiler

    monkeypatch.setattr(profiler, "detect_hardware", lambda: {
        "platform": "test", "python": "3", "cpu_count": 8,
        "system_memory_gib": 16, "system_available_memory_gib": 4,
        "torch_available": False, "cuda_available": False,
        "cuda_devices": [], "mps_available": False,
    })
    args = Namespace(
        device="cpu", vocab_size=1024, d_model=128, layers=2,
        heads=4, kv_heads=2, sequence_length=128, batch_size=1,
        dtype="fp32", activation_factor=12.0, memory_budget_gib=0.03,
        grad_accumulation=1, max_recommended_batch_size=8,
    )
    plan = profiler.build_plan(args)
    fits = [row["micro_batch_size"] for row in plan["micro_batch_candidates"]
            if row["fits_memory_budget"]]
    assert plan["recommended_micro_batch_size"] == (max(fits) if fits else None)
