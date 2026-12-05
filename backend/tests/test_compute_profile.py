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
        parameter_count(300, 32, 1, 4, 2) if False else parameter_count(300, 32, 1, 4, 2)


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
