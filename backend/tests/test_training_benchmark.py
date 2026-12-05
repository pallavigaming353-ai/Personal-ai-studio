import pytest

torch = pytest.importorskip("torch")

from scripts.benchmark_astra_training import run_benchmark


def _args(**overrides):
    from argparse import Namespace
    values = {
        "steps": 2, "warmup_steps": 1, "batch_size": 1,
        "sequence_length": 8, "max_seq_len": 32, "vocab_size": 300,
        "d_model": 32, "layers": 1, "heads": 4, "kv_heads": 2,
        "learning_rate": 3e-4, "threads": 1, "seed": 11,
        "device": "cpu", "precision": "fp32",
        "gradient_checkpointing": False,
    }
    values.update(overrides)
    return Namespace(**values)


def test_training_benchmark_reports_real_metrics_and_checkpoint_integrity():
    report = run_benchmark(_args())
    assert report["format"] == "astra-native-training-benchmark-v1"
    assert report["benchmark_kind"] == "synthetic_compute_only"
    metrics = report["metrics"]
    assert metrics["training_tokens"] == 16
    assert metrics["elapsed_seconds"] > 0
    assert metrics["tokens_per_second"] > 0
    assert metrics["parameter_count"] > 0
    assert metrics["checkpoint_bytes"] > 0
    assert len(metrics["checkpoint_sha256"]) == 64
    assert metrics["checkpoint_reload_exact"] is True
    assert metrics["initial_validation_loss"] > 0
    assert metrics["final_validation_loss"] > 0
    assert "not language quality" in report["warning"]


def test_training_benchmark_is_seed_reproducible_for_loss_and_checkpoint():
    first = run_benchmark(_args(steps=1, warmup_steps=0))
    second = run_benchmark(_args(steps=1, warmup_steps=0))
    assert first["metrics"]["initial_validation_loss"] == pytest.approx(
        second["metrics"]["initial_validation_loss"], abs=1e-7
    )
    assert first["metrics"]["final_validation_loss"] == pytest.approx(
        second["metrics"]["final_validation_loss"], abs=1e-7
    )
    assert first["metrics"]["checkpoint_sha256"] == second["metrics"]["checkpoint_sha256"]


@pytest.mark.parametrize("overrides", [
    {"steps": 0}, {"warmup_steps": -1}, {"batch_size": 0},
    {"sequence_length": 1}, {"sequence_length": 40},
    {"d_model": 31}, {"d_model": 32, "heads": 3},
])
def test_training_benchmark_rejects_invalid_configuration(overrides):
    with pytest.raises(ValueError):
        run_benchmark(_args(**overrides))


def test_training_benchmark_checkpointing_mode_completes():
    report = run_benchmark(_args(steps=1, warmup_steps=0, gradient_checkpointing=True))
    assert report["configuration"]["gradient_checkpointing"] is True
    assert report["metrics"]["checkpoint_reload_exact"] is True
