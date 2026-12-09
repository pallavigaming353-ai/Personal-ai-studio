import pytest

pytest.importorskip("torch")


def test_benchmark_log_parser_extracts_training_and_validation_history():
    from scripts.benchmark_astra_cpu import parse_training_log

    log = """
step=1/3 train_loss=5.1000 tokens_per_second=20.00 device=cpu precision=fp32
evaluation step=1 validation_loss=5.4000
evaluation step=3 validation_loss=4.9000
"""
    parsed = parse_training_log(log)
    assert parsed["logged_training_points"] == [{
        "step": 1, "train_loss": 5.1, "reported_tokens_per_second": 20.0
    }]
    assert parsed["validation_history"] == [
        {"step": 1, "validation_loss": 5.4},
        {"step": 3, "validation_loss": 4.9},
    ]
