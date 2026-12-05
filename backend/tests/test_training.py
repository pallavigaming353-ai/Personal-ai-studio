import pytest

pytest.importorskip("torch")
from scripts.train_astra_native import accumulation_window


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (102, (102, 4)),
        (103, (102, 4)),
        (105, (102, 4)),
        (106, (106, 4)),
        (109, (106, 4)),
        (110, (110, 1)),
    ],
)
def test_resumed_accumulation_windows_align_to_resume_step(step, expected):
    # A resumed checkpoint can end at a step that is not divisible by 4.
    assert accumulation_window(step, start_step=101, final_step=110, accumulation=4) == expected


def test_accumulation_window_handles_partial_final_group():
    assert accumulation_window(105, start_step=100, final_step=106, accumulation=4) == (105, 2)
    assert accumulation_window(106, start_step=100, final_step=106, accumulation=4) == (105, 2)


def test_accumulation_window_rejects_invalid_step_and_factor():
    with pytest.raises(ValueError):
        accumulation_window(101, start_step=101, final_step=110, accumulation=4)
    with pytest.raises(ValueError):
        accumulation_window(102, start_step=101, final_step=110, accumulation=0)


def test_learning_rate_warmup_and_cosine_decay():
    from scripts.train_astra_native import learning_rate_at_step
    assert learning_rate_at_step(1, 10, 1.0, 2, 0.1) == pytest.approx(0.5)
    assert learning_rate_at_step(2, 10, 1.0, 2, 0.1) == pytest.approx(1.0)
    assert learning_rate_at_step(10, 10, 1.0, 2, 0.1) == pytest.approx(0.1)
    assert learning_rate_at_step(6, 10, 1.0, 2, 0.1) < 1.0


def test_learning_rate_rejects_invalid_configuration():
    from scripts.train_astra_native import learning_rate_at_step
    with pytest.raises(ValueError):
        learning_rate_at_step(0, 10, 1.0, 2)
    with pytest.raises(ValueError):
        learning_rate_at_step(1, 10, 1.0, 2, 1.1)


def test_mapped_stream_keeps_document_boundaries_and_round_trips(tmp_path):
    from scripts.train_astra_native import make_mapped_stream
    from app.native_model import ByteTokenizer
    documents = [
        (tmp_path / "one.txt", "first document contains enough tokens for testing."),
        (tmp_path / "two.txt", "दूसरे दस्तावेज़ में हिंदी और पर्याप्त सामग्री है।"),
    ]
    stream, targets, spans, buckets = make_mapped_stream(documents, ByteTokenizer(), tmp_path / "cache" / "train")
    assert len(stream) == len(targets)
    assert len(spans) == 2
    assert spans[0][1] == spans[1][0]
    assert set(buckets) == {"latin", "devanagari"}
    assert stream[spans[0][0]:spans[0][1]].tolist() == ByteTokenizer().encode(documents[0][1])


def test_document_sampler_never_crosses_document_boundaries():
    torch = pytest.importorskip("torch")
    from scripts.train_astra_native import sample_batch
    stream = torch.tensor(list(range(0, 40)) + list(range(100, 140)), dtype=torch.long)
    labels = stream.clone()
    spans = [(0, 40), (40, 80)]
    buckets = {"latin": [0], "devanagari": [1]}
    batch, targets = sample_batch(stream, labels, 16, 8, spans, buckets)
    assert batch.shape == (16, 8)
    for row in batch:
        values = row.tolist()
        assert all(value < 40 for value in values) or all(value >= 100 for value in values)


def test_script_balanced_sampler_uses_each_available_script_bucket():
    torch = pytest.importorskip("torch")
    from scripts.train_astra_native import sample_batch
    stream = torch.arange(120, dtype=torch.long)
    labels = stream.clone()
    spans = [(0, 40), (40, 80), (80, 120)]
    buckets = {"latin": [0, 1], "devanagari": [2]}
    torch.manual_seed(3)
    batch, _ = sample_batch(stream, labels, 40, 8, spans, buckets)
    first_values = batch[:, 0].tolist()
    assert any(value >= 80 for value in first_values)
    assert any(value < 80 for value in first_values)


def test_training_device_and_precision_validation():
    import torch
    from scripts.train_astra_native import resolve_training_device, precision_settings

    assert resolve_training_device("cpu").type == "cpu"
    assert precision_settings(torch.device("cpu"), "fp32") == (None, False)
    assert precision_settings(torch.device("cpu"), "bf16") == (torch.bfloat16, False)
    with pytest.raises(ValueError, match="FP16"):
        precision_settings(torch.device("cpu"), "fp16")
    with pytest.raises(ValueError, match="Unsupported"):
        precision_settings(torch.device("cpu"), "int8")


def test_training_autocast_context_is_disabled_for_fp32():
    import torch
    from scripts.train_astra_native import autocast_context

    value = torch.tensor([1.0, 2.0])
    with autocast_context(torch.device("cpu"), None):
        result = value * 2
    assert result.dtype == torch.float32
    assert torch.equal(result, torch.tensor([2.0, 4.0]))
