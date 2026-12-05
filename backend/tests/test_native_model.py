import pytest

from app.native_model import ByteTokenizer, NativeModelUnavailable, load_native_model


def test_byte_tokenizer_round_trips_hindi_and_mixed_scripts():
    tokenizer = ByteTokenizer()
    text = "नमस्ते ASTRA — cyber सुरक्षा"
    assert tokenizer.decode(tokenizer.encode(text)[1:-1]) == text


def test_missing_native_checkpoint_fails_explicitly(tmp_path):
    try:
        load_native_model(tmp_path)
    except NativeModelUnavailable as exc:
        assert "no trained checkpoint" in str(exc)
    except Exception as exc:
        # PyTorch may be absent in the minimal CI environment.
        assert "PyTorch" in str(exc)
    else:
        pytest.fail("A missing checkpoint must never silently fall back to another model")
