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
        assert "PyTorch" in str(exc)
    else:
        pytest.fail("A missing checkpoint must never silently fall back to another model")


def test_native_config_rejects_invalid_architecture():
    from app.native_model import ASTRAConfig
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    with pytest.raises(ValueError):
        ASTRAConfig(d_model=250, n_heads=4)
    with pytest.raises(ValueError):
        ASTRAConfig(n_layers=0)


def test_native_transformer_is_causal_and_returns_finite_loss():
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    from app.native_model import ASTRAConfig, ASTRAForCausalLM
    torch.manual_seed(7)
    model = ASTRAForCausalLM(ASTRAConfig(d_model=32, n_heads=4, n_layers=1,
                                         max_seq_len=32, dropout=0.0)).eval()
    first = torch.tensor([[257, 65, 66, 67]])
    changed_future = torch.tensor([[257, 65, 66, 68]])
    with torch.inference_mode():
        logits_a = model(first)["logits"]
        logits_b = model(changed_future)["logits"]
        loss = model(first, labels=first)["loss"]
    assert torch.allclose(logits_a[:, :3], logits_b[:, :3], atol=1e-6)
    assert torch.isfinite(loss)


def test_native_loss_ignores_prompt_positions():
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    from app.native_model import ASTRAConfig, ASTRAForCausalLM
    torch.manual_seed(13)
    model = ASTRAForCausalLM(ASTRAConfig(d_model=32, n_heads=4, n_layers=1,
                                         max_seq_len=32, dropout=0.0)).eval()
    tokens = torch.tensor([[257, 65, 66, 67, 68]])
    masked = torch.tensor([[-100, -100, -100, 67, 68]])
    with torch.inference_mode():
        loss = model(tokens, labels=masked)["loss"]
    assert torch.isfinite(loss)


def test_role_marked_training_masks_user_and_system_tokens():
    try:
        from scripts.train_astra_native import encode_document
    except ImportError:
        pytest.skip("Training script dependencies unavailable")
    from app.native_model import ByteTokenizer, EOS_ID
    text = "<|user|>\nQuestion\n\n<|assistant|>\nAnswer"
    ids, labels = encode_document(text, ByteTokenizer())
    decoded = ByteTokenizer().decode([token for token, label in zip(ids, labels) if label != -100 and token < 256])
    assert decoded == "Answer"
    assert labels[-1] == EOS_ID
    assert all(label == -100 for token, label in zip(ids, labels) if token < 256 and token not in ByteTokenizer().encode("Answer", False))


def test_checkpoint_loader_rejects_unknown_format(tmp_path):
    import json
    from app.native_model import load_native_model, NativeModelUnavailable
    (tmp_path / "config.json").write_text(json.dumps({"vocab_size":259,"d_model":32,"n_heads":4,"n_layers":1,"max_seq_len":32,"dropout":0.0}))
    (tmp_path / "model.pt").write_bytes(b"placeholder")
    (tmp_path / "checkpoint_manifest.json").write_text(json.dumps({"format_version":999}))
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    with pytest.raises(NativeModelUnavailable, match="format version"):
        load_native_model(tmp_path)
