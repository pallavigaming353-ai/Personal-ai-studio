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


def test_native_greedy_generation_does_not_emit_structural_tokens():
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    from app.native_model import ASTRAConfig, ASTRAForCausalLM, PAD_ID, BOS_ID
    torch.manual_seed(11)
    model = ASTRAForCausalLM(ASTRAConfig(d_model=32, n_heads=4, n_layers=1,
                                         max_seq_len=32, dropout=0.0))
    prompt = torch.tensor([[257, 65, 66]])
    generated = model.generate(prompt, max_new_tokens=4, temperature=0)
    new_tokens = generated[0, prompt.shape[1]:].tolist()
    assert len(new_tokens) > 0
    assert PAD_ID not in new_tokens
    assert BOS_ID not in new_tokens
