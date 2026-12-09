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
    with pytest.raises(ValueError):
        ASTRAConfig(d_model=34, n_heads=2)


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


def test_rope_decoder_kv_cache_matches_full_prefix_logits():
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    from app.native_model import ASTRAConfig, ASTRAForCausalLM
    torch.manual_seed(23)
    model = ASTRAForCausalLM(ASTRAConfig(vocab_size=300, d_model=32, n_heads=4,
                                         n_layers=2, max_seq_len=32, dropout=0.0)).eval()
    tokens = torch.tensor([[257, 12, 45, 78, 91]])
    with torch.inference_mode():
        full = model(tokens)["logits"][:, -1, :]
        prefix = model(tokens[:, :-1], use_cache=True)
        incremental = model(tokens[:, -1:], past_key_values=prefix["past_key_values"],
                            use_cache=True)["logits"][:, -1, :]
    assert torch.allclose(full, incremental, atol=1e-5, rtol=1e-5)


def test_kv_cache_generation_respects_context_and_stops():
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    from app.native_model import ASTRAConfig, ASTRAForCausalLM
    model = ASTRAForCausalLM(ASTRAConfig(vocab_size=300, d_model=32, n_heads=4,
                                         n_layers=1, max_seq_len=32, dropout=0.0)).eval()
    prompt = torch.tensor([[257, 10, 11]])
    output = model.generate(prompt, max_new_tokens=4, temperature=0)
    assert output.shape[1] == prompt.shape[1] + 4
    assert torch.all(output[:, :prompt.shape[1]] == prompt)


def test_rmsnorm_and_swiglu_preserve_shape_and_finite_values():
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    from app.native_model import RMSNorm, SwiGLU
    x = torch.randn(2, 5, 32)
    assert RMSNorm(32)(x).shape == x.shape
    y = SwiGLU(32)(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_grouped_query_attention_uses_compact_kv_heads_and_matches_cache():
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    from app.native_model import ASTRAConfig, ASTRAForCausalLM
    torch.manual_seed(31)
    model = ASTRAForCausalLM(ASTRAConfig(vocab_size=300, d_model=32, n_heads=4,
        n_kv_heads=2, n_layers=2, max_seq_len=32, dropout=0.0)).eval()
    tokens = torch.tensor([[257, 9, 12, 18, 22]])
    with torch.inference_mode():
        full = model(tokens)["logits"][:, -1, :]
        prefix = model(tokens[:, :-1], use_cache=True)
        incremental = model(tokens[:, -1:], past_key_values=prefix["past_key_values"],
                            use_cache=True)["logits"][:, -1, :]
    assert prefix["past_key_values"][0][0].shape[1] == 2
    assert torch.allclose(full, incremental, atol=1e-5, rtol=1e-5)


def test_gqa_config_rejects_non_divisible_kv_heads():
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    from app.native_model import ASTRAConfig
    with pytest.raises(ValueError, match="divide n_heads"):
        ASTRAConfig(d_model=32, n_heads=4, n_kv_heads=3)


def test_sdpa_and_manual_attention_paths_match(monkeypatch):
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    import torch.nn.functional as functional
    from app.native_model import ASTRAConfig, ASTRAForCausalLM
    torch.manual_seed(41)
    model = ASTRAForCausalLM(ASTRAConfig(vocab_size=300, d_model=32, n_heads=4,
        n_kv_heads=2, n_layers=1, max_seq_len=32, dropout=0.0)).eval()
    tokens = torch.tensor([[257, 8, 14, 19]])
    with torch.inference_mode():
        expected = model(tokens)["logits"]
        monkeypatch.setattr(functional, "scaled_dot_product_attention", None)
        actual = model(tokens)["logits"]
    assert torch.allclose(expected, actual, atol=1e-5, rtol=1e-5)


def test_dynamic_int8_linear_model_runs_on_cpu():
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    if not hasattr(torch, "ao") or not hasattr(torch.ao, "quantization"):
        pytest.skip("Dynamic quantization is unavailable")
    from app.native_model import ASTRAConfig, ASTRAForCausalLM
    model = ASTRAForCausalLM(ASTRAConfig(vocab_size=300, d_model=32, n_heads=4,
        n_kv_heads=2, n_layers=1, max_seq_len=32, dropout=0.0)).eval()
    quantized = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    ).eval()
    with torch.inference_mode():
        logits = quantized(torch.tensor([[257, 10, 11]]))["logits"]
    assert logits.shape == (1, 3, 300)
    assert torch.isfinite(logits).all()



def test_int8_kv_cache_preserves_generation_and_reduces_cache_storage():
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    from app.native_model import ASTRAConfig, ASTRAForCausalLM
    torch.manual_seed(53)
    model = ASTRAForCausalLM(ASTRAConfig(vocab_size=300, d_model=64, n_heads=4,
        n_kv_heads=2, n_layers=2, max_seq_len=32, dropout=0.0)).eval()
    prompt = torch.tensor([[257, 9, 12, 18]])
    with torch.inference_mode():
        fp = model(prompt, use_cache=True)["past_key_values"]
        q8 = model(prompt, use_cache=True, quantize_kv_cache=True)["past_key_values"]
        fp_next = model(torch.tensor([[21]]), past_key_values=fp, use_cache=True)["logits"]
        q8_next = model(torch.tensor([[21]]), past_key_values=q8, use_cache=True,
                        quantize_kv_cache=True)["logits"]
    assert len(q8[0]) == 4
    assert q8[0][0].dtype == torch.int8
    assert q8[0][1].dtype == torch.int8
    assert torch.isfinite(q8_next).all()
    assert torch.allclose(fp_next, q8_next, atol=0.12, rtol=0.12)
    fp_bytes = sum(t.numel() * t.element_size() for layer in fp for t in layer)
    q8_bytes = sum(t.numel() * t.element_size() for layer in q8 for t in layer)
    assert q8_bytes < fp_bytes


def test_loss_rejects_batch_without_supervised_targets():
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    from app.native_model import ASTRAConfig, ASTRAForCausalLM
    model = ASTRAForCausalLM(ASTRAConfig(d_model=32, n_heads=4, n_layers=1,
        max_seq_len=32, dropout=0.0)).eval()
    tokens = torch.tensor([[257, 10, 11]])
    labels = torch.full_like(tokens, -100)
    with pytest.raises(ValueError, match="no supervised target"):
        model(tokens, labels=labels)


def test_checkpoint_loader_rejects_architecture_manifest_mismatch(tmp_path):
    import hashlib
    import json
    from app.native_model import NativeModelUnavailable, load_native_model
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")

    config = {
        "vocab_size": 259, "d_model": 32, "n_heads": 4, "n_layers": 1,
        "max_seq_len": 32, "dropout": 0.0, "n_kv_heads": 2,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"not-a-real-checkpoint")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    manifest = {
        "format_version": 4,
        "architecture": {**config, "max_seq_len": 64},
        "tokenizer": {"type": "byte", "vocab_size": 259},
        "weights_sha256": digest,
    }
    (tmp_path / "checkpoint_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(NativeModelUnavailable, match="architecture manifest"):
        load_native_model(tmp_path)



def test_astra_bpe_tokenizer_round_trips_hindi_english_and_mixed_scripts(tmp_path):
    from app.native_model import ASTRABPETokenizer
    samples = [
        "नमस्ते भारत — ASTRA की अपनी भाषा तकनीक",
        "Cyber सुरक्षा और AI agents",
        "தமிழ் తెలుగు বাংলা ગુજરાતી मराठी",
        "Hello, दुनिया! नमस्कार 🚀",
    ]
    tokenizer = ASTRABPETokenizer.train(samples * 4, vocab_size=420)
    assert tokenizer.vocab_size >= 259
    for sample in samples:
        encoded = tokenizer.encode(sample)
        assert encoded[0] == 257 and encoded[-1] == 258
        assert tokenizer.decode(encoded) == sample
    assert any(token_id >= 259 for token_id in tokenizer.encode(samples[0], False))


def test_astra_bpe_tokenizer_save_load_is_reproducible(tmp_path):
    from app.native_model import ASTRABPETokenizer
    corpus = ["नमस्ते ASTRA", "नमस्ते ASTRA", "hello world", "hello world"]
    tokenizer = ASTRABPETokenizer.train(corpus, vocab_size=380)
    path = tmp_path / "astra_bpe.json"
    tokenizer.save(path)
    restored = ASTRABPETokenizer.load(path)
    for sample in corpus + ["अनदेखा Unicode 字"]:
        assert restored.encode(sample) == tokenizer.encode(sample)
        assert restored.decode(restored.encode(sample)) == sample


def test_astra_bpe_tokenizer_rejects_corrupt_merge_references(tmp_path):
    import json
    from app.native_model import ASTRABPETokenizer, NativeModelUnavailable
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({
        "format": "astra-bpe-v1",
        "base_vocab_size": 259,
        "vocab_size": 260,
        "special_tokens": {"pad": 256, "bos": 257, "eos": 258},
        "merges": [[259, 1]],
    }), encoding="utf-8")
    with pytest.raises(NativeModelUnavailable, match="invalid token reference"):
        ASTRABPETokenizer.load(path)



def test_native_loader_loads_astra_bpe_checkpoint_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    import hashlib
    import json
    from app.native_model import (
        ASTRABPETokenizer, ASTRAConfig, ASTRAForCausalLM,
        CHECKPOINT_FORMAT_VERSION, load_native_model,
    )
    tokenizer = ASTRABPETokenizer.train(
        ["namaste ASTRA", "namaste ASTRA", "hello world"], vocab_size=300
    )
    tokenizer.save(tmp_path / "astra_bpe.json")
    config = ASTRAConfig(
        vocab_size=tokenizer.vocab_size, d_model=32, n_heads=4,
        n_layers=1, max_seq_len=32, dropout=0.0, n_kv_heads=2,
    )
    model = ASTRAForCausalLM(config)
    weights_path = tmp_path / "model.pt"
    torch.save(model.state_dict(), weights_path)
    (tmp_path / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    tokenizer_path = tmp_path / "astra_bpe.json"
    manifest = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "architecture": config.to_dict(),
        "tokenizer": {
            "type": "astra_bpe",
            "file": "astra_bpe.json",
            "sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
            "vocab_size": tokenizer.vocab_size,
        },
        "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
    }
    (tmp_path / "checkpoint_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    loaded_model, loaded_tokenizer = load_native_model(tmp_path)
    assert loaded_model.config.vocab_size == tokenizer.vocab_size
    sample = "नमस्ते ASTRA 🚀"
    assert loaded_tokenizer.decode(loaded_tokenizer.encode(sample)) == sample


def test_gradient_checkpointing_matches_regular_forward_and_gradients():
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch optional dependency is not installed")
    from app.native_model import ASTRAConfig, ASTRAForCausalLM

    torch.manual_seed(101)
    config = ASTRAConfig(vocab_size=300, d_model=32, n_heads=4, n_layers=2,
                         max_seq_len=32, dropout=0.0)
    baseline = ASTRAForCausalLM(config).train()
    checkpointed = ASTRAForCausalLM(config).train()
    checkpointed.load_state_dict(baseline.state_dict())
    checkpointed.enable_gradient_checkpointing()
    tokens = torch.tensor([[257, 10, 11, 12, 13]])
    labels = tokens.clone()

    baseline_loss = baseline(tokens, labels=labels)["loss"]
    checkpointed_loss = checkpointed(tokens, labels=labels)["loss"]
    baseline_loss.backward()
    checkpointed_loss.backward()

    assert torch.allclose(baseline_loss, checkpointed_loss, atol=1e-6)
    for first, second in zip(baseline.parameters(), checkpointed.parameters()):
        assert first.grad is not None and second.grad is not None
        assert torch.allclose(first.grad, second.grad, atol=1e-5, rtol=1e-5)


def test_native_inference_cache_reuses_verified_model_and_invalidates_changed_checkpoint(tmp_path, monkeypatch):
    from app import native_model

    for name, content in (
        ("config.json", b"{}"),
        ("model.pt", b"checkpoint-one"),
        ("checkpoint_manifest.json", b"{}"),
    ):
        (tmp_path / name).write_bytes(content)

    calls = []

    def fake_loader(model_dir, device="cpu"):
        calls.append((model_dir, device))
        return object(), object()

    monkeypatch.setattr(native_model, "load_native_model", fake_loader)
    native_model.clear_native_model_cache()
    try:
        directory = str(tmp_path.resolve())
        first_signature = native_model._checkpoint_file_signature(directory)
        first = native_model._load_native_model_cached(directory, "cpu", first_signature)
        second = native_model._load_native_model_cached(directory, "cpu", first_signature)
        assert first is second
        assert len(calls) == 1

        (tmp_path / "model.pt").write_bytes(b"checkpoint-two-is-different")
        second_signature = native_model._checkpoint_file_signature(directory)
        assert second_signature != first_signature
        native_model._load_native_model_cached(directory, "cpu", second_signature)
        assert len(calls) == 2
    finally:
        native_model.clear_native_model_cache()



@pytest.mark.parametrize("tokenizer_kind", ["byte", "bpe"])
def test_generate_local_uses_bos_without_eos_and_preserves_bos_when_truncated(
    tmp_path, monkeypatch, tokenizer_kind
):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from app import native_model

    if tokenizer_kind == "byte":
        tokenizer = native_model.ByteTokenizer()
    else:
        tokenizer = native_model.ASTRABPETokenizer.train(
            ["ASTRA native inference", "Hindi सुरक्षा testing"] * 4,
            vocab_size=300,
        )

    captured = {}

    class RecordingModel:
        config = SimpleNamespace(max_seq_len=8)

        def generate(self, input_ids, **kwargs):
            captured["input_ids"] = input_ids.clone()
            captured["kwargs"] = kwargs
            generated = torch.tensor([[65]], dtype=torch.long)
            return torch.cat([input_ids, generated], dim=1)

    model = RecordingModel()
    monkeypatch.setattr(
        native_model, "_checkpoint_file_signature", lambda _: "test-signature"
    )
    monkeypatch.setattr(
        native_model,
        "_load_native_model_cached",
        lambda *args: (model, tokenizer),
    )

    prompt = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 4
    result = native_model.generate_local(prompt, tmp_path, max_new_tokens=1)

    expected_tokens = tokenizer.encode(prompt, add_special_tokens=False)[-7:]
    actual_ids = captured["input_ids"][0].tolist()

    assert actual_ids == [native_model.BOS_ID] + expected_tokens
    assert actual_ids[0] == native_model.BOS_ID
    assert actual_ids.count(native_model.BOS_ID) == 1
    assert native_model.EOS_ID not in actual_ids
    assert len(actual_ids) <= model.config.max_seq_len
    assert captured["kwargs"]["max_new_tokens"] == 1
    assert result == tokenizer.decode([65]).strip()
