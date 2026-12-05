"""Measure ASTRA Native training-engine throughput with deterministic synthetic tokens.

This is a compute/engineering benchmark, not a model-quality evaluation. It never
uses a pretrained model, remote API, or external training service.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import torch
except ImportError as exc:
    raise SystemExit("Install the local-model extra: pip install -e '.[local-model]'") from exc

from app.native_model import ASTRAConfig, ASTRAForCausalLM
from scripts.train_astra_native import autocast_context, precision_settings, resolve_training_device


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _rss_bytes():
    try:
        import psutil
        return int(psutil.Process(os.getpid()).memory_info().rss)
    except ImportError:
        return None


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _synthetic_batch(batch_size, sequence_length, vocab_size, seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randint(0, vocab_size, (batch_size, sequence_length),
                           generator=generator, dtype=torch.long)
    return tokens.to(device)


@torch.inference_mode()
def _loss(model, inputs, labels, device, dtype):
    was_training = model.training
    model.eval()
    with autocast_context(device, dtype):
        value = float(model(inputs, labels=labels)["loss"].float().item())
    if was_training:
        model.train()
    return value


def run_benchmark(args):
    if args.steps < 1 or args.warmup_steps < 0:
        raise ValueError("steps must be positive and warmup-steps non-negative")
    if args.batch_size < 1 or args.sequence_length < 2:
        raise ValueError("batch-size must be positive and sequence-length at least 2")
    if args.sequence_length > args.max_seq_len:
        raise ValueError("sequence-length cannot exceed max-seq-len")
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError("threads must be positive")
        torch.set_num_threads(args.threads)

    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = resolve_training_device(args.device)
    autocast_dtype, use_scaler = precision_settings(device, args.precision)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    config = ASTRAConfig(vocab_size=args.vocab_size, d_model=args.d_model,
                         n_heads=args.heads, n_layers=args.layers,
                         max_seq_len=args.max_seq_len, dropout=0.0,
                         n_kv_heads=args.kv_heads)
    model = ASTRAForCausalLM(config).to(device)
    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    inputs = _synthetic_batch(args.batch_size, args.sequence_length,
                              args.vocab_size, args.seed + 1, device)
    labels = inputs.clone()
    validation_inputs = _synthetic_batch(args.batch_size, args.sequence_length,
                                         args.vocab_size, args.seed + 2, device)
    validation_labels = validation_inputs.clone()
    initial_loss = _loss(model, validation_inputs, validation_labels, device, autocast_dtype)

    model.train()
    rss_before = _rss_bytes()
    optimizer.zero_grad(set_to_none=True)

    def train_step():
        with autocast_context(device, autocast_dtype):
            loss = model(inputs, labels=labels)["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss during benchmark")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        return float(loss.detach().float().item())

    for _ in range(args.warmup_steps):
        train_step()
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()
    tokens_processed = 0
    final_train_loss = None
    for _ in range(args.steps):
        final_train_loss = train_step()
        tokens_processed += int(inputs.numel())
    _sync(device)
    elapsed = time.perf_counter() - started
    rss_after = _rss_bytes()
    final_loss = _loss(model, validation_inputs, validation_labels, device, autocast_dtype)

    with tempfile.TemporaryDirectory(prefix="astra-training-benchmark-") as directory:
        checkpoint = Path(directory) / "benchmark.pt"
        torch.save({"config": config.to_dict(), "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "steps": args.steps}, checkpoint)
        checkpoint_hash = _sha256(checkpoint)
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        restored = ASTRAForCausalLM(config).to(device)
        restored.load_state_dict(saved["model"])
        restored.eval()
        model.eval()
        with torch.inference_mode():
            expected = model(validation_inputs)["logits"]
            actual = restored(validation_inputs)["logits"]
        checkpoint_exact = bool(torch.equal(expected, actual))
        if not checkpoint_exact:
            raise RuntimeError("Checkpoint reload failed exact-logit comparison")
        checkpoint_size = checkpoint.stat().st_size

    return {
        "format": "astra-native-training-benchmark-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_kind": "synthetic_compute_only",
        "warning": "Synthetic data measures engine throughput and checkpoint integrity, not language quality, factuality, safety, or generalization.",
        "hardware": {
            "platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "cpu_threads": torch.get_num_threads(),
        },
        "configuration": {
            "seed": args.seed, "steps": args.steps, "warmup_steps": args.warmup_steps,
            "batch_size": args.batch_size, "sequence_length": args.sequence_length,
            "vocab_size": args.vocab_size, "d_model": args.d_model,
            "layers": args.layers, "heads": args.heads, "kv_heads": args.kv_heads,
            "precision": args.precision, "gradient_checkpointing": args.gradient_checkpointing,
            "learning_rate": args.learning_rate,
        },
        "metrics": {
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "elapsed_seconds": round(elapsed, 6),
            "training_tokens": tokens_processed,
            "tokens_per_second": round(tokens_processed / max(elapsed, 1e-12), 3),
            "optimizer_steps_per_second": round(args.steps / max(elapsed, 1e-12), 3),
            "initial_validation_loss": initial_loss,
            "final_validation_loss": final_loss,
            "final_train_loss": final_train_loss,
            "rss_before_bytes": rss_before, "rss_after_bytes": rss_after,
            "rss_delta_bytes": rss_after - rss_before if rss_before is not None and rss_after is not None else None,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
            "checkpoint_bytes": checkpoint_size,
            "checkpoint_sha256": checkpoint_hash,
            "checkpoint_reload_exact": checkpoint_exact,
        },
        "limitations": [
            "Synthetic token sequences are not a substitute for an approved, rights-cleared corpus.",
            "CPU RSS is sampled before and after training, not peak RSS.",
            "CUDA peak allocation is reported only for CUDA; no throughput prediction is inferred.",
            "Compare results only on the same hardware, software, thread count and thermal conditions.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("astra-training-benchmark.json"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=300)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()
    try:
        report = run_benchmark(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved benchmark: {args.output}")


if __name__ == "__main__":
    main()
