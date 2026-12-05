"""Train or resume ASTRA Native from a local, licensed plain-text corpus.

The script never uploads corpus data. Checkpoints and manifests stay in --output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

try:
    import torch
except ImportError as exc:
    raise SystemExit("Install the local-model extra: pip install -e '.[local-model]'") from exc

from app.native_model import ASTRAConfig, ASTRAForCausalLM, ByteTokenizer


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_batch(stream: torch.Tensor, batch_size: int, sequence_length: int):
    max_start = len(stream) - sequence_length - 1
    starts = torch.randint(0, max_start + 1, (batch_size,))
    return torch.stack([stream[int(start):int(start) + sequence_length] for start in starts])


@torch.no_grad()
def evaluate(model, stream: torch.Tensor, sequence_length: int, batches: int = 8) -> float:
    if len(stream) <= sequence_length + 1:
        return float("nan")
    model.eval()
    losses = []
    for _ in range(batches):
        batch = sample_batch(stream, min(4, max(1, len(stream) // (sequence_length + 2))), sequence_length)
        losses.append(float(model(batch, labels=batch)["loss"].item()))
    model.train()
    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="Folder containing licensed .txt files")
    parser.add_argument("--output", default="../workspaces/astra-native")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--d-model", type=int, default=256, help="Transformer width; larger models need more RAM and CPU time")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=25)
    parser.add_argument("--grad-accumulation", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true", help="Resume model and optimizer from training_state.pt")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or not 32 <= args.sequence_length <= 512:
        parser.error("steps/batch-size must be positive and sequence-length must be 32..512")
    if args.d_model < 32 or args.layers < 1 or args.heads < 1 or args.d_model % args.heads:
        parser.error("d-model must be >=32 and divisible by positive heads; layers must be positive")
    if not 0 <= args.dropout < 1 or args.warmup_steps < 0 or args.grad_accumulation < 1:
        parser.error("invalid dropout, warmup-steps or grad-accumulation")
    if not 0.05 <= args.validation_ratio <= 0.4 or args.save_every < 1:
        parser.error("validation-ratio must be 0.05..0.4 and save-every must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    corpus_dir = Path(args.corpus).expanduser().resolve()
    if not corpus_dir.is_dir():
        parser.error("Corpus directory does not exist")
    train_dir, validation_dir = corpus_dir / "train", corpus_dir / "validation"
    prepared_layout = train_dir.is_dir() and validation_dir.is_dir()
    if prepared_layout:
        train_files = sorted(path for path in train_dir.rglob("*.txt") if path.is_file())
        validation_files = sorted(path for path in validation_dir.rglob("*.txt") if path.is_file())
        training_docs = [(path, path.read_text(encoding="utf-8", errors="replace").strip())
                         for path in train_files]
        validation_docs = [(path, path.read_text(encoding="utf-8", errors="replace").strip())
                           for path in validation_files]
        training_docs = [(path, text) for path, text in training_docs
                         if len(text.encode("utf-8")) >= args.sequence_length + 2]
        validation_docs = [(path, text) for path, text in validation_docs
                           if len(text.encode("utf-8")) >= args.sequence_length + 2]
        if not training_docs or not validation_docs:
            parser.error("Prepared dataset needs usable .txt files in both train/ and validation/")
        usable = training_docs + validation_docs
    else:
        files = sorted(path for path in corpus_dir.rglob("*.txt") if path.is_file())
        usable = [(path, path.read_text(encoding="utf-8", errors="replace").strip())
                  for path in files]
        usable = [(path, text) for path, text in usable
                  if len(text.encode("utf-8")) >= args.sequence_length + 2]
        if len(usable) < 2:
            parser.error("At least two usable .txt files are required for a file-level validation split")
        random.Random(args.seed).shuffle(usable)
        validation_count = max(1, round(len(usable) * args.validation_ratio))
        validation_docs = usable[:validation_count]
        training_docs = usable[validation_count:]
    tokenizer = ByteTokenizer()

    def make_stream(documents):
        values = []
        for _, text in documents:
            values.extend(tokenizer.encode(text, add_special_tokens=True))
        return torch.tensor(values, dtype=torch.long)

    train_stream, validation_stream = make_stream(training_docs), make_stream(validation_docs)
    if len(train_stream) <= args.sequence_length + 1 or len(validation_stream) <= args.sequence_length + 1:
        parser.error("Training and validation partitions must each exceed sequence-length + 1 bytes")

    config = ASTRAConfig(
        d_model=args.d_model, n_heads=args.heads, n_layers=args.layers,
        max_seq_len=args.sequence_length, dropout=args.dropout,
    )
    model = ASTRAForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.1)
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "training_state.pt"
    start_step = 0
    if args.resume:
        if not state_path.is_file():
            parser.error("--resume requested but training_state.pt does not exist")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state.get("config") != config.to_dict():
            parser.error("Checkpoint architecture differs from current sequence-length/config")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])

    model.train()
    final_step = start_step + args.steps
    for step in range(start_step + 1, final_step + 1):
        batch = sample_batch(train_stream, args.batch_size, args.sequence_length)
        if (step - 1) % args.grad_accumulation == 0:
            optimizer.zero_grad(set_to_none=True)
        loss = model(batch, labels=batch)["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}; checkpoint not advanced")
        (loss / args.grad_accumulation).backward()
        if step % args.grad_accumulation == 0 or step == final_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if args.warmup_steps and step <= args.warmup_steps:
                for group in optimizer.param_groups:
                    group["lr"] = args.learning_rate * step / args.warmup_steps
            optimizer.step()

        if step == start_step + 1 or step % 25 == 0:
            print(f"step={step}/{final_step} train_loss={loss.item():.4f}")
        if step % args.save_every == 0 or step == final_step:
            validation_loss = evaluate(model, validation_stream, args.sequence_length)
            torch.save({
                "step": step,
                "config": config.to_dict(),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }, state_path)
            torch.save(model.state_dict(), output / "model.pt")
            (output / "config.json").write_text(
                json.dumps(config.to_dict(), indent=2), encoding="utf-8"
            )
            print(f"checkpoint step={step} validation_loss={validation_loss:.4f}")

    manifest = {
        "architecture": "ASTRAForCausalLM",
        "tokenizer": "UTF-8 byte-level; vocabulary 259",
        "training_from_scratch": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpus_file_count": len(usable),
        "training_file_count": len(training_docs),
        "validation_file_count": len(validation_docs),
        "corpus_files": [
            {"relative_path": str(path.relative_to(corpus_dir)), "sha256": sha256_file(path)}
            for path, _ in usable
        ],
        "training_tokens": len(train_stream),
        "validation_tokens": len(validation_stream),
        "steps_this_run": args.steps,
        "total_steps": final_step,
        "sequence_length": args.sequence_length,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "architecture": config.to_dict(),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "warmup_steps": args.warmup_steps,
        "gradient_accumulation": args.grad_accumulation,
        "validation_ratio": args.validation_ratio,
        "seed": args.seed,
        "warning": "Experimental base model; validation loss is not proof of assistant quality. Evaluate, instruction-tune and safety-test before use.",
    }
    (output / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Saved ASTRA Native checkpoint to {output}")


if __name__ == "__main__":
    main()
