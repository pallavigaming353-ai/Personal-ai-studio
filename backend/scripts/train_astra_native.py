"""Train ASTRA Native from a local plain-text corpus; no API or external model."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

try:
    import torch
except ImportError as exc:
    raise SystemExit("Install the local-model extra: pip install -e '.[local-model]'") from exc

from app.native_model import ASTRAConfig, ASTRAForCausalLM, ByteTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", required=True, help="Folder containing licensed .txt files")
    parser.add_argument("--output", default="../workspaces/astra-native")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or not 32 <= args.sequence_length <= 512:
        parser.error("steps/batch-size must be positive and sequence-length must be 32..512")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    corpus_dir = Path(args.corpus)
    texts = [p.read_text(encoding="utf-8", errors="replace") for p in corpus_dir.rglob("*.txt")]
    texts = [text.strip() for text in texts if len(text.strip()) >= args.sequence_length]
    if not texts:
        parser.error("No usable .txt corpus found. Supply legally usable text files.")
    tokenizer = ByteTokenizer()
    token_stream = torch.tensor(
        [token for text in texts for token in tokenizer.encode(text, add_special_tokens=False)],
        dtype=torch.long,
    )
    if len(token_stream) < args.sequence_length + 2:
        parser.error("Combined corpus is too small for the selected sequence length")

    config = ASTRAConfig(max_seq_len=args.sequence_length)
    model = ASTRAForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    model.train()
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, len(token_stream) - args.sequence_length - 1,
                               (args.batch_size,))
        batch = torch.stack([token_stream[start:start + args.sequence_length]
                             for start in starts])
        optimizer.zero_grad(set_to_none=True)
        loss = model(batch, labels=batch)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            print(f"step={step}/{args.steps} loss={loss.item():.4f}")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    torch.save(model.state_dict(), output / "model.pt")
    (output / "training_manifest.json").write_text(json.dumps({
        "architecture": "ASTRAForCausalLM",
        "tokenizer": "UTF-8 byte-level; vocabulary 259",
        "training_from_scratch": True,
        "corpus_files": len(texts),
        "corpus_tokens": len(token_stream),
        "steps": args.steps,
        "sequence_length": args.sequence_length,
        "seed": args.seed,
        "warning": "Experimental base model; evaluate and instruction-tune before assistant use.",
    }, indent=2), encoding="utf-8")
    print(f"Saved ASTRA Native checkpoint to {output.resolve()}")


if __name__ == "__main__":
    main()
