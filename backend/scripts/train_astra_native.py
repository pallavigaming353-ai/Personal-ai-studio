"""Train or resume ASTRA Native from a local, licensed plain-text corpus.

The script never uploads corpus data. Checkpoints and manifests stay in --output.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import json
import os
import random
import shutil
import tempfile
import re
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import torch
except ImportError as exc:
    raise SystemExit("Install the local-model extra: pip install -e '.[local-model]'") from exc

from app.native_model import (ASTRAConfig, ASTRAForCausalLM, ASTRABPETokenizer, BYTE_VOCAB_SIZE, ByteTokenizer, _sha256, CHECKPOINT_FORMAT_VERSION)


def atomic_torch_save(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_copy_file(source: Path, destination: Path):
    """Atomically copy a checkpoint without loading its tensor state into RAM."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as target, source.open("rb") as original:
            shutil.copyfileobj(original, target, length=1024 * 1024)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def promote_best_checkpoint(output: Path) -> dict:
    """Make the lowest-validation-loss checkpoint the inference artifact."""
    weights_path = output / "best_model.pt"
    selection_path = output / "best_model_manifest.json"
    if not weights_path.is_file() or not selection_path.is_file():
        raise RuntimeError(
            "No finite best-validation checkpoint was produced; refusing to publish model.pt"
        )
    try:
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        step = int(selection["step"])
        validation_loss = float(selection["validation_loss"])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Best-checkpoint selection manifest is invalid: {exc}") from exc
    if step < 1 or not math.isfinite(validation_loss):
        raise RuntimeError("Best-checkpoint selection metadata is invalid")
    atomic_copy_file(weights_path, output / "model.pt")
    return {
        "selected_checkpoint": "best_model.pt",
        "selected_step": step,
        "selected_validation_loss": validation_loss,
        "selected_weights_sha256": sha256_file(output / "model.pt"),
    }


def atomic_write_json(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_batch(stream: torch.Tensor, labels: torch.Tensor, batch_size: int, sequence_length: int,
                 document_spans: list[tuple[int, int]] | None = None,
                 script_buckets: dict[str, list[int]] | None = None):
    """Sample within document boundaries; optionally balance dominant Unicode scripts."""
    if document_spans:
        usable = [index for index, (start, end) in enumerate(document_spans)
                  if end - start > sequence_length + 1]
        if not usable:
            raise ValueError("No document is long enough for the requested sequence length")
        buckets = {name: [index for index in indices if index in usable]
                   for name, indices in (script_buckets or {}).items()}
        buckets = {name: indices for name, indices in buckets.items() if indices}
        starts = []
        for _ in range(batch_size):
            if buckets:
                names = sorted(buckets)
                selected_script = names[int(torch.randint(0, len(names), (1,)).item())]
                doc_index = buckets[selected_script][int(torch.randint(0, len(buckets[selected_script]), (1,)).item())]
            else:
                doc_index = usable[int(torch.randint(0, len(usable), (1,)).item())]
            doc_start, doc_end = document_spans[doc_index]
            max_start = doc_end - sequence_length - 1
            found = None
            for _attempt in range(100):
                candidate = int(torch.randint(doc_start, max_start + 1, (1,)).item())
                if torch.any(labels[candidate + 1:candidate + sequence_length + 1] != -100):
                    found = candidate
                    break
            if found is None:
                raise ValueError("Could not sample supervised targets within a document")
            starts.append(found)
    else:
        max_start = len(stream) - sequence_length - 1
        starts = []
        attempts = 0
        while len(starts) < batch_size and attempts < batch_size * 100:
            start = int(torch.randint(0, max_start + 1, (1,)).item())
            if torch.any(labels[start + 1:start + sequence_length + 1] != -100):
                starts.append(start)
            attempts += 1
        if len(starts) != batch_size:
            raise ValueError("Not enough assistant-target tokens to sample a training batch")
    x = torch.stack([stream[start:start + sequence_length] for start in starts])
    y = torch.stack([labels[start:start + sequence_length] for start in starts])
    return x, y


def make_mapped_stream(documents, tokenizer, cache_path: Path):
    """Tokenize documents to an int64 disk cache and return read-only memory-mapped tensors."""
    from array import array
    if array("q").itemsize != 8:
        raise RuntimeError("ASTRA token cache requires 64-bit signed integers")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    token_path = cache_path.with_suffix(".tokens.bin")
    target_path = cache_path.with_suffix(".targets.bin")
    spans, script_buckets = [], {}
    token_count = 0
    with token_path.open("wb") as token_file, target_path.open("wb") as target_file:
        for document_index, (_, text) in enumerate(documents):
            ids, target_ids = encode_document(text, tokenizer)
            if len(ids) != len(target_ids):
                raise RuntimeError("Token/target length mismatch while building cache")
            start = token_count
            token_array, target_array = array("q", ids), array("q", target_ids)
            token_array.tofile(token_file)
            target_array.tofile(target_file)
            token_count += len(ids)
            spans.append((start, token_count))
            from scripts.prepare_astra_corpus import script_counts
            counts = script_counts(text)
            dominant = max(counts, key=counts.get) if counts else "other"
            script_buckets.setdefault(dominant, []).append(document_index)
        token_file.flush()
        target_file.flush()
        os.fsync(token_file.fileno())
        os.fsync(target_file.fileno())
    if token_count == 0:
        raise ValueError("Tokenized corpus is empty")
    tokens = torch.from_file(str(token_path), shared=False, size=token_count, dtype=torch.long)
    targets = torch.from_file(str(target_path), shared=False, size=token_count, dtype=torch.long)
    return tokens, targets, spans, script_buckets


def learning_rate_at_step(step: int, total_steps: int, base_lr: float,
                          warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    """Linear warmup followed by cosine decay to a configurable floor."""
    if total_steps < 1 or step < 1 or step > total_steps:
        raise ValueError("Invalid scheduler step")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be between 0 and 1")
    if warmup_steps and step <= warmup_steps:
        return base_lr * step / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))

def accumulation_window(step: int, start_step: int, final_step: int, accumulation: int):
    """Return the start and size of the accumulation window containing step."""
    if accumulation < 1 or not start_step < step <= final_step:
        raise ValueError("Invalid training step or gradient accumulation")
    window_start = start_step + ((step - start_step - 1) // accumulation) * accumulation + 1
    window_size = min(accumulation, final_step - window_start + 1)
    return window_start, window_size


def encode_document(text: str, tokenizer: ByteTokenizer):
    """Encode role-marked text; compute loss only on assistant content and its EOS."""
    matches = list(re.finditer(r"(?m)^<\|(system|user|assistant)\|>\n", text))
    if not matches:
        # Plain-text corpora remain supported as base-model pretraining data.
        ids = tokenizer.encode(text)
        return ids, ids.copy()
    token_ids = [257]
    target_ids = [-100]
    for index, match in enumerate(matches):
        role = match.group(1)
        header = match.group(0)
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        content = text[match.end():end]
        header_ids = tokenizer.encode(header, add_special_tokens=False)
        content_ids = tokenizer.encode(content, add_special_tokens=False)
        token_ids.extend(header_ids)
        target_ids.extend([-100] * len(header_ids))
        token_ids.extend(content_ids)
        target_ids.extend(content_ids if role == "assistant" else [-100] * len(content_ids))
        if role == "assistant":
            token_ids.append(258)
            target_ids.append(258)
    return token_ids, target_ids


def make_stream(documents, tokenizer):
    tokens, targets = [], []
    for _, text in documents:
        ids, labels = encode_document(text, tokenizer)
        tokens.extend(ids)
        targets.extend(labels)
    return torch.tensor(tokens, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


def resolve_training_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if requested == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise ValueError("MPS requested but unavailable")
    return torch.device(requested)


def precision_settings(device: torch.device, precision: str):
    if precision == "fp32":
        return None, False
    if precision == "fp16":
        if device.type != "cuda":
            raise ValueError("FP16 training is currently supported only on CUDA")
        return torch.float16, True
    if precision == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 requested but this CUDA device does not report BF16 support")
        if device.type not in {"cuda", "cpu"}:
            raise ValueError("BF16 training is currently supported only on CUDA or CPU")
        return torch.bfloat16, False
    raise ValueError("Unsupported precision")


def autocast_context(device: torch.device, dtype):
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None)


@torch.no_grad()
def evaluate(model, stream: torch.Tensor, targets: torch.Tensor, sequence_length: int,
             batches: int = 8, document_spans=None, script_buckets=None,
             device: torch.device | None = None, autocast_dtype=None) -> float:
    if len(stream) <= sequence_length + 1:
        return float("nan")
    was_training = model.training
    model.eval()
    losses = []
    target_device = device or next(model.parameters()).device
    for _ in range(batches):
        batch, labels = sample_batch(stream, targets, 1, sequence_length, document_spans, script_buckets)
        batch, labels = batch.to(target_device), labels.to(target_device)
        with autocast_context(target_device, autocast_dtype):
            loss = model(batch, labels=labels)["loss"]
        losses.append(float(loss.float().item()))
    if was_training:
        model.train()
    return sum(losses) / len(losses)


def verify_quality_approval(corpus_dir: Path) -> dict:
    """Require a clean, rights-attested quality report tied to this exact manifest."""
    report_path = corpus_dir / "quality_report.json"
    if not report_path.is_file():
        raise ValueError("Prepared corpus has no quality_report.json; run audit_astra_corpus.py first")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read corpus quality report: {exc}") from exc
    manifest_path = corpus_dir / "prepared_manifest.json"
    expected_manifest_hash = sha256_file(manifest_path)
    if report.get("format") != "astra-corpus-quality-report-v1":
        raise ValueError("Unsupported corpus quality report format")
    if report.get("prepared_manifest_sha256") != expected_manifest_hash:
        raise ValueError("Corpus quality report does not match the current prepared manifest; rerun audit")
    if report.get("status") != "APPROVED" or not report.get("rights_attested_by_operator"):
        raise ValueError("Corpus quality report is not APPROVED; resolve blockers and attest training rights")
    if report.get("blockers"):
        raise ValueError("Corpus quality report contains blockers; rerun audit after resolving them")
    return report


def verify_prepared_manifest(corpus_dir: Path) -> dict:
    """Verify the deterministic prepared-corpus manifest before training."""
    manifest_path = corpus_dir / "prepared_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Prepared corpus is missing prepared_manifest.json; rerun prepare_astra_corpus.py")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read prepared corpus manifest: {exc}") from exc
    if manifest.get("format") != "astra-prepared-corpus-v1":
        raise ValueError("Unsupported prepared corpus manifest format")
    entries = manifest.get("prepared_files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Prepared corpus manifest has no file hashes")
    expected = {}
    for item in entries:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise ValueError("Prepared corpus manifest contains an invalid file entry")
        relative = Path(item["path"])
        if not relative.parts or relative.is_absolute() or ".." in relative.parts or relative.parts[0] not in {"train", "validation"}:
            raise ValueError("Prepared corpus manifest contains an unsafe file path")
        if relative in expected or not isinstance(item.get("sha256"), str):
            raise ValueError("Prepared corpus manifest contains duplicate or invalid file metadata")
        expected[relative] = item["sha256"]
    actual = {
        path.relative_to(corpus_dir)
        for split in ("train", "validation")
        for path in (corpus_dir / split).rglob("*.txt")
        if path.is_file()
    }
    if actual != set(expected):
        raise ValueError("Prepared corpus files differ from the manifest; rerun corpus preparation")
    document_hashes = set()
    for relative, expected_hash in expected.items():
        path = corpus_dir / relative
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise ValueError(f"Prepared corpus SHA-256 mismatch: {relative.as_posix()}")
        content_hash = hashlib.sha256(path.read_text(encoding="utf-8").strip().encode("utf-8")).hexdigest()
        if content_hash in document_hashes:
            raise ValueError("Duplicate document detected across prepared corpus files")
        document_hashes.add(content_hash)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="Folder containing licensed .txt files")
    parser.add_argument("--output", default=os.environ.get("ASTRA_NATIVE_MODEL_DIR", "../workspaces/astra-native"), help="Checkpoint output directory; defaults to ASTRA_NATIVE_MODEL_DIR or ../workspaces/astra-native")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--d-model", type=int, default=128, help="Transformer width; larger models need more RAM and CPU time")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2, help="Grouped-query attention KV heads; must divide --heads")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=25)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--script-balanced-sampling", action="store_true", help="Sample dominant Unicode-script groups evenly; this is not language identification")
    parser.add_argument("--grad-accumulation", type=int, default=1)
    parser.add_argument("--tokenizer", choices=("bpe", "byte"), default="bpe", help="ASTRA-owned byte-fallback BPE tokenizer by default; byte mode is for compatibility and smoke tests")
    parser.add_argument("--tokenizer-vocab-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true", help="Resume model and optimizer from training_state.pt")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32",
                        help="Mixed precision is opt-in; FP16 is CUDA-only and BF16 is CUDA/CPU")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Trade extra compute for lower activation memory during training")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or not 32 <= args.sequence_length <= 512:
        parser.error("steps/batch-size must be positive and sequence-length must be 32..512")
    if args.d_model < 32 or args.layers < 1 or args.heads < 1 or args.d_model % args.heads or args.kv_heads < 1 or args.heads % args.kv_heads:
        parser.error("d-model must be >=32 and divisible by positive heads; layers must be positive")
    if not 0 <= args.dropout < 1 or args.warmup_steps < 0 or args.grad_accumulation < 1:
        parser.error("invalid dropout, warmup-steps or grad-accumulation")
    if not 0.0 <= args.min_lr_ratio <= 1.0 or args.weight_decay < 0 or args.grad_clip <= 0:
        parser.error("invalid min-lr-ratio, weight-decay or grad-clip")
    if args.eval_every < 1 or args.eval_batches < 1:
        parser.error("eval-every and eval-batches must be positive")
    if not 0.05 <= args.validation_ratio <= 0.4 or args.save_every < 1:
        parser.error("validation-ratio must be 0.05..0.4 and save-every must be positive")
    try:
        device = resolve_training_device(args.device)
        autocast_dtype, use_scaler = precision_settings(device, args.precision)
    except ValueError as exc:
        parser.error(str(exc))

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    corpus_dir = Path(args.corpus).expanduser().resolve()
    if not corpus_dir.is_dir():
        parser.error("Corpus directory does not exist")
    train_dir, validation_dir = corpus_dir / "train", corpus_dir / "validation"
    prepared_layout = train_dir.is_dir() and validation_dir.is_dir()
    if prepared_layout:
        try:
            prepared_manifest = verify_prepared_manifest(corpus_dir)
            quality_report = verify_quality_approval(corpus_dir)
        except ValueError as exc:
            parser.error(str(exc))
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
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        # A fresh run must never accidentally promote a stale checkpoint from an older run.
        for stale_path in (output / "best_model.pt", output / "best_model_manifest.json"):
            stale_path.unlink(missing_ok=True)
    bpe_tokenizer_path = output / "astra_bpe.json"
    if args.tokenizer == "bpe":
        if args.tokenizer_vocab_size < BYTE_VOCAB_SIZE:
            parser.error("ASTRA BPE vocabulary must be at least 259")
        if args.resume:
            if not bpe_tokenizer_path.is_file():
                parser.error("Cannot resume ASTRA BPE training: astra_bpe.json is missing")
            tokenizer = ASTRABPETokenizer.load(bpe_tokenizer_path)
        else:
            tokenizer = ASTRABPETokenizer.train(
                (text for _, text in training_docs),
                vocab_size=args.tokenizer_vocab_size,
            )
            tokenizer.save(bpe_tokenizer_path)
    else:
        tokenizer = ByteTokenizer()
    if args.resume and (output / "checkpoint_manifest.json").is_file():
        previous = json.loads((output / "checkpoint_manifest.json").read_text(encoding="utf-8"))
        if previous.get("tokenizer", {}).get("type") != args.tokenizer:
            parser.error("Cannot resume with a different tokenizer type")
        if args.tokenizer == "bpe" and previous["tokenizer"].get("sha256") != _sha256(bpe_tokenizer_path):
            parser.error("Tokenizer changed since checkpoint; refusing incompatible resume")
    cache_dir = output / "token_cache"
    train_stream, train_targets, train_spans, train_script_buckets = make_mapped_stream(training_docs, tokenizer, cache_dir / "train")
    validation_stream, validation_targets, validation_spans, validation_script_buckets = make_mapped_stream(validation_docs, tokenizer, cache_dir / "validation")
    if not args.script_balanced_sampling:
        train_script_buckets = None
        validation_script_buckets = None
    if len(train_stream) <= args.sequence_length + 1 or len(validation_stream) <= args.sequence_length + 1:
        parser.error("Training and validation partitions must each exceed sequence-length + 1 tokens")
    if not torch.any(train_targets != -100) or not torch.any(validation_targets != -100):
        parser.error("Both dataset splits must contain assistant targets (or plain-text pretraining documents)")

    config = ASTRAConfig(
        vocab_size=tokenizer.vocab_size, d_model=args.d_model, n_heads=args.heads, n_layers=args.layers,
        max_seq_len=args.sequence_length, dropout=args.dropout, n_kv_heads=args.kv_heads,
    )
    model = ASTRAForCausalLM(config).to(device)
    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    state_path = output / "training_state.pt"
    start_step = 0
    best_validation_loss = float("inf")
    if args.resume:
        if not state_path.is_file():
            parser.error("--resume requested but training_state.pt does not exist")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state.get("config") != config.to_dict():
            parser.error("Checkpoint architecture differs from current sequence-length/config")
        if state.get("precision", "fp32") != args.precision:
            parser.error("Cannot resume with a different precision; use the precision recorded in training_state.pt")
        expected_tokenizer_hash = _sha256(bpe_tokenizer_path) if args.tokenizer == "bpe" else None
        if state.get("tokenizer_type") != args.tokenizer or state.get("tokenizer_sha256") != expected_tokenizer_hash:
            parser.error("Resume tokenizer does not match the saved training state")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        if state.get("rng_state") is not None:
            torch.set_rng_state(state["rng_state"])
        start_step = int(state["step"])
        best_validation_loss = float(state.get("best_validation_loss", float("inf")))

    model.train()
    final_step = start_step + args.steps
    total_optimizer_updates = math.ceil(args.steps / args.grad_accumulation)
    training_started = time.perf_counter()
    tokens_processed = 0
    for step in range(start_step + 1, final_step + 1):
        group_start, group_size = accumulation_window(
            step, start_step, final_step, args.grad_accumulation
        )
        batch, labels = sample_batch(train_stream, train_targets, args.batch_size, args.sequence_length, train_spans, train_script_buckets)
        batch, labels = batch.to(device), labels.to(device)
        tokens_processed += int(batch.numel())
        if step == group_start:
            optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, autocast_dtype):
            loss = model(batch, labels=labels)["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}; checkpoint not advanced")
        scaler.scale(loss / group_size).backward()
        if step == group_start + group_size - 1:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer_update = math.ceil((step - start_step) / args.grad_accumulation)
            scheduled_lr = learning_rate_at_step(optimizer_update, total_optimizer_updates, args.learning_rate, args.warmup_steps, args.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = scheduled_lr
            scaler.step(optimizer)
            scaler.update()

        if step == start_step + 1 or step % 25 == 0:
            elapsed = max(time.perf_counter() - training_started, 1e-9)
            throughput = tokens_processed / elapsed
            print(f"step={step}/{final_step} train_loss={loss.float().item():.4f} "
                  f"tokens_per_second={throughput:.2f} device={device.type} precision={args.precision}")
        should_evaluate = step % args.eval_every == 0 or step == final_step or step % args.save_every == 0
        validation_loss = float("nan")
        if should_evaluate:
            validation_loss = evaluate(model, validation_stream, validation_targets, args.sequence_length,
                                       args.eval_batches, validation_spans, validation_script_buckets,
                                       device=device, autocast_dtype=autocast_dtype)
            print(f"evaluation step={step} validation_loss={validation_loss:.4f}")
            if math.isfinite(validation_loss) and validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                atomic_torch_save(model.state_dict(), output / "best_model.pt")
                atomic_write_json({
                    "step": step,
                    "validation_loss": best_validation_loss,
                    "selection_metric": "lowest_validation_loss",
                    "warning": "Best validation loss is not proof of assistant quality or safety."
                }, output / "best_model_manifest.json")
        if step % args.save_every == 0 or step == final_step:
            atomic_torch_save({
                "step": step,
                "config": config.to_dict(),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "precision": args.precision,
                "tokenizer_type": args.tokenizer,
                "tokenizer_sha256": _sha256(bpe_tokenizer_path) if args.tokenizer == "bpe" else None,
                "rng_state": torch.get_rng_state(),
                "best_validation_loss": best_validation_loss,
            }, state_path)
            atomic_torch_save(model.state_dict(), output / "model.pt")
            atomic_write_json(config.to_dict(), output / "config.json")
            print(f"checkpoint step={step} validation_loss={validation_loss:.4f} best_validation_loss={best_validation_loss:.4f}")

    selected_checkpoint = promote_best_checkpoint(output)

    if args.tokenizer == "bpe":
        tokenizer_manifest = {"type": "astra_bpe", "file": "astra_bpe.json", "sha256": _sha256(bpe_tokenizer_path), "vocab_size": tokenizer.vocab_size}
    else:
        tokenizer_manifest = {"type": "byte", "vocab_size": tokenizer.vocab_size}
    manifest = {
        "architecture": "ASTRAForCausalLM",
        "tokenizer": tokenizer_manifest,
        "loss_masking": "assistant content and assistant EOS only for role-marked JSONL; plain text documents use all-token loss",
        "training_from_scratch": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpus_file_count": len(usable),
        "prepared_manifest_sha256": sha256_file(corpus_dir / "prepared_manifest.json") if prepared_layout else None,
        "quality_report_sha256": sha256_file(corpus_dir / "quality_report.json") if prepared_layout else None,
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
        "warmup_optimizer_updates": args.warmup_steps,
        "optimizer_updates_this_run": total_optimizer_updates,
        "min_lr_ratio": args.min_lr_ratio,
        "weight_decay": args.weight_decay,
        "gradient_clip_norm": args.grad_clip,
        "evaluation_interval": args.eval_every,
        "evaluation_batches": args.eval_batches,
        "script_balanced_sampling": args.script_balanced_sampling,
        "token_cache": "disk-backed int64 memory map; document-bounded sampling",
        "gradient_accumulation": args.grad_accumulation,
        "device": str(device),
        "precision": args.precision,
        "gradient_checkpointing": args.gradient_checkpointing,
        "elapsed_training_seconds": round(time.perf_counter() - training_started, 3),
        "tokens_processed_this_run": tokens_processed,
        "average_training_tokens_per_second": round(tokens_processed / max(time.perf_counter() - training_started, 1e-9), 3),
        "cuda_peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "best_validation_loss": best_validation_loss if math.isfinite(best_validation_loss) else None,
        "selected_checkpoint": selected_checkpoint["selected_checkpoint"],
        "selected_checkpoint_step": selected_checkpoint["selected_step"],
        "selected_checkpoint_validation_loss": selected_checkpoint["selected_validation_loss"],
        "selected_checkpoint_weights_sha256": selected_checkpoint["selected_weights_sha256"],
        "validation_ratio": args.validation_ratio,
        "seed": args.seed,
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "warning": "Experimental first base-model release candidate; validation loss is not proof of assistant quality. Evaluate and safety-test before use.",
    }
    training_manifest_path = output / "training_manifest.json"
    atomic_write_json(manifest, training_manifest_path)
    checkpoint_manifest = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "architecture": config.to_dict(),
        "tokenizer": tokenizer_manifest,
        "weights_sha256": _sha256(output / "model.pt"),
        "training_manifest_sha256": _sha256(training_manifest_path),
        "training_step": selected_checkpoint["selected_step"],
        "latest_training_step": final_step,
        "selection_metric": "lowest_validation_loss",
        "selected_validation_loss": selected_checkpoint["selected_validation_loss"],
    }
    atomic_write_json(checkpoint_manifest, output / "checkpoint_manifest.json")
    print(f"Saved ASTRA Native checkpoint to {output}")


if __name__ == "__main__":
    main()
