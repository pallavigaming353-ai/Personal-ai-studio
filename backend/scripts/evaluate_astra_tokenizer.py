"""Evaluate ASTRA's byte-fallback BPE against byte-level tokenization.

This is a local-only tokenizer diagnostic. It requires an approved corpus, fits
BPE only on bounded training text, and measures exact round-trip and token
fertility on a separate bounded validation sample. Unicode script groups are
not language identification.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from app.native_model import ASTRABPETokenizer, ByteTokenizer
from scripts.prepare_astra_corpus import script_counts


def bounded_documents(directory: Path, max_chars: int, max_documents: int):
    """Read a deterministic prefix of sorted documents under strict caps."""
    if max_chars < 1 or max_documents < 1:
        raise ValueError("sample limits must be positive")
    selected = []
    total_chars = 0
    for path in sorted(directory.rglob("*.txt")):
        if not path.is_file() or len(selected) >= max_documents or total_chars >= max_chars:
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        remaining = max_chars - total_chars
        text = text[:remaining]
        if not text:
            break
        selected.append((path, text))
        total_chars += len(text)
    if not selected:
        raise ValueError(f"No usable text documents found under {directory}")
    return selected


def measure_tokenizer(tokenizer, documents):
    """Measure compression, exact round-trip, and dominant-script token fertility."""
    total_chars = 0
    total_bytes = 0
    total_tokens = 0
    exact_round_trips = 0
    replacement_characters = 0
    groups = defaultdict(lambda: {"documents": 0, "characters": 0, "utf8_bytes": 0, "tokens": 0})
    for _, text in documents:
        ids = tokenizer.encode(text, add_special_tokens=False)
        decoded = tokenizer.decode(ids)
        char_count = len(text)
        byte_count = len(text.encode("utf-8"))
        token_count = len(ids)
        total_chars += char_count
        total_bytes += byte_count
        total_tokens += token_count
        exact_round_trips += int(decoded == text)
        replacement_characters += decoded.count("\ufffd")
        counts = script_counts(text)
        dominant = max(counts, key=counts.get) if counts else "other"
        group = groups[dominant]
        group["documents"] += 1
        group["characters"] += char_count
        group["utf8_bytes"] += byte_count
        group["tokens"] += token_count

    return {
        "documents": len(documents),
        "characters": total_chars,
        "utf8_bytes": total_bytes,
        "tokens": total_tokens,
        "tokens_per_character": total_tokens / max(total_chars, 1),
        "utf8_bytes_per_token": total_bytes / max(total_tokens, 1),
        "round_trip_exact_documents": exact_round_trips,
        "round_trip_exact": exact_round_trips == len(documents),
        "replacement_character_count": replacement_characters,
        "dominant_unicode_script_groups": {
            key: {
                **value,
                "tokens_per_character": value["tokens"] / max(value["characters"], 1),
                "utf8_bytes_per_token": value["utf8_bytes"] / max(value["tokens"], 1),
            }
            for key, value in sorted(groups.items())
        },
    }


def run_evaluation(corpus_dir: Path, vocab_size: int, max_train_chars: int,
                   max_eval_chars: int, max_documents: int):
    # Import the training module only when evaluating a real approved corpus;
    # this keeps tokenizer unit tests usable without the optional PyTorch extra.
    from scripts.train_astra_native import (
        sha256_file,
        verify_prepared_manifest,
        verify_quality_approval,
    )

    verify_prepared_manifest(corpus_dir)
    quality = verify_quality_approval(corpus_dir)

    train_docs = bounded_documents(corpus_dir / "train", max_train_chars, max_documents)
    validation_docs = bounded_documents(corpus_dir / "validation", max_eval_chars, max_documents)
    started = time.perf_counter()
    bpe = ASTRABPETokenizer.train(
        (text for _, text in train_docs),
        vocab_size=vocab_size,
    )
    fit_seconds = time.perf_counter() - started

    byte_started = time.perf_counter()
    byte_metrics = measure_tokenizer(ByteTokenizer(), validation_docs)
    byte_eval_seconds = time.perf_counter() - byte_started

    bpe_started = time.perf_counter()
    bpe_metrics = measure_tokenizer(bpe, validation_docs)
    bpe_eval_seconds = time.perf_counter() - bpe_started

    return {
        "format": "astra-tokenizer-evaluation-v1",
        "corpus_prepared_manifest_sha256": sha256_file(corpus_dir / "prepared_manifest.json"),
        "corpus_quality_report_sha256": sha256_file(corpus_dir / "quality_report.json"),
        "corpus_quality_status": quality["status"],
        "tokenizer_fit": {
            "algorithm": "ASTRA byte-fallback BPE",
            "vocab_size_requested": vocab_size,
            "vocab_size_actual": bpe.vocab_size,
            "training_documents_sampled": len(train_docs),
            "training_characters_sampled": sum(len(text) for _, text in train_docs),
            "fit_seconds": fit_seconds,
        },
        "held_out_validation_sample": {
            "documents": len(validation_docs),
            "characters": sum(len(text) for _, text in validation_docs),
            "selection": "sorted-path deterministic bounded prefix; separate validation split",
        },
        "validation_metrics": {
            "byte_tokenizer": {**byte_metrics, "evaluation_seconds": byte_eval_seconds},
            "astra_bpe": {**bpe_metrics, "evaluation_seconds": bpe_eval_seconds},
            "bpe_token_reduction_vs_byte_percent": (
                100.0 * (1.0 - bpe_metrics["tokens"] / max(byte_metrics["tokens"], 1))
            ),
        },
        "interpretation": [
            "Lower tokens per character indicates shorter token sequences on this sample; it does not establish language-model quality.",
            "Exact round-trip and zero replacement characters are required tokenizer integrity checks.",
            "Dominant Unicode script groups are not language identification; Latin script includes English and possible code-mixed text.",
            "This bounded tokenizer fit is diagnostic. The training script currently fits its own tokenizer from the full training split.",
        ],
        "release_decision": "HUMAN_REVIEW_REQUIRED",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="Approved prepared corpus directory")
    parser.add_argument("--output", default="astra-tokenizer-evaluation.json")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--max-train-chars", type=int, default=50000)
    parser.add_argument("--max-eval-chars", type=int, default=12000)
    parser.add_argument("--max-documents", type=int, default=256)
    args = parser.parse_args()
    if args.vocab_size < 259:
        parser.error("--vocab-size must be at least 259")
    if min(args.max_train_chars, args.max_eval_chars, args.max_documents) < 1:
        parser.error("sample limits must be positive")

    corpus_dir = Path(args.corpus).expanduser().resolve()
    try:
        report = run_evaluation(
            corpus_dir, args.vocab_size, args.max_train_chars,
            args.max_eval_chars, args.max_documents,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved tokenizer evaluation: {output}")


if __name__ == "__main__":
    main()
