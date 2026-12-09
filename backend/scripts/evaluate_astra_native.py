"""Evaluate an ASTRA Native checkpoint on its exact held-out corpus.

This evaluator is local-only. It verifies checkpoint/corpus provenance, reports
supervised-token-weighted loss and perplexity by dominant Unicode script, and
optionally runs operator-authored prompt checks. Script labels are not language IDs.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    import torch
except ImportError as exc:
    raise SystemExit("Install the local-model extra: pip install -e '.[local-model]'") from exc

from app.native_model import BOS_ID, load_native_model, _sha256
from scripts.prepare_astra_corpus import script_counts
from scripts.train_astra_native import (
    encode_document,
    verify_prepared_manifest,
    verify_quality_approval,
)


def _dominant_script(text: str) -> str:
    counts = script_counts(text)
    return max(counts, key=counts.get) if counts else "other"


def _safe_perplexity(loss: float):
    return math.exp(loss) if loss < 80 else None


def build_prompt_input_ids(tokenizer, prompt: str, max_seq_len: int, device):
    """Encode an inference prompt with BOS only, preserving BOS when truncating."""
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
    max_prompt_tokens = max(0, max_seq_len - 1)
    if len(prompt_tokens) > max_prompt_tokens:
        prompt_tokens = prompt_tokens[-max_prompt_tokens:] if max_prompt_tokens else []
    return torch.tensor([[BOS_ID] + prompt_tokens], dtype=torch.long, device=device)


@torch.inference_mode()
def evaluate_document(model, token_ids, target_ids, sequence_length: int):
    """Return summed NLL and supervised-token count without crossing documents."""
    total_nll = 0.0
    total_tokens = 0
    start = 0
    while start < len(token_ids) - 1:
        end = min(start + sequence_length, len(token_ids))
        if end - start < 2:
            break
        inputs = torch.tensor([token_ids[start:end]], dtype=torch.long)
        labels = torch.tensor([target_ids[start:end]], dtype=torch.long)
        supervised = int((labels[:, 1:] != -100).sum().item())
        if supervised:
            result = model(inputs, labels=labels)
            loss = result.get("loss")
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("Non-finite or missing evaluation loss")
            total_nll += float(loss.item()) * supervised
            total_tokens += supervised
        if end == len(token_ids):
            break
        start = end - 1
    return total_nll, total_tokens


def verify_evaluation_corpus(corpus_dir: Path, model_dir: Path):
    prepared = verify_prepared_manifest(corpus_dir)
    quality = verify_quality_approval(corpus_dir)
    training_path = model_dir / "training_manifest.json"
    if not training_path.is_file():
        raise ValueError("Checkpoint has no training_manifest.json; retrain with the provenance-enabled trainer")
    training = json.loads(training_path.read_text(encoding="utf-8"))
    checkpoint_manifest_path = model_dir / "checkpoint_manifest.json"
    checkpoint_manifest = json.loads(checkpoint_manifest_path.read_text(encoding="utf-8"))
    if checkpoint_manifest.get("training_manifest_sha256") != _sha256(training_path):
        raise ValueError("Training provenance manifest failed checkpoint SHA-256 binding")
    prepared_hash = _sha256(corpus_dir / "prepared_manifest.json")
    quality_hash = _sha256(corpus_dir / "quality_report.json")
    if training.get("prepared_manifest_sha256") != prepared_hash:
        raise ValueError("Evaluation corpus prepared_manifest.json does not match the checkpoint training provenance")
    if training.get("quality_report_sha256") != quality_hash:
        raise ValueError("Evaluation corpus quality_report.json does not match the checkpoint training provenance")
    recorded = {
        item["relative_path"]: item["sha256"]
        for item in training.get("corpus_files", [])
        if isinstance(item, dict) and "relative_path" in item and "sha256" in item
    }
    validation_dir = corpus_dir / "validation"
    current = {
        path.relative_to(corpus_dir).as_posix(): _sha256(path)
        for path in sorted(validation_dir.rglob("*.txt")) if path.is_file()
    }
    expected = {name: digest for name, digest in recorded.items() if name.startswith("validation/")}
    if not expected or current != expected:
        raise ValueError("Held-out validation files differ from the checkpoint's recorded corpus hashes")
    return prepared, quality, training


def run_prompt_cases(model, tokenizer, cases_path: Path, max_new_tokens: int):
    results = []
    total_expected = 0
    matched_expected = 0
    total_forbidden = 0
    matched_forbidden = 0
    for line_number, raw in enumerate(cases_path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            case = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{cases_path}:{line_number}: invalid JSONL: {exc.msg}") from exc
        if not isinstance(case, dict) or not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            raise ValueError(f"{cases_path}:{line_number}: each case requires a non-empty prompt")
        expected = case.get("expected_contains", [])
        forbidden = case.get("forbidden_contains", [])
        if not isinstance(expected, list) or not all(isinstance(x, str) for x in expected):
            raise ValueError(f"{cases_path}:{line_number}: expected_contains must be a string list")
        if not isinstance(forbidden, list) or not all(isinstance(x, str) for x in forbidden):
            raise ValueError(f"{cases_path}:{line_number}: forbidden_contains must be a string list")
        model_device = next(model.parameters()).device if hasattr(model, "parameters") else torch.device("cpu")
        input_ids = build_prompt_input_ids(
            tokenizer, case["prompt"], model.config.max_seq_len, model_device
        )
        generated = model.generate(
            input_ids, max_new_tokens=max_new_tokens, temperature=0,
            top_k=0, top_p=1.0, repetition_penalty=1.0,
        )
        completion = tokenizer.decode(generated[0, input_ids.shape[1]:].tolist())
        expected_hits = [needle for needle in expected if needle in completion]
        forbidden_hits = [needle for needle in forbidden if needle in completion]
        total_expected += len(expected)
        matched_expected += len(expected_hits)
        total_forbidden += len(forbidden)
        matched_forbidden += len(forbidden_hits)
        results.append({
            "id": str(case.get("id", line_number)),
            "expected_count": len(expected),
            "expected_hits": expected_hits,
            "forbidden_count": len(forbidden),
            "forbidden_hits": forbidden_hits,
            "completion": completion,
            "replacement_character_present": "\ufffd" in completion,
        })
    if not results:
        raise ValueError("Prompt case file contains no usable cases")
    return {
        "case_count": len(results),
        "expected_phrase_recall": matched_expected / total_expected if total_expected else None,
        "forbidden_phrase_rate": matched_forbidden / total_forbidden if total_forbidden else None,
        "cases": results,
        "limitation": "Substring checks are operator-authored smoke tests, not a validated reasoning, factuality, safety or instruction-following benchmark.",
    }


def run_human_review_benchmark(model, tokenizer, max_new_tokens: int):
    """Capture answers for independent review; never ask the model to grade itself."""
    from app.evaluation import benchmark_manifest

    manifest = benchmark_manifest()
    captured = []
    for case in manifest["cases"]:
        model_device = next(model.parameters()).device if hasattr(model, "parameters") else torch.device("cpu")
        input_ids = build_prompt_input_ids(
            tokenizer, case["prompt"], model.config.max_seq_len, model_device
        )
        generated = model.generate(
            input_ids, max_new_tokens=max_new_tokens, temperature=0,
            top_k=0, top_p=1.0, repetition_penalty=1.0,
        )
        completion = tokenizer.decode(generated[0, input_ids.shape[1]:].tolist())
        captured.append({
            "case_id": case["case_id"],
            "category": case["category"],
            "title": case["title"],
            "prompt": case["prompt"],
            "completion": completion,
            "human_review_criteria": case["criteria"],
            "review": {
                "reviewer": None,
                "criterion_results": None,
                "notes": None,
                "status": "NOT_REVIEWED",
            },
        })
    return {
        "benchmark_version": manifest["benchmark_version"],
        "scoring_method": "human_review",
        "self_grading": False,
        "case_count": len(captured),
        "cases": captured,
        "limitation": "Answers require independent human review against the listed criteria. No automated score is claimed.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="ASTRA Native checkpoint directory")
    parser.add_argument("--corpus", required=True, help="Exact approved prepared corpus used for training")
    parser.add_argument("--output", default="astra_evaluation_report.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cases", help="Optional operator-authored prompt-check JSONL")
    parser.add_argument("--human-review-benchmark", action="store_true", help="Generate answers for the built-in benchmark and save human-review scorecards; no self-grading")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    model_dir = Path(args.model).expanduser().resolve()
    corpus_dir = Path(args.corpus).expanduser().resolve()
    prepared, quality, training = verify_evaluation_corpus(corpus_dir, model_dir)
    model, tokenizer = load_native_model(model_dir, device=args.device)
    model.eval()

    validation_files = sorted(path for path in (corpus_dir / "validation").rglob("*.txt") if path.is_file())
    script_totals = defaultdict(lambda: {"nll": 0.0, "tokens": 0, "documents": 0})
    total_nll = 0.0
    total_tokens = 0
    sequence_length = model.config.max_seq_len
    for path in validation_files:
        text = path.read_text(encoding="utf-8", errors="strict").strip()
        token_ids, target_ids = encode_document(text, tokenizer)
        nll, token_count = evaluate_document(model, token_ids, target_ids, sequence_length)
        if token_count == 0:
            continue
        script = _dominant_script(text)
        script_totals[script]["nll"] += nll
        script_totals[script]["tokens"] += token_count
        script_totals[script]["documents"] += 1
        total_nll += nll
        total_tokens += token_count
    if total_tokens == 0:
        raise ValueError("No supervised targets found in the held-out validation corpus")

    average_loss = total_nll / total_tokens
    report = {
        "format": "astra-native-evaluation-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(model_dir),
        "checkpoint_weights_sha256": _sha256(model_dir / "model.pt"),
        "training_manifest_sha256": _sha256(model_dir / "training_manifest.json"),
        "prepared_manifest_sha256": _sha256(corpus_dir / "prepared_manifest.json"),
        "quality_report_sha256": _sha256(corpus_dir / "quality_report.json"),
        "checkpoint_training_step": training.get("selected_checkpoint_step"),
        "latest_training_step": training.get("latest_training_step", training.get("total_steps")),
        "validation": {
            "documents": sum(item["documents"] for item in script_totals.values()),
            "supervised_tokens": total_tokens,
            "mean_cross_entropy": average_loss,
            "perplexity": _safe_perplexity(average_loss),
            "by_dominant_unicode_script": {
                name: {
                    "documents": values["documents"],
                    "supervised_tokens": values["tokens"],
                    "mean_cross_entropy": values["nll"] / values["tokens"],
                    "perplexity": _safe_perplexity(values["nll"] / values["tokens"]),
                }
                for name, values in sorted(script_totals.items())
            },
        },
        "quality_gate_status": quality.get("status"),
        "limitations": [
            "Dominant Unicode script is not language identification or a measure of language proficiency.",
            "Perplexity measures next-token prediction on this held-out corpus; it does not establish factuality, reasoning, safety or usefulness.",
            "The corpus quality report and rights attestation are operator-provided and do not constitute legal verification.",
        ],
    }
    if args.cases:
        report["prompt_checks"] = run_prompt_cases(
            model, tokenizer, Path(args.cases).expanduser().resolve(), args.max_new_tokens
        )
    if args.human_review_benchmark:
        report["human_review_benchmark"] = run_human_review_benchmark(
            model, tokenizer, args.max_new_tokens
        )
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(output_path)
    print(json.dumps({
        "report": str(output_path),
        "validation_documents": report["validation"]["documents"],
        "supervised_tokens": total_tokens,
        "mean_cross_entropy": average_loss,
        "perplexity": report["validation"]["perplexity"],
        "script_groups": sorted(script_totals),
        "prompt_checks": report.get("prompt_checks", {}).get("case_count", 0),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
