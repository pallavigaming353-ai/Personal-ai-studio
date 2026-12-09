"""Run isolated ASTRA tokenizer + CPU training smoke tests on authored synthetic text.

This runner creates all corpus text in a temporary directory, marks only that
self-authored fixture as rights-attested, runs tokenizer diagnostics and a tiny
CPU training job, then verifies checkpoint reload and greedy generation.
It never reads or modifies user datasets (including IndicCorp).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from app.native_model import (
    ASTRAConfig,
    ASTRAForCausalLM,
    BOS_ID,
    ByteTokenizer,
    inspect_native_checkpoint,
)
from scripts.audit_astra_corpus import audit
from scripts.evaluate_astra_tokenizer import run_evaluation
from scripts.prepare_astra_corpus import prepare
from scripts.train_astra_native import sha256_file


SYNTHETIC_DOCUMENTS = [
    "Hindi: सुबह की पहली किरण शहर की सड़कों पर पड़ती है। विद्यार्थी अपनी किताबें खोलकर नए विचार सीखते हैं।",
    "Hindi: पुस्तकालय में विज्ञान, इतिहास और भाषा की अनेक पुस्तकें रखी हैं। पाठक शांत वातावरण में अध्ययन करते हैं।",
    "Hindi: किसान मौसम का ध्यान रखकर खेतों में बीज बोता है। पानी और मिट्टी की सही देखभाल से फसल बेहतर होती है।",
    "Hindi: कंप्यूटर नेटवर्क कई उपकरणों को सुरक्षित तरीके से जोड़ता है। मजबूत पासवर्ड और अपडेट सुरक्षा में मदद करते हैं।",
    "English: A reliable computer system records useful events and protects private information with clear access controls.",
    "English: Engineers test software with small repeatable examples before deploying a change to a production service.",
    "English: A library helps readers compare ideas, verify references, and build knowledge through careful study.",
    "English: Renewable energy systems convert sunlight and wind into electricity for homes, schools, and businesses.",
    "Hinglish: Aaj hum ek simple software test karenge, phir result ko carefully verify karke notes mein save karenge.",
    "Hinglish: Phone par unknown link aaye to pehle sender check karo, website ka address verify karo, aur jaldi mat karo.",
    "Hinglish: Model ko train karne se pehle dataset ki quality, permission aur duplicate records check karna zaroori hai.",
    "Hinglish: Agar output readable nahi hai, tokenizer round-trip aur validation metrics ko alag se inspect karna chahiye.",
]


def write_synthetic_sources(source_dir: Path) -> None:
    source_dir.mkdir(parents=True, exist_ok=True)
    for index, text in enumerate(SYNTHETIC_DOCUMENTS, start=1):
        (source_dir / f"synthetic_{index:02d}.txt").write_text(text + "\n", encoding="utf-8")


def run(args) -> dict:
    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_started = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="astra-synthetic-smoke-") as temporary:
        root = Path(temporary)
        source_dir = root / "authored_sources"
        corpus_dir = root / "prepared_corpus"
        write_synthetic_sources(source_dir)

        prepared = prepare(
            source_dir,
            corpus_dir,
            validation_ratio=0.25,
            seed=42,
            min_chars=40,
        )
        quality = audit(
            corpus_dir,
            rights_attested=True,  # Applies only to this script-authored synthetic fixture.
            min_documents=2,
            min_characters=1,
        )
        (corpus_dir / "quality_report.json").write_text(
            json.dumps(quality, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if quality["status"] != "APPROVED":
            raise RuntimeError(f"Synthetic fixture audit did not pass: {quality['blockers']}")

        tokenizer_report = run_evaluation(
            corpus_dir,
            vocab_size=args.vocab_size,
            max_train_chars=args.max_train_chars,
            max_eval_chars=args.max_eval_chars,
            max_documents=args.max_documents,
        )
        tokenizer_path = output_dir / "tokenizer-evaluation.json"
        tokenizer_path.write_text(
            json.dumps(tokenizer_report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        model_dir = output_dir / "model"
        command = [
            sys.executable,
            str(Path(__file__).with_name("train_astra_native.py")),
            "--corpus", str(corpus_dir),
            "--output", str(model_dir),
            "--steps", str(args.steps),
            "--batch-size", "1",
            "--sequence-length", "32",
            "--d-model", "32",
            "--layers", "1",
            "--heads", "2",
            "--kv-heads", "1",
            "--tokenizer", "byte",
            "--grad-accumulation", "1",
            "--warmup-steps", "0",
            "--eval-every", "1",
            "--eval-batches", "1",
            "--save-every", "1",
            "--device", "cpu",
            "--precision", "fp32",
            "--seed", "42",
        ]
        training_started = time.perf_counter()
        completed = subprocess.run(
            command,
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        training_seconds = time.perf_counter() - training_started

        checkpoint_status = inspect_native_checkpoint(model_dir)
        if not checkpoint_status.get("ready"):
            raise RuntimeError(f"Checkpoint integrity inspection failed: {checkpoint_status}")

        training_manifest = json.loads(
            (model_dir / "training_manifest.json").read_text(encoding="utf-8")
        )
        checkpoint_manifest = json.loads(
            (model_dir / "checkpoint_manifest.json").read_text(encoding="utf-8")
        )
        config_data = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        config = ASTRAConfig(**config_data)
        model = ASTRAForCausalLM(config)
        weights = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        model.eval()
        with torch.inference_mode():
            generated = model.generate(
                torch.tensor([[BOS_ID]], dtype=torch.long),
                max_new_tokens=8,
                temperature=0,
                top_k=0,
                top_p=1,
                repetition_penalty=1,
            )
        generated_ids = generated[0].tolist()
        if len(generated_ids) < 2 or any(
            token < 0 or token >= config.vocab_size for token in generated_ids
        ):
            raise RuntimeError("Reloaded checkpoint produced invalid token IDs")

        result = {
            "format": "astra-synthetic-smoke-report-v1",
            "corpus_origin": "Only synthetic text authored in this runner; no external or user corpus was read.",
            "rights_attestation_scope": "The automated approval applies only to the runner-authored synthetic fixture.",
            "prepared_corpus": {
                "documents": prepared["document_count"],
                "train_documents": prepared["train_document_count"],
                "validation_documents": prepared["validation_document_count"],
                "quality_status": quality["status"],
                "quality_blockers": quality["blockers"],
            },
            "tokenizer_evaluation": {
                "report": str(tokenizer_path),
                "byte_tokens": tokenizer_report["validation_metrics"]["byte_tokenizer"]["tokens"],
                "bpe_tokens": tokenizer_report["validation_metrics"]["astra_bpe"]["tokens"],
                "bpe_token_reduction_percent": tokenizer_report["validation_metrics"]["bpe_token_reduction_vs_byte_percent"],
                "byte_round_trip_exact": tokenizer_report["validation_metrics"]["byte_tokenizer"]["round_trip_exact"],
                "bpe_round_trip_exact": tokenizer_report["validation_metrics"]["astra_bpe"]["round_trip_exact"],
                "byte_replacement_characters": tokenizer_report["validation_metrics"]["byte_tokenizer"]["replacement_character_count"],
                "bpe_replacement_characters": tokenizer_report["validation_metrics"]["astra_bpe"]["replacement_character_count"],
                "bpe_fit_seconds": tokenizer_report["tokenizer_fit"]["fit_seconds"],
            },
            "cpu_training": {
                "steps": training_manifest["steps_this_run"],
                "device": training_manifest["device"],
                "precision": training_manifest["precision"],
                "parameter_count": training_manifest["parameter_count"],
                "training_seconds": round(training_seconds, 3),
                "average_training_tokens_per_second": training_manifest["average_training_tokens_per_second"],
                "best_validation_loss": training_manifest["best_validation_loss"],
                "checkpoint_sha256": sha256_file(model_dir / "model.pt"),
                "checkpoint_integrity": checkpoint_status,
                "strict_state_dict_reload": True,
                "greedy_generation_token_count_including_bos": len(generated_ids),
                "greedy_generation_token_ids_in_range": True,
            },
            "training_log_tail": completed.stdout.splitlines()[-12:],
            "total_smoke_seconds": round(time.perf_counter() - corpus_started, 3),
            "limitations": [
                "Synthetic fixture results validate software paths only, not Hindi, English, or Hinglish capability.",
                "A tiny model trained for a few steps is not a usable assistant or release candidate.",
                "IndicCorp and all other external/user corpora remain untouched and unapproved.",
                "No general corpus-rights gate was changed or bypassed.",
            ],
        }
        report_path = output_dir / "smoke-report.json"
        report_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return {"report": result, "report_path": report_path}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("../workspaces/astra-synthetic-smoke"))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--vocab-size", type=int, default=384)
    parser.add_argument("--max-train-chars", type=int, default=12000)
    parser.add_argument("--max-eval-chars", type=int, default=6000)
    parser.add_argument("--max-documents", type=int, default=32)
    args = parser.parse_args()
    if args.steps < 1 or args.vocab_size < 259:
        parser.error("--steps must be positive and --vocab-size must be at least 259")
    if min(args.max_train_chars, args.max_eval_chars, args.max_documents) < 1:
        parser.error("sample limits must be positive")

    result = run(args)
    print(json.dumps(result["report"], ensure_ascii=False, indent=2))
    print(f"Saved synthetic smoke report: {result['report_path']}")


if __name__ == "__main__":
    main()
