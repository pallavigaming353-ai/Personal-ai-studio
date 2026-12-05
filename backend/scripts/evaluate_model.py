"""Run ASTRA's local benchmark and save answers for human review.

Run from backend after activating the virtual environment:
    python scripts/evaluate_model.py
    python scripts/evaluate_model.py --category cybersecurity
"""
from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evaluation import CASES
from app.runtime import chat, OllamaError


async def run(category: str | None, output: Path) -> int:
    cases = [case for case in CASES if category is None or case.category == category]
    if not cases:
        print(f"No benchmark cases found for category: {category}", file=sys.stderr)
        return 2

    results = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case.case_id}: {case.title}", flush=True)
        try:
            answer = await chat([
                {"role": "system", "content": "You are ASTRA. Follow the user's instructions carefully. Be accurate and state uncertainty."},
                {"role": "user", "content": case.prompt},
            ])
            error = None
        except OllamaError as exc:
            answer = ""
            error = str(exc)
        results.append({
            "case_id": case.case_id,
            "category": case.category,
            "title": case.title,
            "prompt": case.prompt,
            "criteria": list(case.criteria),
            "answer": answer,
            "error": error,
            "human_review": {
                "criterion_pass": [None] * len(case.criteria),
                "notes": "",
                "score_percent": None,
            },
        })
        if error:
            print(f"  ERROR: {error}", file=sys.stderr)

    settings = __import__("app.config", fromlist=["get_settings"]).get_settings()
    payload = {
        "benchmark_version": "1.1",
        "provider": settings.model_provider,
        "model": "ASTRA Native" if settings.model_provider == "astra_native" else (
            settings.ollama_model if settings.model_provider == "ollama" else settings.compatible_model
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scoring_policy": "Human review only; ASTRA does not grade its own output.",
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved review file: {output}")
    return 1 if any(item["error"] for item in results) else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the ASTRA local intelligence benchmark.")
    parser.add_argument("--category", help="Optional category: reasoning, coding, cybersecurity, grounding, multilingual, instruction_following")
    parser.add_argument("--output", type=Path, default=Path("evaluation-results.json"))
    args = parser.parse_args()
    return asyncio.run(run(args.category, args.output))


if __name__ == "__main__":
    raise SystemExit(main())
