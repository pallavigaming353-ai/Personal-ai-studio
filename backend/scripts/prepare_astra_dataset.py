"""Prepare role-labelled ASTRA Native training data from conversation JSONL.

Input: one JSON object per line with a non-empty "messages" array.
Each message: {"role": "system"|"user"|"assistant", "content": "..."}.
Output is split by conversation (never by message) into train/ and validation/
folders. Raw input is not copied to logs or uploaded by this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

ROLES = {"system", "user", "assistant"}
SECRET_PATTERNS = (
    re.compile(r"(?i)\b(api[_-]?key|secret[_-]?key|access[_-]?token|password)\s*[:=]\s*\S+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)


def parse_conversation(value: object, line_number: int) -> list[dict[str, str]]:
    if not isinstance(value, dict) or not isinstance(value.get("messages"), list):
        raise ValueError(f"line {line_number}: expected an object with a messages array")
    messages: list[dict[str, str]] = []
    for index, message in enumerate(value["messages"]):
        if not isinstance(message, dict) or message.get("role") not in ROLES:
            raise ValueError(f"line {line_number}, message {index}: invalid role")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"line {line_number}, message {index}: content must be non-empty text")
        if any(pattern.search(content) for pattern in SECRET_PATTERNS):
            raise ValueError(f"line {line_number}, message {index}: possible credential/secret detected; remove it at source")
        messages.append({"role": message["role"], "content": content.strip()})
    if not messages or not any(message["role"] == "assistant" for message in messages):
        raise ValueError(f"line {line_number}: conversation must contain an assistant message")
    return messages


def render(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(f"<|{item['role']}|>\n{item['content']}" for item in messages) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Source .jsonl file")
    parser.add_argument("--output", required=True, help="Output directory (train/ and validation/)")
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0.05 <= args.validation_ratio <= 0.4:
        parser.error("validation-ratio must be between 0.05 and 0.4")
    source = Path(args.input).expanduser().resolve()
    if not source.is_file():
        parser.error("Input JSONL file does not exist")
    records: list[tuple[str, str]] = []
    seen: set[str] = set()
    duplicates = 0
    for line_number, raw in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            messages = parse_conversation(json.loads(raw), line_number)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON on line {line_number}: {exc}") from exc
        rendered = render(messages)
        digest = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        records.append((digest, rendered))
    if len(records) < 2:
        parser.error("At least two unique valid conversations are required")
    random.Random(args.seed).shuffle(records)
    validation_count = max(1, round(len(records) * args.validation_ratio))
    splits = {"validation": records[:validation_count], "train": records[validation_count:]}
    output = Path(args.output).expanduser().resolve()
    for split, items in splits.items():
        folder = output / split
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.txt"):
            old.unlink()
        for index, (digest, rendered) in enumerate(items, 1):
            (folder / f"{index:06d}-{digest[:12]}.txt").write_text(rendered, encoding="utf-8")
    manifest = {
        "format_version": 1,
        "source_file_name": source.name,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "unique_conversations": len(records),
        "duplicate_conversations_removed": duplicates,
        "train_conversations": len(splits["train"]),
        "validation_conversations": len(splits["validation"]),
        "validation_ratio_requested": args.validation_ratio,
        "seed": args.seed,
        "roles": sorted(ROLES),
        "secret_scan": "basic pattern scan; not a guarantee of PII or secret removal",
        "warning": "Use only data you have legal permission to train on. Review for personal data, copyrighted material, and secrets before training.",
    }
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(records)} unique conversations; removed {duplicates} exact duplicates.")
    print(f"Train: {len(splits['train'])} | Validation: {len(splits['validation'])}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
