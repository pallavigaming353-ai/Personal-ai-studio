"""Prepare a licensed local corpus for ASTRA Native training.

Accepts UTF-8 .txt/.md and schema-checked .jsonl sources. Never downloads or uploads data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

SUPPORTED = {".txt", ".md", ".jsonl"}
ROLE_ORDER = ("system", "user", "assistant")
SCRIPT_RANGES = {
    "latin": ((0x0041, 0x024F), (0x1E00, 0x1EFF)),
    "devanagari": ((0x0900, 0x097F),),
    "bengali": ((0x0980, 0x09FF),),
    "gurmukhi": ((0x0A00, 0x0A7F),),
    "gujarati": ((0x0A80, 0x0AFF),),
    "odia": ((0x0B00, 0x0B7F),),
    "tamil": ((0x0B80, 0x0BFF),),
    "telugu": ((0x0C00, 0x0C7F),),
    "kannada": ((0x0C80, 0x0CFF),),
    "malayalam": ((0x0D00, 0x0D7F),),
    "arabic_urdu_script": ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF)),
}
ROLE_PATTERN = re.compile(r"(?m)^<\\|(system|user|assistant)\\|>\\n")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value.replace("\\r\\n", "\\n").replace("\\r", "\\n"))
    lines = [line.rstrip() for line in value.split("\\n")]
    value = "\\n".join(lines).strip()
    return re.sub(r"\\n{3,}", "\\n\\n", value)


def script_counts(value: str) -> dict[str, int]:
    counts = Counter()
    for char in value:
        code = ord(char)
        for name, ranges in SCRIPT_RANGES.items():
            if any(start <= code <= end for start, end in ranges):
                counts[name] += 1
                break
    return dict(sorted(counts.items()))


def jsonl_document(record: object, source: str, line_number: int) -> str:
    if not isinstance(record, dict):
        raise ValueError(f"{source}:{line_number}: JSONL record must be an object")
    if isinstance(record.get("text"), str):
        return record["text"]
    messages = record.get("messages")
    if isinstance(messages, list) and messages:
        chunks = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in ROLE_ORDER:
                raise ValueError(f"{source}:{line_number}: each message needs role system/user/assistant")
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError(f"{source}:{line_number}: message content must be a string")
            chunks.append(f"<|{message['role']}|>\\n{content}")
        return "\\n\\n".join(chunks)
    if record.get("role") in ROLE_ORDER and isinstance(record.get("content"), str):
        return f"<|{record['role']}|>\\n{record['content']}"
    raise ValueError(f"{source}:{line_number}: expected text, role/content, or messages[] schema")


def read_source(path: Path) -> list[tuple[str, int]]:
    raw = path.read_text(encoding="utf-8", errors="strict")
    if path.suffix.lower() != ".jsonl":
        return [(raw, 0)]
    documents = []
    for number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: invalid JSONL: {exc.msg}") from exc
        documents.append((jsonl_document(record, str(path), number), number))
    return documents


def prepare(input_dir: Path, output_dir: Path, validation_ratio: float = 0.1,
            seed: int = 42, min_chars: int = 40) -> dict:
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    if not 0.05 <= validation_ratio <= 0.4:
        raise ValueError("validation ratio must be between 0.05 and 0.4")
    if min_chars < 1:
        raise ValueError("minimum characters must be positive")
    files = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    if not files:
        raise ValueError("No .txt, .md, or .jsonl source files found")

    accepted, rejected = [], []
    seen = {}
    duplicate_count = 0
    source_records = []
    for path in files:
        relative = path.relative_to(input_dir).as_posix()
        try:
            entries = read_source(path)
        except (UnicodeDecodeError, ValueError) as exc:
            rejected.append({"source": relative, "reason": str(exc)})
            continue
        source_records.append({"path": relative, "sha256": sha256_bytes(path.read_bytes())})
        for index, (raw_text, line_number) in enumerate(entries):
            text = normalize_text(raw_text)
            if len(text) < min_chars:
                rejected.append({"source": relative, "record": line_number or index + 1,
                                 "reason": "below_minimum_character_count"})
                continue
            key = sha256_bytes(text.casefold().encode("utf-8"))
            if key in seen:
                duplicate_count += 1
                continue
            seen[key] = (relative, line_number or index + 1)
            accepted.append({"source": relative, "source_record": line_number or index + 1,
                             "text": text, "sha256": sha256_bytes(text.encode("utf-8")),
                             "characters": len(text), "scripts": script_counts(text)})

    if len(accepted) < 2:
        raise ValueError(f"Need at least two unique usable documents; found {len(accepted)}")
    order = list(range(len(accepted)))
    random.Random(seed).shuffle(order)
    validation_count = max(1, min(len(order) - 1, round(len(order) * validation_ratio)))
    validation_indexes = set(order[:validation_count])
    partitions = {"train": [], "validation": []}
    for index, document in enumerate(accepted):
        split = "validation" if index in validation_indexes else "train"
        partitions[split].append(document)

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, docs in partitions.items():
        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for stale in split_dir.glob("*.txt"):
            stale.unlink()
        for index, document in enumerate(docs, 1):
            (split_dir / f"doc_{index:06d}.txt").write_text(document["text"] + "\\n", encoding="utf-8")

    output_files = []
    for split in ("train", "validation"):
        for path in sorted((output_dir / split).glob("*.txt")):
            output_files.append({"path": path.relative_to(output_dir).as_posix(),
                                 "sha256": sha256_bytes(path.read_bytes())})
    all_scripts = Counter()
    for document in accepted:
        all_scripts.update(document["scripts"])
    manifest = {
        "format": "astra-prepared-corpus-v1",
        "seed": seed,
        "validation_ratio_requested": validation_ratio,
        "minimum_characters": min_chars,
        "source_files": source_records,
        "document_count": len(accepted),
        "train_document_count": len(partitions["train"]),
        "validation_document_count": len(partitions["validation"]),
        "duplicate_document_count": duplicate_count,
        "rejected_record_count": len(rejected),
        "rejected_records": rejected,
        "script_character_counts": dict(sorted(all_scripts.items())),
        "documents": [{"sha256": d["sha256"], "split": "validation" if i in validation_indexes else "train",
                       "source": d["source"], "source_record": d["source_record"],
                       "characters": d["characters"], "script_counts": d["scripts"]}
                      for i, d in enumerate(accepted)],
        "prepared_files": output_files,
        "warning": "Script counts are Unicode-block indicators, not language identification or proof of language quality. Use only material you have rights to train on.",
    }
    (output_dir / "prepared_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Directory of licensed UTF-8 .txt/.md/.jsonl sources")
    parser.add_argument("--output", required=True, help="Output directory; contains train/, validation/, manifest")
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=40)
    args = parser.parse_args()
    try:
        manifest = prepare(Path(args.input).expanduser().resolve(),
                           Path(args.output).expanduser().resolve(),
                           args.validation_ratio, args.seed, args.min_chars)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({key: manifest[key] for key in (
        "document_count", "train_document_count", "validation_document_count",
        "duplicate_document_count", "rejected_record_count", "script_character_counts"
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
