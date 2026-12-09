"""Stream a small, rights-approved Hugging Face text subset into ASTRA JSONL.

This tool never grants rights. It requires a reviewed registry row, an immutable
revision, explicit operator confirmation, and hard document/character limits.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from datetime import date
from urllib.parse import urlparse
import unicodedata
from pathlib import Path
from typing import Any

YES = {"yes", "true", "1"}
REQUIRED_APPROVAL_FIELDS = (
    "license_evidence_url", "upstream_sources_reviewed",
    "commercial_training_allowed", "personal_data_reviewed",
    "content_quality_reviewed", "approved_by", "approval_date_yyyy_mm_dd",
)


def _truthy(value: str) -> bool:
    return value.strip().casefold() in YES


def load_approved_source(registry: Path, source_id: str, dataset: str,
                         data_dir: str, revision: str) -> dict[str, str]:
    if not registry.is_file():
        raise ValueError(f"Source registry does not exist: {registry}")
    with registry.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    matches = [row for row in rows if row.get("source_id", "").strip() == source_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one registry row for source_id={source_id!r}; found {len(matches)}")
    row = matches[0]
    expected = {
        "dataset_name": dataset,
        "dataset_revision_or_commit": revision,
        "subset_or_component": data_dir,
    }
    for field, value in expected.items():
        if row.get(field, "").strip() != value:
            raise ValueError(f"Registry mismatch for {field}: expected {value!r}")
    if row.get("decision", "").strip().upper() != "APPROVED":
        raise ValueError("Registry decision must be APPROVED; HOLD/blank sources cannot be acquired")
    missing = [field for field in REQUIRED_APPROVAL_FIELDS if not row.get(field, "").strip()]
    if missing:
        raise ValueError("Registry approval is incomplete: " + ", ".join(missing))
    for field in ("upstream_sources_reviewed", "commercial_training_allowed",
                  "personal_data_reviewed", "content_quality_reviewed"):
        if not _truthy(row[field]):
            raise ValueError(f"Registry field {field} must be explicitly yes")
    if not row.get("license_expression", "").strip():
        raise ValueError("Registry license_expression is required")
    evidence_url = row["license_evidence_url"].strip()
    parsed_evidence_url = urlparse(evidence_url)
    if parsed_evidence_url.scheme != "https" or not parsed_evidence_url.netloc:
        raise ValueError("license_evidence_url must be an absolute HTTPS URL")
    approval_date = row["approval_date_yyyy_mm_dd"].strip()
    try:
        parsed_date = date.fromisoformat(approval_date)
    except ValueError as exc:
        raise ValueError("approval_date_yyyy_mm_dd must be a real YYYY-MM-DD date") from exc
    if parsed_date.isoformat() != approval_date:
        raise ValueError("approval_date_yyyy_mm_dd must use YYYY-MM-DD format")
    if not row.get("language_name", "").strip() or not row.get("iso_639_code", "").strip():
        raise ValueError("Registry language_name and iso_639_code are required")
    return row


def normalize_document(value: str) -> str:
    value = unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n"))
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"[ \t]+\n", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def stream_subset(*, dataset: str, config: str, split: str, revision: str,
                  text_column: str, output: Path, max_documents: int,
                  max_characters: int, min_characters: int = 40) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("revision must be a full 40-character immutable commit SHA")
    if max_documents < 1 or max_characters < 1 or min_characters < 1:
        raise ValueError("document/character limits must be positive")
    if max_documents > 10000 or max_characters > 5_000_000:
        raise ValueError("safety cap exceeded (10,000 documents / 5,000,000 characters)")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install optional corpus dependencies with: pip install -e '.[corpus]'") from exc

    stream = load_dataset(dataset, name=config, split=split,
                          streaming=True, revision=revision)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=output.name + ".", suffix=".tmp", dir=output.parent)
    digest = hashlib.sha256()
    accepted = skipped = total_chars = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for row in stream:
                if not isinstance(row, dict) or not isinstance(row.get(text_column), str):
                    skipped += 1
                    continue
                text = normalize_document(row[text_column])
                if len(text) < min_characters:
                    skipped += 1
                    continue
                remaining = max_characters - total_chars
                if remaining <= 0 or accepted >= max_documents:
                    break
                truncated = len(text) > remaining
                if truncated:
                    text = text[:remaining].rstrip()
                if len(text) < min_characters:
                    break
                line = json.dumps({"text": text}, ensure_ascii=False, separators=(",", ":")) + "\n"
                encoded = line.encode("utf-8")
                handle.write(line)
                digest.update(encoded)
                total_chars += len(text)
                accepted += 1
                if truncated:
                    break
            handle.flush()
            os.fsync(handle.fileno())
        if accepted == 0:
            raise ValueError(f"No usable records found in column {text_column!r}")
        os.replace(temp_name, output)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise
    return {
        "format": "astra-hf-stream-extract-v1",
        "dataset": dataset,
        "config": config,
        "split": split,
        "revision": revision,
        "text_column": text_column,
        "documents_written": accepted,
        "records_skipped": skipped,
        "characters_written": total_chars,
        "sha256": digest.hexdigest(),
        "output": str(output),
        "warning": "Extraction is not a legal approval, privacy audit, language-quality assessment, or training approval.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True, help="e.g. verified")
    parser.add_argument("--split", required=True, help="e.g. pan")
    parser.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-documents", required=True, type=int)
    parser.add_argument("--max-characters", required=True, type=int)
    parser.add_argument("--confirm-source-reviewed", action="store_true",
                        help="Confirm a human reviewed source-level rights and privacy evidence")
    args = parser.parse_args()
    try:
        if not args.confirm_source_reviewed:
            raise ValueError("Pass --confirm-source-reviewed only after human source-level review")
        registry_row = load_approved_source(args.registry, args.source_id, args.dataset,
                                            f"{args.config}/{args.split}", args.revision)
        result = stream_subset(
            dataset=args.dataset, config=args.config, split=args.split,
            revision=args.revision, text_column=args.text_column, output=args.output,
            max_documents=args.max_documents, max_characters=args.max_characters,
        )
        result["source_id"] = registry_row["source_id"]
        result["license_expression"] = registry_row["license_expression"]
        result["language_name"] = registry_row["language_name"]
        result["iso_639_code"] = registry_row["iso_639_code"]
        manifest = args.output.with_suffix(args.output.suffix + ".manifest.json")
        manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
