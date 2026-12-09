"""Audit an ASTRA prepared corpus and emit a training approval report.

This is a deterministic heuristic audit, not legal review or language identification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from scripts.prepare_astra_corpus import script_counts, sha256_bytes

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
INDIAN_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")
SECRET_PATTERNS = {
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "generic_api_key": re.compile(r"\b(?:sk|api)[-_][A-Za-z0-9_-]{24,}\b", re.I),
}
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
WORD_RE = re.compile(r"\w+", re.UNICODE)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_and_verify(corpus_dir: Path) -> tuple[dict, list[dict]]:
    manifest_path = corpus_dir / "prepared_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("prepared_manifest.json is missing")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if manifest.get("format") != "astra-prepared-corpus-v1":
        raise ValueError("Unsupported prepared corpus manifest format")
    entries = manifest.get("prepared_files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Prepared manifest has no file entries")
    expected = {}
    for item in entries:
        relative = Path(item.get("path", ""))
        if (not relative.parts or relative.is_absolute() or ".." in relative.parts
                or relative.parts[0] not in {"train", "validation"}):
            raise ValueError("Manifest contains an unsafe file path")
        if relative in expected:
            raise ValueError("Manifest contains duplicate file paths")
        expected[relative] = item.get("sha256")
    actual = {
        path.relative_to(corpus_dir)
        for split in ("train", "validation")
        for path in (corpus_dir / split).rglob("*.txt")
        if path.is_file()
    }
    if actual != set(expected):
        raise ValueError("Prepared file set differs from manifest")
    docs = []
    for relative, expected_hash in sorted(expected.items(), key=lambda pair: pair[0].as_posix()):
        path = corpus_dir / relative
        if file_sha256(path) != expected_hash:
            raise ValueError(f"SHA-256 mismatch: {relative.as_posix()}")
        text = path.read_text(encoding="utf-8", errors="strict").strip()
        docs.append({"path": relative.as_posix(), "split": relative.parts[0], "text": text})
    return manifest, docs


def word_shingles(text: str, width: int = 5) -> set[tuple[str, ...]]:
    words = [word.casefold() for word in WORD_RE.findall(text)]
    if len(words) < width:
        width = min(3, len(words))
    if width == 0:
        return set()
    return {tuple(words[index:index + width]) for index in range(len(words) - width + 1)}


def cross_split_similarity(docs: list[dict], threshold: float = 0.85,
                           candidate_limit: int = 10000) -> dict:
    if not 0.5 <= threshold <= 1.0:
        raise ValueError("similarity threshold must be between 0.5 and 1.0")
    if candidate_limit < 1:
        raise ValueError("candidate limit must be positive")
    train = [doc for doc in docs if doc["split"] == "train"]
    validation = [doc for doc in docs if doc["split"] == "validation"]
    train_sets = {doc["path"]: word_shingles(doc["text"]) for doc in train}
    inverted = defaultdict(set)
    for path, shingles in train_sets.items():
        for shingle in shingles:
            inverted[shingle].add(path)
    matches, comparisons, capped = [], 0, False
    for val in validation:
        val_set = word_shingles(val["text"])
        candidates = set()
        for shingle in sorted(val_set):
            candidates.update(inverted.get(shingle, ()))
            if len(candidates) >= candidate_limit:
                candidates = set(sorted(candidates)[:candidate_limit])
                capped = True
                break
        for train_path in sorted(candidates):
            train_set = train_sets[train_path]
            union = len(val_set | train_set)
            similarity = len(val_set & train_set) / union if union else 0.0
            comparisons += 1
            if similarity >= threshold:
                matches.append({"train": train_path, "validation": val["path"],
                                "jaccard_similarity": round(similarity, 4)})
    return {"threshold": threshold, "comparisons": comparisons, "matches": matches,
            "candidate_limit_reached": capped, "method": "word-shingle Jaccard; heuristic, not semantic detection"}


def audit(corpus_dir: Path, rights_attested: bool = False,
          script_targets: dict[str, float] | None = None,
          contamination_threshold: float = 0.85,
          min_documents: int = 100,
          min_characters: int = 100_000) -> dict:
    manifest, docs = load_and_verify(corpus_dir)
    if not 0.5 <= contamination_threshold <= 1.0:
        raise ValueError("contamination threshold must be between 0.5 and 1.0")
    if min_documents < 2:
        raise ValueError("minimum document count must be at least 2")
    if min_characters < 1:
        raise ValueError("minimum character count must be positive")
    script_targets = script_targets or {}
    supported_scripts = {
        "latin", "devanagari", "bengali", "gurmukhi", "gujarati", "odia",
        "tamil", "telugu", "kannada", "malayalam", "arabic_urdu_script",
        "meitei_mayek", "ol_chiki",
    }
    for script, minimum in script_targets.items():
        if script not in supported_scripts or not isinstance(minimum, (int, float)) or not 0 <= minimum <= 1:
            raise ValueError(f"Invalid script target: {script}={minimum!r}")

    blockers, warnings = [], []
    total_chars = sum(len(doc["text"]) for doc in docs)
    lengths = [len(doc["text"]) for doc in docs]
    if not rights_attested:
        blockers.append("rights_attestation_missing: user must confirm they have permission to use all source material")
    if not docs:
        blockers.append("empty_corpus")
    if len({doc["split"] for doc in docs}) != 2:
        blockers.append("both_train_and_validation_splits_are_required")
    if len(docs) < min_documents:
        blockers.append(f"corpus_below_minimum_documents:{len(docs)}<{min_documents}")
    if total_chars < min_characters:
        blockers.append(f"corpus_below_minimum_characters:{total_chars}<{min_characters}")

    script_totals = Counter()
    split_script_totals = {"train": Counter(), "validation": Counter()}
    findings = {"emails": [], "phone_numbers": [], "secrets": [], "control_characters": [], "replacement_characters": []}
    for doc in docs:
        counts = script_counts(doc["text"])
        script_totals.update(counts)
        split_script_totals[doc["split"]].update(counts)
        if CONTROL_RE.search(doc["text"]):
            findings["control_characters"].append(doc["path"])
        if "\ufffd" in doc["text"]:
            findings["replacement_characters"].append(doc["path"])
        for label, pattern in (("emails", EMAIL_RE), ("phone_numbers", INDIAN_PHONE_RE)):
            for match in pattern.finditer(doc["text"]):
                findings[label].append({"path": doc["path"], "match_sha256": sha256_bytes(match.group(0).encode("utf-8"))})
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(doc["text"]):
                findings["secrets"].append({"path": doc["path"], "kind": label})
    for category in ("emails", "phone_numbers", "secrets", "control_characters", "replacement_characters"):
        if findings[category]:
            blockers.append(f"sensitive_or_corrupt_content_detected:{category}")

    script_total_chars = sum(script_totals.values())
    script_shares = {
        name: round(count / script_total_chars, 6) if script_total_chars else 0.0
        for name, count in sorted(script_totals.items())
    }
    target_results = {}
    for script, minimum in sorted(script_targets.items()):
        actual = script_shares.get(script, 0.0)
        target_results[script] = {"minimum_share": minimum, "actual_share": actual,
                                  "met": actual >= minimum}
        if actual < minimum:
            warnings.append(f"script_target_not_met:{script}")

    contamination = cross_split_similarity(docs, contamination_threshold)
    if contamination["matches"]:
        blockers.append("train_validation_near_duplicates_detected")
    if contamination["candidate_limit_reached"]:
        warnings.append("contamination_scan_candidate_limit_reached")
    if manifest.get("rejected_record_count", 0):
        warnings.append("source_records_were_rejected_review_manifest")
    if manifest.get("duplicate_document_count", 0):
        warnings.append("duplicate_documents_were_removed")
    if total_chars < 10000:
        warnings.append("very_small_corpus_for_general_language_model_training")
    if lengths and min(lengths) < 100:
        warnings.append("some_documents_are_short")

    report = {
        "format": "astra-corpus-quality-report-v1",
        "prepared_manifest_sha256": file_sha256(corpus_dir / "prepared_manifest.json"),
        "rights_attested_by_operator": bool(rights_attested),
        "status": "APPROVED" if not blockers else "BLOCKED",
        "approval_thresholds": {
            "minimum_documents": min_documents,
            "minimum_characters": min_characters,
        },
        "blockers": blockers,
        "warnings": warnings,
        "summary": {
            "document_count": len(docs), "train_document_count": sum(d["split"] == "train" for d in docs),
            "validation_document_count": sum(d["split"] == "validation" for d in docs),
            "total_characters": total_chars,
            "mean_document_characters": round(statistics.mean(lengths), 2) if lengths else 0,
            "median_document_characters": statistics.median(lengths) if lengths else 0,
            "minimum_document_characters": min(lengths) if lengths else 0,
            "maximum_document_characters": max(lengths) if lengths else 0,
        },
        "script_character_counts": dict(sorted(script_totals.items())),
        "script_shares": script_shares,
        "script_targets": target_results,
        "sensitive_content_findings": findings,
        "cross_split_contamination": contamination,
        "limitations": [
            "Unicode script blocks are not language identification; script coverage does not prove language quality.",
            "Email and phone detection is heuristic and can produce false positives or miss private data.",
            "Near-duplicate detection uses word-shingle Jaccard similarity and cannot detect all paraphrases or semantic leakage.",
            "Rights attestation is an operator assertion, not legal verification.",
            "APPROVED means these configured automated checks passed; it does not certify model quality or release safety."
        ],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, help="ASTRA prepared corpus directory")
    parser.add_argument("--rights-attested", action="store_true",
                        help="Assert that you have permission to use all corpus material for model training")
    parser.add_argument("--script-targets", help="Optional JSON file, e.g. {\"devanagari\":0.1,\"latin\":0.2}")
    parser.add_argument("--contamination-threshold", type=float, default=0.85)
    parser.add_argument("--min-documents", type=int, default=100,
                        help="Minimum unique prepared documents required for training approval")
    parser.add_argument("--min-characters", type=int, default=100_000,
                        help="Minimum total characters required for training approval")
    args = parser.parse_args()
    try:
        targets = json.loads(Path(args.script_targets).read_text(encoding="utf-8")) if args.script_targets else {}
        report = audit(Path(args.corpus).expanduser().resolve(), args.rights_attested,
                       targets, args.contamination_threshold,
                       args.min_documents, args.min_characters)
        output = Path(args.corpus).expanduser().resolve() / "quality_report.json"
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"status": report["status"], "blockers": report["blockers"],
                      "warnings": report["warnings"], "report": str(output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
