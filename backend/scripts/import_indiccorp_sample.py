"""Import a bounded, reproducible IndicCorp v2 Hindi/English sample.

Hinglish is accepted only from a separately supplied local UTF-8 text file.
This importer never downloads the full source files and never attests training rights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
from itertools import islice
from urllib.parse import quote

try:
    import httpx
except ImportError:  # pragma: no cover - exercised by CLI users without optional extra
    httpx = None

DATASET_ID = "ai4bharat/IndicCorpV2"
DATASET_REVISION = "2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f"
DATASET_CARD = "https://huggingface.co/datasets/ai4bharat/IndicCorpV2"
FILE_MAP = {
    "hindi": ("hi-1.txt", "hi-2.txt", "hi-3.txt"),
    "english": ("en.txt",),
}
LANGUAGE_KEYS = ("hindi", "hinglish", "english")
MIN_DOCUMENT_CHARS = 40
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def normalize_document(value: str) -> str:
    import unicodedata
    value = unicodedata.normalize("NFKC", value.replace("\r", " "))
    return re.sub(r"\s+", " ", value).strip()


def reservoir_sample(
    lines: Iterable[bytes], *, max_scan_lines: int, max_documents: int, seed: int
) -> tuple[list[str], dict]:
    """Deterministic reservoir over a bounded prefix; never reads beyond the cap."""
    if max_scan_lines < 1 or max_documents < 1:
        raise ValueError("scan and document limits must be positive")
    rng = random.Random(seed)
    reservoir: list[str] = []
    seen: set[str] = set()
    scanned = accepted = rejected = duplicates = 0
    prefix_hash = hashlib.sha256()
    for raw in islice(lines, max_scan_lines):
        scanned += 1
        prefix_hash.update(raw)
        try:
            decoded = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            rejected += 1
            continue
        text = normalize_document(decoded)
        if len(text) < MIN_DOCUMENT_CHARS or CONTROL_RE.search(text):
            rejected += 1
            continue
        digest = sha256_bytes(text.casefold().encode("utf-8"))
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        accepted += 1
        if len(reservoir) < max_documents:
            reservoir.append(text)
        else:
            index = rng.randrange(accepted)
            if index < max_documents:
                reservoir[index] = text
    return reservoir, {
        "scanned_lines": scanned,
        "accepted_unique_lines": accepted,
        "rejected_lines": rejected,
        "duplicate_lines": duplicates,
        "sampled_documents": len(reservoir),
        "scanned_line_stream_sha256": prefix_hash.hexdigest(),
        "sampling": "deterministic reservoir over first max_scan_lines from each shard; not a corpus-wide random sample",
        "line_stream_hash_note": "SHA-256 of reconstructed UTF-8 line stream (not the full upstream file hash)",
    }


def _response_lines(response) -> Iterable[bytes]:
    for line in response.iter_lines():
        if isinstance(line, str):
            yield line.encode("utf-8") + b"\n"
        else:
            yield line + b"\n"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bounded_unique_reservoir(documents: list[str], limit: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    selected: list[str] = []
    for index, document in enumerate(documents):
        if index < limit:
            selected.append(document)
        else:
            slot = rng.randrange(index + 1)
            if slot < limit:
                selected[slot] = document
    return selected


def _write_jsonl(path: Path, documents: list[str]) -> str:
    digest = hashlib.sha256()
    with path.open("wb") as handle:
        for text in documents:
            row = (json.dumps({"text": text}, ensure_ascii=False) + "\n").encode("utf-8")
            handle.write(row)
            digest.update(row)
    return digest.hexdigest()


def _stream_remote_file(client, url: str, *, max_scan_lines: int,
                        max_documents: int, seed: int) -> tuple[list[str], dict]:
    with client.stream("GET", url, follow_redirects=True) as response:
        response.raise_for_status()
        return reservoir_sample(
            _response_lines(response), max_scan_lines=max_scan_lines,
            max_documents=max_documents, seed=seed,
        )


def _read_local_hinglish(path: Path, *, max_scan_lines: int,
                         max_documents: int, seed: int) -> tuple[list[str], dict]:
    def byte_lines():
        with path.open("rb") as handle:
            for line in handle:
                yield line
    return reservoir_sample(byte_lines(), max_scan_lines=max_scan_lines,
                            max_documents=max_documents, seed=seed)


def import_sample(
    output_dir: Path,
    *,
    languages: tuple[str, ...] = ("hindi", "english"),
    max_scan_lines_per_shard: int = 50000,
    max_documents_per_language: int = 5000,
    seed: int = 42,
    revision: str = DATASET_REVISION,
    hinglish_file: Path | None = None,
    client=None,
) -> dict:
    unknown = sorted(set(languages) - set(LANGUAGE_KEYS))
    if unknown:
        raise ValueError(f"Unsupported languages: {', '.join(unknown)}")
    if not languages:
        raise ValueError("Select at least one language")
    if max_scan_lines_per_shard < 1 or max_documents_per_language < 1:
        raise ValueError("sampling limits must be positive")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("revision must be a full 40-character Hugging Face commit SHA")
    if "hinglish" in languages and hinglish_file is None:
        raise ValueError("Hinglish requires --hinglish-file; IndicCorp v2 has no verified Hinglish subset")
    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            raise ValueError(f"Output directory is not empty: {output_dir}")
    if httpx is None and any(language in languages for language in ("hindi", "english")):
        raise RuntimeError("Install the optional corpus dependencies: pip install -e .[corpus]")

    output_dir.mkdir(parents=True, exist_ok=True)
    own_client = client is None
    if own_client and httpx is not None:
        client = httpx.Client(timeout=httpx.Timeout(60.0, connect=20.0),
                              headers={"User-Agent": "ASTRA-Native-Corpus-Importer/1.0"})
    records = []
    errors = []
    totals = {}
    try:
        for language in languages:
            all_docs: list[str] = []
            shard_records = []
            if language in FILE_MAP:
                for shard_index, filename in enumerate(FILE_MAP[language]):
                    url = (f"https://huggingface.co/datasets/{DATASET_ID}/resolve/"
                           f"{revision}/data/{quote(filename)}")
                    try:
                        docs, stats = _stream_remote_file(
                            client, url,
                            max_scan_lines=max_scan_lines_per_shard,
                            max_documents=max_documents_per_language,
                            seed=seed + shard_index,
                        )
                        shard_records.append({"filename": filename, "url": url, **stats})
                        all_docs.extend(docs)
                    except Exception as exc:
                        errors.append({"language": language, "shard": filename,
                                       "error": f"{type(exc).__name__}: {exc}"})
                # Deduplicate across Hindi shards and cap the combined result deterministically.
                unique, seen = [], set()
                for doc in all_docs:
                    key = sha256_bytes(doc.casefold().encode("utf-8"))
                    if key not in seen:
                        seen.add(key)
                        unique.append(doc)
                all_docs = _bounded_unique_reservoir(unique, max_documents_per_language, seed)
            else:
                assert hinglish_file is not None
                source_path = hinglish_file.expanduser().resolve()
                if not source_path.is_file():
                    errors.append({"language": language, "error": f"Hinglish source file not found: {source_path}"})
                    continue
                try:
                    all_docs, stats = _read_local_hinglish(
                        source_path, max_scan_lines=max_scan_lines_per_shard * len(languages),
                        max_documents=max_documents_per_language, seed=seed,
                    )
                    shard_records.append({
                        "filename": source_path.name,
                        "local_path": str(source_path),
                        "source_sha256": _sha256_file(source_path),
                        **stats,
                        "rights_status": "requires_user_review_and_attestation",
                    })
                except Exception as exc:
                    errors.append({"language": language, "error": f"{type(exc).__name__}: {exc}"})
            if not all_docs:
                errors.append({"language": language, "error": "no usable documents imported"})
                continue
            target = output_dir / f"{language}.jsonl"
            file_hash = _write_jsonl(target, all_docs)
            totals[language] = len(all_docs)
            records.append({
                "language": language,
                "file": target.name,
                "documents": len(all_docs),
                "file_sha256": file_hash,
                "sources": shard_records,
            })
    finally:
        if own_client and client is not None:
            client.close()

    manifest = {
        "format": "astra-bounded-source-sample-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": DATASET_ID,
        "dataset_revision": revision,
        "dataset_card": DATASET_CARD,
        "declared_license_evidence": "The dataset card states CC-0 for datasets created as part of the work; this is a curator statement, not independent legal clearance.",
        "requested_languages": list(languages),
        "language_scope_note": "Hindi and English are sourced from IndicCorp v2. Hinglish is a separate local code-mixed source and is never inferred from Hindi/English data.",
        "sampling_policy": {
            "max_scan_lines_per_shard": max_scan_lines_per_shard,
            "max_documents_per_language": max_documents_per_language,
            "seed": seed,
            "method": "deterministic bounded-prefix reservoir sampling per shard; then stable cross-shard deduplication and cap",
        },
        "imported": records,
        "document_counts": totals,
        "errors": errors,
        "rights_status": "NOT_ATTESTED_REQUIRES_HUMAN_SOURCE_AND_PRIVACY_REVIEW",
        "training_approval": "NOT_APPROVED",
        "warning": "A partial-prefix hash is not a full upstream-file hash. No complete source file was downloaded. A successful import is not legal clearance, PII clearance, or evidence of language quality.",
    }
    (output_dir / "source_sample_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, help="New/empty raw sample directory")
    parser.add_argument("--languages", default="hindi,english",
                        help="Comma-separated subset of hindi,hinglish,english")
    parser.add_argument("--hinglish-file", help="Optional local UTF-8, one-document-per-line Hinglish source")
    parser.add_argument("--max-scan-lines-per-shard", type=int, default=50000)
    parser.add_argument("--max-documents-per-language", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--revision", default=DATASET_REVISION,
                        help="Pinned full 40-character Hugging Face commit SHA")
    args = parser.parse_args()
    try:
        selected = tuple(item.strip().lower() for item in args.languages.split(",") if item.strip())
        manifest = import_sample(
            Path(args.output_dir).expanduser().resolve(),
            languages=selected,
            max_scan_lines_per_shard=args.max_scan_lines_per_shard,
            max_documents_per_language=args.max_documents_per_language,
            seed=args.seed,
            revision=args.revision,
            hinglish_file=Path(args.hinglish_file) if args.hinglish_file else None,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "document_counts": manifest["document_counts"],
        "errors": manifest["errors"],
        "rights_status": manifest["rights_status"],
        "training_approval": manifest["training_approval"],
        "manifest": str(Path(args.output_dir) / "source_sample_manifest.json"),
    }, ensure_ascii=False, indent=2))
    return 1 if manifest["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
