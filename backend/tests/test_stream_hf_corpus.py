import csv
import json

import pytest

from scripts.stream_hf_corpus import load_approved_source, normalize_document


FIELDS = [
    "source_id", "dataset_name", "dataset_revision_or_commit", "subset_or_component",
    "language_name", "iso_639_code", "license_expression", "license_evidence_url",
    "upstream_sources_reviewed", "commercial_training_allowed", "personal_data_reviewed",
    "content_quality_reviewed", "approved_by", "approval_date_yyyy_mm_dd", "decision",
]


def approved_row():
    return {
        "source_id": "sangraha-pan-reviewed",
        "dataset_name": "ai4bharat/sangraha",
        "dataset_revision_or_commit": "a" * 40,
        "subset_or_component": "verified/pan",
        "language_name": "Punjabi",
        "iso_639_code": "pan",
        "license_expression": "CC-BY-4.0",
        "license_evidence_url": "https://example.org/license-evidence",
        "upstream_sources_reviewed": "yes",
        "commercial_training_allowed": "yes",
        "personal_data_reviewed": "yes",
        "content_quality_reviewed": "yes",
        "approved_by": "reviewer",
        "approval_date_yyyy_mm_dd": "2026-12-05",
        "decision": "APPROVED",
    }


def write_registry(path, row):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(row)


def test_registry_requires_exact_source_revision_and_component(tmp_path):
    path = tmp_path / "registry.csv"
    row = approved_row()
    write_registry(path, row)
    result = load_approved_source(path, row["source_id"], row["dataset_name"],
                                 row["subset_or_component"], row["dataset_revision_or_commit"])
    assert result["decision"] == "APPROVED"
    with pytest.raises(ValueError, match="Registry mismatch"):
        load_approved_source(path, row["source_id"], row["dataset_name"],
                             row["subset_or_component"], "b" * 40)


def test_registry_rejects_hold_or_unreviewed_upstream_sources(tmp_path):
    path = tmp_path / "registry.csv"
    row = approved_row()
    row["decision"] = "HOLD"
    write_registry(path, row)
    with pytest.raises(ValueError, match="must be APPROVED"):
        load_approved_source(path, row["source_id"], row["dataset_name"],
                             row["subset_or_component"], row["dataset_revision_or_commit"])
    row["decision"] = "APPROVED"
    row["upstream_sources_reviewed"] = "no"
    write_registry(path, row)
    with pytest.raises(ValueError, match="must be explicitly yes"):
        load_approved_source(path, row["source_id"], row["dataset_name"],
                             row["subset_or_component"], row["dataset_revision_or_commit"])


def test_normalization_is_unicode_safe_and_deterministic():
    assert normalize_document("  नमस्ते  \r\n\r\n\r\n ASTRA  ") == "नमस्ते\n\n ASTRA"


def test_streaming_import_error_is_actionable(tmp_path, monkeypatch):
    import builtins
    from scripts import stream_hf_corpus

    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "datasets":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    with pytest.raises(RuntimeError, match="optional corpus dependencies"):
        stream_hf_corpus.stream_subset(
            dataset="ai4bharat/sangraha", config="verified", split="pan",
            revision="a" * 40, text_column="text", output=tmp_path / "out.jsonl",
            max_documents=2, max_characters=1000,
        )


def test_stream_requires_full_immutable_revision_before_import(tmp_path):
    from scripts.stream_hf_corpus import stream_subset
    with pytest.raises(ValueError, match="full 40-character immutable commit SHA"):
        stream_subset(
            dataset="ai4bharat/sangraha", config="verified", split="pan",
            revision="main", text_column="text", output=tmp_path / "out.jsonl",
            max_documents=2, max_characters=1000,
        )


def test_streaming_uses_verified_config_and_language_split(tmp_path, monkeypatch):
    import sys
    import types
    from scripts import stream_hf_corpus

    observed = {}
    def fake_load_dataset(dataset, **kwargs):
        observed["dataset"] = dataset
        observed.update(kwargs)
        return iter([{"text": "A sufficiently long sample document for a streaming test."}])

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=fake_load_dataset))
    output = tmp_path / "sample.jsonl"
    result = stream_hf_corpus.stream_subset(
        dataset="ai4bharat/sangraha", config="verified", split="pan",
        revision="a" * 40, text_column="text", output=output,
        max_documents=2, max_characters=1000, min_characters=20,
    )
    assert observed == {
        "dataset": "ai4bharat/sangraha", "name": "verified", "split": "pan",
        "streaming": True, "revision": "a" * 40,
    }
    assert result["documents_written"] == 1
    assert json.loads(output.read_text(encoding="utf-8"))["text"].startswith("A sufficiently")



def test_registry_rejects_non_https_license_evidence(tmp_path):
    path = tmp_path / "registry.csv"
    row = approved_row()
    row["license_evidence_url"] = "http://example.org/license"
    write_registry(path, row)
    with pytest.raises(ValueError, match="absolute HTTPS URL"):
        load_approved_source(path, row["source_id"], row["dataset_name"],
                             row["subset_or_component"], row["dataset_revision_or_commit"])


def test_registry_rejects_invalid_approval_date(tmp_path):
    path = tmp_path / "registry.csv"
    row = approved_row()
    row["approval_date_yyyy_mm_dd"] = "2026-02-30"
    write_registry(path, row)
    with pytest.raises(ValueError, match="real YYYY-MM-DD date"):
        load_approved_source(path, row["source_id"], row["dataset_name"],
                             row["subset_or_component"], row["dataset_revision_or_commit"])
