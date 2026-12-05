import json
import hashlib

import pytest

from scripts.prepare_astra_corpus import prepare, script_counts


def write_sources(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "a.txt").write_text(
        "ASTRA builds an independent language model with careful data preparation.\n"
        "This document contains enough useful text for the training pipeline.\n",
        encoding="utf-8",
    )
    (root / "b.md").write_text(
        "भारत में तकनीकी शिक्षा और अनुसंधान के लिए स्वतंत्र मॉडल निर्माण महत्वपूर्ण है। "
        "यह दस्तावेज़ प्रशिक्षण के लिए पर्याप्त लंबा है।",
        encoding="utf-8",
    )
    (root / "c.jsonl").write_text(json.dumps({
        "messages": [
            {"role": "user", "content": "Explain how secure software engineering works."},
            {"role": "assistant", "content": "Secure engineering uses threat models, testing, and review."},
        ]
    }) + "\n", encoding="utf-8")


def test_preparation_is_deterministic_and_separates_documents(tmp_path):
    source = tmp_path / "source"
    write_sources(source)
    first = prepare(source, tmp_path / "out1", validation_ratio=0.34, seed=19, min_chars=20)
    second = prepare(source, tmp_path / "out2", validation_ratio=0.34, seed=19, min_chars=20)
    assert first["documents"] == second["documents"]
    assert first["prepared_files"] == second["prepared_files"]
    train = {p.read_text(encoding="utf-8").strip() for p in (tmp_path / "out1/train").glob("*.txt")}
    validation = {p.read_text(encoding="utf-8").strip() for p in (tmp_path / "out1/validation").glob("*.txt")}
    assert train and validation and train.isdisjoint(validation)


def test_exact_and_normalized_duplicates_are_removed(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    text = "A sufficiently long document about independent model engineering and testing."
    (source / "a.txt").write_text(text, encoding="utf-8")
    (source / "b.txt").write_text("  " + text.upper() + "  ", encoding="utf-8")
    (source / "c.txt").write_text(text + " A second distinct document is included here.", encoding="utf-8")
    manifest = prepare(source, tmp_path / "out", min_chars=20)
    assert manifest["duplicate_document_count"] == 1
    assert manifest["document_count"] == 2


def test_jsonl_schema_rejects_malformed_records_and_reports_them(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "bad.jsonl").write_text('{"messages":[{"role":"alien","content":"bad"}]}\n', encoding="utf-8")
    (source / "a.txt").write_text("A long enough document for ASTRA corpus preparation and validation.", encoding="utf-8")
    (source / "b.txt").write_text("Another long enough document for ASTRA corpus preparation and validation.", encoding="utf-8")
    manifest = prepare(source, tmp_path / "out", min_chars=20)
    assert manifest["rejected_record_count"] == 1
    assert "role system/user/assistant" in manifest["rejected_records"][0]["reason"]


def test_invalid_jsonl_is_reported_without_aborting_other_sources(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "bad.jsonl").write_text("{not-json}\n", encoding="utf-8")
    (source / "a.txt").write_text("A long enough document for ASTRA corpus preparation and validation.", encoding="utf-8")
    (source / "b.txt").write_text("Another long enough document for ASTRA corpus preparation and validation.", encoding="utf-8")
    manifest = prepare(source, tmp_path / "out", min_chars=20)
    assert any("invalid JSONL" in item["reason"] for item in manifest["rejected_records"])


def test_unicode_script_counts_are_not_language_labels():
    counts = script_counts("नमस्ते বাংলা தமிழ் తెలుగు ગુજરાતી اردو English ꯃ ᱚ")
    assert counts["devanagari"] > 0
    assert counts["bengali"] > 0
    assert counts["tamil"] > 0
    assert counts["telugu"] > 0
    assert counts["gujarati"] > 0
    assert counts["arabic_urdu_script"] > 0
    assert counts["latin"] > 0
    assert counts["meitei_mayek"] > 0
    assert counts["ol_chiki"] > 0


def test_empty_or_single_document_corpus_fails_clearly(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "only.txt").write_text("This is the only valid document and it is long enough.", encoding="utf-8")
    with pytest.raises(ValueError, match="at least two unique usable documents"):
        prepare(source, tmp_path / "out", min_chars=20)


def test_manifest_hashes_match_prepared_files(tmp_path):
    source = tmp_path / "source"
    write_sources(source)
    output = tmp_path / "prepared"
    manifest = prepare(source, output, validation_ratio=0.34, min_chars=20)
    for item in manifest["prepared_files"]:
        data = (output / item["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == item["sha256"]
    stored = json.loads((output / "prepared_manifest.json").read_text(encoding="utf-8"))
    assert stored["format"] == "astra-prepared-corpus-v1"


def test_training_manifest_verifier_accepts_prepared_corpus_and_rejects_tampering(tmp_path):
    pytest.importorskip("torch")
    from scripts.train_astra_native import verify_prepared_manifest

    source = tmp_path / "source"
    write_sources(source)
    prepared = tmp_path / "prepared"
    prepare(source, prepared, validation_ratio=0.34, min_chars=20)
    manifest = verify_prepared_manifest(prepared)
    assert manifest["format"] == "astra-prepared-corpus-v1"

    target = next((prepared / "train").glob("*.txt"))
    target.write_text(target.read_text(encoding="utf-8") + "tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_prepared_manifest(prepared)


def test_training_manifest_verifier_rejects_missing_manifest(tmp_path):
    pytest.importorskip("torch")
    from scripts.train_astra_native import verify_prepared_manifest
    with pytest.raises(ValueError, match="missing prepared_manifest"):
        verify_prepared_manifest(tmp_path)
