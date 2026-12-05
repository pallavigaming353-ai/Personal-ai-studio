import json

import pytest

from scripts.prepare_astra_corpus import prepare
from scripts.audit_astra_corpus import audit


def make_corpus(tmp_path, texts):
    source = tmp_path / "source"
    source.mkdir()
    for index, text in enumerate(texts):
        (source / f"{index}.txt").write_text(text, encoding="utf-8")
    output = tmp_path / "prepared"
    prepare(source, output, validation_ratio=0.25, seed=7, min_chars=20)
    return output


def test_rights_attestation_is_required_for_approval(tmp_path):
    corpus = make_corpus(tmp_path, [
        "ASTRA independent model engineering corpus document number one with enough words.",
        "भारत में स्वतंत्र भाषा मॉडल निर्माण और अनुसंधान के लिए यह एक उपयोगी दस्तावेज़ है।",
        "A third distinct document describes secure software design, evaluation, and testing.",
        "चौथा दस्तावेज़ हिंदी भाषा और तकनीकी अनुसंधान के विषय में पर्याप्त जानकारी देता है।",
    ])
    report = audit(corpus, rights_attested=False)
    assert report["status"] == "BLOCKED"
    assert any("rights_attestation_missing" in item for item in report["blockers"])


def test_rights_attestation_and_clean_corpus_can_be_approved(tmp_path):
    corpus = make_corpus(tmp_path, [
        "ASTRA independent model engineering corpus document number one with enough words.",
        "भारत में स्वतंत्र भाषा मॉडल निर्माण और अनुसंधान के लिए यह एक उपयोगी दस्तावेज़ है।",
        "A third distinct document describes secure software design, evaluation, and testing.",
        "चौथा दस्तावेज़ हिंदी भाषा और तकनीकी अनुसंधान के विषय में पर्याप्त जानकारी देता है।",
    ])
    report = audit(corpus, rights_attested=True)
    assert report["status"] == "APPROVED"
    assert report["prepared_manifest_sha256"]
    assert report["summary"]["document_count"] == 4


def test_email_phone_and_secret_content_block_approval(tmp_path):
    corpus = make_corpus(tmp_path, [
        "This is a sufficiently long training document containing person@example.com and more details.",
        "Another separate sufficiently long text document describing engineering and safe software testing.",
        "A third independent document with an API key sk-abcdefghijklmnopqrstuvwxyz1234567890 in its content.",
        "चौथा दस्तावेज़ हिंदी भाषा और तकनीकी अनुसंधान के विषय में पर्याप्त जानकारी देता है।",
    ])
    report = audit(corpus, rights_attested=True)
    assert report["status"] == "BLOCKED"
    assert report["sensitive_content_findings"]["emails"]
    assert report["sensitive_content_findings"]["secrets"]


def test_script_targets_are_reported_without_claiming_language_identification(tmp_path):
    corpus = make_corpus(tmp_path, [
        "English only document describing independent model training and evaluation procedures.",
        "Another English document describing software engineering, testing, and data quality.",
        "A third English document describing model tokenizer and dataset preparation methods.",
        "One more English document describing reproducibility, training, and evaluation.",
    ])
    report = audit(corpus, rights_attested=True, script_targets={"devanagari": 0.1})
    assert report["script_targets"]["devanagari"]["met"] is False
    assert "script_target_not_met:devanagari" in report["warnings"]
    assert any("not language identification" in item for item in report["limitations"])


def test_near_duplicate_across_splits_blocks_approval(tmp_path):
    shared = " ".join(["model training quality evaluation corpus preparation"] * 20)
    corpus = make_corpus(tmp_path, [
        shared + " unique train ending alpha",
        shared + " unique validation ending beta",
        "A completely unrelated document about Indian history, art, culture, and literature.",
        "यह हिंदी में स्वतंत्र और अलग विषय पर लिखा गया एक पर्याप्त लंबा दस्तावेज़ है।",
    ])
    report = audit(corpus, rights_attested=True, contamination_threshold=0.7)
    assert report["cross_split_contamination"]["matches"]
    assert "train_validation_near_duplicates_detected" in report["blockers"]


def test_tampered_prepared_file_is_rejected(tmp_path):
    corpus = make_corpus(tmp_path, [
        "ASTRA independent model engineering corpus document number one with enough words.",
        "भारत में स्वतंत्र भाषा मॉडल निर्माण और अनुसंधान के लिए यह एक उपयोगी दस्तावेज़ है।",
        "A third distinct document describes secure software design, evaluation, and testing.",
        "चौथा दस्तावेज़ हिंदी भाषा और तकनीकी अनुसंधान के विषय में पर्याप्त जानकारी देता है।",
    ])
    target = next((corpus / "train").glob("*.txt"))
    target.write_text(target.read_text(encoding="utf-8") + "changed", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        audit(corpus, rights_attested=True)


def test_trainer_requires_approved_quality_report_bound_to_manifest(tmp_path):
    pytest.importorskip("torch")
    from scripts.train_astra_native import verify_quality_approval

    corpus = make_corpus(tmp_path, [
        "ASTRA independent model engineering corpus document number one with enough words.",
        "भारत में स्वतंत्र भाषा मॉडल निर्माण और अनुसंधान के लिए यह एक उपयोगी दस्तावेज़ है।",
        "A third distinct document describes secure software design, evaluation, and testing.",
        "चौथा दस्तावेज़ हिंदी भाषा और तकनीकी अनुसंधान के विषय में पर्याप्त जानकारी देता है।",
    ])
    with pytest.raises(ValueError, match="no quality_report.json"):
        verify_quality_approval(corpus)
    report = audit(corpus, rights_attested=True)
    (corpus / "quality_report.json").write_text(json.dumps(report), encoding="utf-8")
    assert verify_quality_approval(corpus)["status"] == "APPROVED"

    report["status"] = "BLOCKED"
    (corpus / "quality_report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="not APPROVED"):
        verify_quality_approval(corpus)


def test_trainer_rejects_quality_report_for_another_manifest(tmp_path):
    pytest.importorskip("torch")
    from scripts.train_astra_native import verify_quality_approval

    corpus = make_corpus(tmp_path, [
        "ASTRA independent model engineering corpus document number one with enough words.",
        "भारत में स्वतंत्र भाषा मॉडल निर्माण और अनुसंधान के लिए यह एक उपयोगी दस्तावेज़ है।",
        "A third distinct document describes secure software design, evaluation, and testing.",
        "चौथा दस्तावेज़ हिंदी भाषा और तकनीकी अनुसंधान के विषय में पर्याप्त जानकारी देता है।",
    ])
    report = audit(corpus, rights_attested=True)
    report["prepared_manifest_sha256"] = "0" * 64
    (corpus / "quality_report.json").write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        verify_quality_approval(corpus)
