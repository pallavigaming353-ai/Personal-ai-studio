import pytest

from scripts.evaluate_astra_tokenizer import bounded_documents, measure_tokenizer
from app.native_model import ASTRABPETokenizer, ByteTokenizer


def test_measure_tokenizer_checks_round_trip_for_hindi_and_mixed_script():
    docs = [
        ("hindi.txt", "नमस्ते दुनिया"),
        ("mixed.txt", "ASTRA SECURITY सुरक्षा 123"),
    ]
    metrics = measure_tokenizer(ByteTokenizer(), docs)
    assert metrics["documents"] == 2
    assert metrics["round_trip_exact"] is True
    assert metrics["replacement_character_count"] == 0
    assert metrics["tokens"] == metrics["utf8_bytes"]
    assert set(metrics["dominant_unicode_script_groups"]) == {"devanagari", "latin"}


def test_bpe_tokenizer_reduces_or_matches_byte_token_count_and_round_trips():
    docs = [("one.txt", "hello hello नमस्ते नमस्ते")]
    tokenizer = ASTRABPETokenizer.train([docs[0][1]] * 4, vocab_size=300)
    byte_metrics = measure_tokenizer(ByteTokenizer(), docs)
    bpe_metrics = measure_tokenizer(tokenizer, docs)
    assert bpe_metrics["round_trip_exact"] is True
    assert bpe_metrics["replacement_character_count"] == 0
    assert bpe_metrics["tokens"] <= byte_metrics["tokens"]


def test_bounded_documents_obeys_character_and_document_caps(tmp_path):
    (tmp_path / "a.txt").write_text("abcdefgh", encoding="utf-8")
    (tmp_path / "b.txt").write_text("ijklmnop", encoding="utf-8")
    docs = bounded_documents(tmp_path, max_chars=11, max_documents=2)
    assert [text for _, text in docs] == ["abcdefgh", "ijk"]
    assert sum(len(text) for _, text in docs) == 11


def test_bounded_documents_rejects_invalid_limits(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        bounded_documents(tmp_path, max_chars=0, max_documents=2)
