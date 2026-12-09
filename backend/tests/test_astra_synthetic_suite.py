import pytest

from app.native_model import ASTRABPETokenizer, ByteTokenizer
from scripts.run_astra_synthetic_smoke import SYNTHETIC_EVAL_CASES


@pytest.mark.parametrize("label,text", SYNTHETIC_EVAL_CASES)
def test_synthetic_unicode_fixture_round_trips_with_byte_tokenizer(label, text):
    tokenizer = ByteTokenizer()
    ids = tokenizer.encode(text, add_special_tokens=False)
    decoded = tokenizer.decode(ids)
    assert decoded == text, label
    assert "\\ufffd" not in decoded


def test_synthetic_unicode_fixture_round_trips_after_bpe_save_reload(tmp_path):
    training_text = [
        "नमस्ते दुनिया और भाषा मॉडल",
        "Aaj hum ASTRA ka test karenge",
        "Reliable software needs repeatable tests",
        "परिवार 👨‍👩‍👧‍👦 और विज्ञान 🔬",
    ]
    tokenizer = ASTRABPETokenizer.train(training_text * 3, vocab_size=320)
    path = tmp_path / "synthetic-tokenizer.json"
    tokenizer.save(path)
    loaded = ASTRABPETokenizer.load(path)

    for label, text in SYNTHETIC_EVAL_CASES:
        ids = loaded.encode(text, add_special_tokens=False)
        decoded = loaded.decode(ids)
        assert decoded == text, label
        assert "\\ufffd" not in decoded


def test_synthetic_evaluation_cases_have_unique_labels_and_cover_required_scripts():
    labels = [label for label, _ in SYNTHETIC_EVAL_CASES]
    assert len(labels) == len(set(labels))
    assert {
        "hindi_devanagari",
        "english_latin",
        "hinglish_latin",
        "mixed_script",
        "emoji_zwj",
        "unicode_nfd",
    }.issubset(set(labels))
