import builtins

import pytest
from fastapi import HTTPException

from app.auto_documentary import transcribe_narration
from app.captions import build_animated_ass_from_words


def test_auto_transcription_requires_local_speech_extra(monkeypatch):
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "faster_whisper":
            raise ImportError("not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(HTTPException) as error:
        transcribe_narration(b"audio", "voice.mp3")
    assert error.value.status_code == 503
    assert "speech" in error.value.detail


def test_word_timed_ass_uses_supplied_word_boundaries():
    ass = build_animated_ass_from_words(
        [
            {"text": "Hello", "start": 1.0, "end": 1.4},
            {"text": "world.", "start": 1.45, "end": 1.9},
        ],
        duration=3.0,
    )
    assert "0:00:01.00" in ass
    assert "0:00:01.90" in ass
    assert "Hello" in ass and "world." in ass
    assert "{\\kf" in ass
    assert "{\\\\kf" not in ass


def test_word_timed_ass_rejects_empty_alignment():
    with pytest.raises(ValueError, match="Word timestamps"):
        build_animated_ass_from_words([], duration=3.0)
