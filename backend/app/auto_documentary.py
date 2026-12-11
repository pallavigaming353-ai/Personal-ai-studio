"""Free, local audio transcription helpers for one-click documentary generation."""

from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from .video import ALLOWED_AUDIO_SUFFIXES, MAX_AUDIO_BYTES


def transcript_from_script(script: str, language: str | None = None) -> dict[str, Any]:
    """Build a transcript result from user-supplied narration when speech models are unavailable.

    Word timestamps are intentionally empty: the renderer uses its clearly identified
    estimated script pacing instead of pretending that an ASR alignment was performed.
    """
    text = " ".join((script or "").split())
    if not text:
        raise HTTPException(status_code=422, detail="Paste the exact narration script or connect a speech transcription worker.")
    return {
        "text": text,
        "words": [],
        "language": language.strip() if language and language.strip() else None,
        "language_probability": None,
        "model": "user-provided-transcript",
        "device": "user",
    }


@lru_cache(maxsize=2)
def _load_whisper_model(model_name: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel
    return WhisperModel(model_name, device=device, compute_type=compute_type)


def transcribe_narration(audio_bytes: bytes, audio_name: str, language: str | None = None) -> dict[str, Any]:
    """Transcribe supplied narration locally with faster-whisper word timestamps."""
    if not audio_bytes:
        raise HTTPException(status_code=422, detail="Upload your narration audio.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds the 100 MB upload limit.")
    suffix = Path(audio_name).suffix.lower()
    if suffix not in ALLOWED_AUDIO_SUFFIXES:
        raise HTTPException(status_code=415, detail="Supported audio formats: MP3, WAV, M4A, AAC, OGG and FLAC.")

    try:
        from faster_whisper import WhisperModel  # noqa: F401 - validate optional local runtime
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Local transcription is not installed on this ASTRA worker. Install the optional "
                "'speech' extra (faster-whisper) on the machine running ASTRA, then retry. "
                "No paid transcription API is used."
            ),
        ) from exc

    model_name = os.environ.get("ASTRA_WHISPER_MODEL", "small").strip() or "small"
    device = os.environ.get("ASTRA_WHISPER_DEVICE", "cpu").strip().lower() or "cpu"
    compute_type = os.environ.get("ASTRA_WHISPER_COMPUTE_TYPE", "int8" if device == "cpu" else "float16")
    try:
        model = _load_whisper_model(model_name, device, compute_type)
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(audio_bytes)
            audio_path = Path(handle.name)
        try:
            segments, info = model.transcribe(
                str(audio_path),
                language=language.strip() if language and language.strip() else None,
                word_timestamps=True,
                vad_filter=True,
                beam_size=5,
            )
            transcript_parts: list[str] = []
            words: list[dict[str, Any]] = []
            for segment in segments:
                text = (segment.text or "").strip()
                if text:
                    transcript_parts.append(text)
                for word in (segment.words or []):
                    token = (word.word or "").strip()
                    if token and word.start is not None and word.end is not None:
                        words.append({
                            "text": token,
                            "start": max(0.0, float(word.start)),
                            "end": max(float(word.start) + 0.01, float(word.end)),
                        })
            transcript = " ".join(transcript_parts).strip()
            if not transcript or not words:
                raise HTTPException(status_code=422, detail="ASTRA could not detect usable speech in this audio.")
            return {
                "text": transcript,
                "words": words,
                "language": getattr(info, "language", None),
                "language_probability": getattr(info, "language_probability", None),
                "model": model_name,
                "device": device,
            }
        finally:
            audio_path.unlink(missing_ok=True)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Local Whisper transcription failed: {str(exc)[:300]}") from exc
