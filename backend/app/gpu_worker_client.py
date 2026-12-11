"""Authenticated client for ASTRA's optional remote GPU/media worker.

The ASTRA API remains a CPU-friendly cloud control plane. This adapter delegates
transcription and scene generation to a separately hosted worker when configured.
"""
from __future__ import annotations

import base64
import binascii
import io
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx
from fastapi import HTTPException
from PIL import Image

from .config import get_settings
from .video import MAX_TOTAL_VISUAL_BYTES, MAX_VISUAL_BYTES, MAX_VISUAL_FILES

_ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".m4v", ".webm"}
_VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".webm"}
_MAX_RESPONSE_BYTES = (MAX_TOTAL_VISUAL_BYTES * 4 // 3) + (2 * 1024 * 1024)


def worker_is_configured() -> bool:
    settings = get_settings()
    return bool(settings.gpu_worker_url and settings.gpu_worker_token)


def _worker_headers() -> dict[str, str]:
    settings = get_settings()
    if not settings.gpu_worker_url or not settings.gpu_worker_token:
        raise HTTPException(status_code=503, detail="Remote GPU worker is not configured.")
    return {"Authorization": f"Bearer {settings.gpu_worker_token}", "Accept": "application/json"}


def _endpoint(path: str) -> str:
    return urljoin(get_settings().gpu_worker_url.rstrip("/") + "/", path.lstrip("/"))


def get_worker_status() -> dict[str, Any]:
    if not worker_is_configured():
        return {
            "configured": False,
            "connected": False,
            "mode": "procedural_fallback",
            "message": "No remote GPU worker is connected. ASTRA can render illustrative graphics and captions once local speech transcription is installed on the backend.",
            "free_only": True,
        }
    try:
        with httpx.Client(timeout=httpx.Timeout(8.0, connect=4.0), follow_redirects=False) as client:
            response = client.get(_endpoint("/health"), headers=_worker_headers())
            response.raise_for_status()
            payload = response.json()
        if payload.get("status") not in {"ok", "ready"}:
            raise ValueError("Worker health response is not ready.")
        return {
            "configured": True,
            "connected": True,
            "mode": "remote_gpu",
            "worker_name": str(payload.get("worker_name") or "ASTRA GPU Worker")[:80],
            "models": [str(item)[:100] for item in payload.get("models", [])[:30]],
            "free_only": bool(payload.get("free_only", False)),
            "message": "Remote worker is reachable. Generation is permitted only when the worker reports free_only=true.",
        }
    except Exception as exc:
        return {
            "configured": True,
            "connected": False,
            "mode": "procedural_fallback",
            "message": f"Remote GPU worker is unavailable: {str(exc)[:220]}",
            "free_only": True,
        }


def transcribe_with_worker(audio_bytes: bytes, audio_name: str, language: str | None = None) -> dict[str, Any]:
    if not worker_is_configured():
        raise HTTPException(status_code=503, detail="Remote GPU worker is not configured.")
    try:
        with httpx.Client(timeout=httpx.Timeout(600.0, connect=15.0), follow_redirects=False) as client:
            response = client.post(
                _endpoint("/v1/transcribe"),
                headers=_worker_headers(),
                data={"language": language or ""},
                files={"audio": (Path(audio_name).name, audio_bytes, "application/octet-stream")},
            )
            response.raise_for_status()
            payload = response.json()
        words = payload.get("words")
        transcript = str(payload.get("text") or "").strip()
        if not transcript or not isinstance(words, list) or not words:
            raise ValueError("Worker did not return transcript text and word timestamps.")
        if len(words) > 200_000:
            raise ValueError("Worker returned too many word timestamps.")
        normalized = []
        for item in words:
            token = str(item.get("text") or "").strip()
            start, end = float(item["start"]), float(item["end"])
            if token and start >= 0 and end > start:
                normalized.append({"text": token[:120], "start": start, "end": end})
        if not normalized:
            raise ValueError("Worker returned no valid word timestamps.")
        return {
            "text": transcript[:500_000],
            "words": normalized,
            "language": payload.get("language"),
            "language_probability": payload.get("language_probability"),
            "model": str(payload.get("model") or "remote-worker-whisper")[:120],
            "device": str(payload.get("device") or "remote")[:40],
            "worker": True,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Remote transcription failed: {str(exc)[:300]}") from exc


def generate_scene_assets(
    prompt: str,
    scenes: list[dict[str, Any]],
    aspect_ratio: str,
) -> tuple[list[tuple[bytes, str]], dict[str, Any]]:
    if not worker_is_configured():
        raise HTTPException(status_code=503, detail="Remote GPU worker is not configured.")
    request_body = {
        "prompt": prompt[:2000],
        "aspect_ratio": aspect_ratio,
        "output_preference": "video_preferred",
        "free_only": True,
        "allow_paid_apis": False,
        "scenes": [
            {
                "scene_index": index,
                "title": str(scene.get("title") or f"Scene {index}")[:100],
                "narration_excerpt": str(scene.get("narration_excerpt") or "")[:1800],
                "visual_direction": str(scene.get("visual_direction") or "")[:1000],
                "motion": str(scene.get("motion") or "slow_zoom")[:40],
            }
            for index, scene in enumerate(scenes, start=1)
        ],
    }
    try:
        with httpx.Client(timeout=httpx.Timeout(1800.0, connect=20.0), follow_redirects=False) as client:
            response = client.post(
                _endpoint("/v1/generate-scenes"),
                headers=_worker_headers(),
                json=request_body,
            )
            response.raise_for_status()
            if len(response.content) > _MAX_RESPONSE_BYTES:
                raise ValueError("Worker response exceeds ASTRA's 100 MB visual asset limit.")
            payload = response.json()
        if payload.get("free_only") is not True:
            raise ValueError("Worker did not confirm free-only inference; ASTRA rejected the result.")
        raw_assets = payload.get("assets")
        if not isinstance(raw_assets, list) or not raw_assets or len(raw_assets) > min(MAX_VISUAL_FILES, len(scenes)):
            raise ValueError("Worker returned an invalid scene asset list.")
        assets: list[tuple[bytes, str]] = []
        total = 0
        seen_scenes: set[int] = set()
        for item in raw_assets:
            scene_index = int(item["scene_index"])
            if scene_index < 1 or scene_index > len(scenes) or scene_index in seen_scenes:
                raise ValueError("Worker returned a duplicate or out-of-range scene index.")
            seen_scenes.add(scene_index)
            filename = Path(str(item.get("filename") or f"scene_{scene_index}.png")).name
            suffix = Path(filename).suffix.lower()
            if suffix not in _ALLOWED_SUFFIXES:
                raise ValueError("Worker returned an unsupported visual asset format.")
            data = base64.b64decode(str(item.get("data_base64") or ""), validate=True)
            if not data or len(data) > MAX_VISUAL_BYTES:
                raise ValueError("Worker scene asset exceeds ASTRA's 15 MB per-file limit.")
            total += len(data)
            if total > MAX_TOTAL_VISUAL_BYTES:
                raise ValueError("Worker scene assets exceed ASTRA's 100 MB total limit.")
            if suffix not in _VIDEO_SUFFIXES:
                with Image.open(io.BytesIO(data)) as image:
                    image.verify()
            elif not (data[4:8] == b"ftyp" or data.startswith(b"\x1aE\xdf\xa3")):
                raise ValueError("Worker returned a video file with an invalid container signature.")
            assets.append((data, f"worker_scene_{scene_index:02d}{suffix}"))
        if len(assets) != len(scenes):
            raise ValueError("Worker must return exactly one visual asset for each planned scene.")
        return assets, {
            "worker": True,
            "model": str(payload.get("model") or "remote-free-model-router")[:120],
            "models_used": [str(item)[:120] for item in payload.get("models_used", [])[:20]],
            "asset_type": "video" if any(Path(name).suffix.lower() in _VIDEO_SUFFIXES for _, name in assets) else "image",
        }
    except HTTPException:
        raise
    except (binascii.Error, KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Remote scene generation returned invalid data: {str(exc)[:300]}") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Remote scene generation failed: {str(exc)[:300]}") from exc
