"""Remote GPU worker bridge for ASTRA.

Runs beside ComfyUI on a GPU host. No paid inference provider is used: all
visual generation is delegated to the operator's local ComfyUI workflows.
"""
from __future__ import annotations

import base64
import copy
import json
import os
import secrets
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

app = FastAPI(title="ASTRA Free GPU Worker", version="1.0.0")
COMFY_URL = os.environ.get("ASTRA_COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/") + "/"
WORKFLOW_PATH = Path(os.environ.get("ASTRA_COMFYUI_WORKFLOW", "./workflow_api.json"))
WORKFLOW_CATALOG_PATH = Path(os.environ.get("ASTRA_COMFYUI_WORKFLOW_CATALOG", "./model_workflows.json"))
TOKEN = os.environ.get("ASTRA_WORKER_TOKEN", "")
FREE_ONLY = os.environ.get("ASTRA_WORKER_FREE_ONLY", "true").lower() == "true"
MODEL_LABEL = os.environ.get("ASTRA_WORKER_MODEL_LABEL", "ComfyUI configured free model")
WHISPER_MODEL = os.environ.get("ASTRA_WHISPER_MODEL", "small")
WHISPER_DEVICE = os.environ.get("ASTRA_WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE = os.environ.get("ASTRA_WHISPER_COMPUTE_TYPE", "int8" if WHISPER_DEVICE == "cpu" else "float16")
MAX_AUDIO_BYTES = 100 * 1024 * 1024
MAX_SCENES = 20
MAX_ASSET_BYTES = 15 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024
_ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov", ".m4v", ".webm"}
_generation_lock = threading.Lock()


class SceneInput(BaseModel):
    scene_index: int = Field(ge=1, le=MAX_SCENES)
    title: str = Field(max_length=100)
    narration_excerpt: str = Field(max_length=1800)
    visual_direction: str = Field(max_length=1000)
    motion: str = Field(default="slow_zoom", max_length=40)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=2000)
    aspect_ratio: str = Field(pattern="^(16:9|9:16|1:1)$")
    output_preference: str = "video_preferred"
    free_only: bool = True
    allow_paid_apis: bool = False
    scenes: list[SceneInput] = Field(min_length=1, max_length=MAX_SCENES)


def _authorize(authorization: str | None) -> None:
    if not TOKEN:
        raise HTTPException(status_code=503, detail="ASTRA_WORKER_TOKEN is not configured.")
    supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not secrets.compare_digest(supplied, TOKEN):
        raise HTTPException(status_code=401, detail="Invalid ASTRA worker token.")


def _comfy_get(path: str, params: dict | None = None) -> httpx.Response:
    with httpx.Client(timeout=httpx.Timeout(45.0, connect=10.0), follow_redirects=False) as client:
        response = client.get(urljoin(COMFY_URL, path.lstrip("/")), params=params)
        response.raise_for_status()
        return response


def _comfy_post(path: str, payload: dict) -> dict:
    with httpx.Client(timeout=httpx.Timeout(90.0, connect=10.0), follow_redirects=False) as client:
        response = client.post(urljoin(COMFY_URL, path.lstrip("/")), json=payload)
        response.raise_for_status()
        return response.json()


def _replace_placeholders(value: Any, replacements: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        return {key: _replace_placeholders(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_placeholders(item, replacements) for item in value]
    if isinstance(value, str):
        if value in replacements:
            return replacements[value]
        result = value
        for key, replacement in replacements.items():
            result = result.replace(key, str(replacement))
        return result
    return value


def _workflow_catalog() -> list[dict[str, Any]]:
    if WORKFLOW_CATALOG_PATH.is_file():
        data = json.loads(WORKFLOW_CATALOG_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise RuntimeError("Model workflow catalogue must be a JSON array.")
        return [item for item in data if isinstance(item, dict) and item.get("enabled", True)]
    if WORKFLOW_PATH.is_file():
        return [{"model": MODEL_LABEL, "kind": "video", "path": str(WORKFLOW_PATH), "priority": 10, "min_vram_gb": 0}]
    return []


def _available_vram_gb() -> float | None:
    try:
        devices = _comfy_get("/system_stats").json().get("devices", [])
        values = [float(device.get("vram_free", 0)) / (1024 ** 3) for device in devices if device.get("vram_free")]
        return max(values) if values else None
    except Exception:
        return None


def _workflow_candidates(output_preference: str) -> list[dict[str, Any]]:
    catalog = _workflow_catalog()
    available_vram = _available_vram_gb()
    def compatible(item: dict[str, Any]) -> bool:
        path = Path(str(item.get("path") or ""))
        if not path.is_file():
            return False
        minimum = float(item.get("min_vram_gb", 0) or 0)
        if minimum > 0 and (available_vram is None or available_vram < minimum):
            return False
        return item.get("kind") in {"video", "image"}
    candidates = [item for item in catalog if compatible(item)]
    candidates.sort(key=lambda item: int(item.get("priority", 100)))
    preferred = "video" if output_preference == "video_preferred" else "image"
    return [item for kind in (preferred, "image" if preferred == "video" else "video") for item in candidates if item.get("kind") == kind]


def _workflow_for_scene(scene: SceneInput, request: GenerateRequest, model_entry: dict[str, Any]) -> dict:
    workflow_path = Path(str(model_entry["path"]))
    template = json.loads(workflow_path.read_text(encoding="utf-8"))
    if not isinstance(template, dict) or not template:
        raise RuntimeError("ComfyUI workflow template must be a non-empty API-format object.")
    dimensions = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (1024, 1024)}
    width, height = dimensions[request.aspect_ratio]
    prompt_text = (
        f"{request.prompt}\\nScene {scene.scene_index}: {scene.title}\\n"
        f"Narration context: {scene.narration_excerpt}\\n"
        f"Visual direction: {scene.visual_direction}\\n"
        "Cinematic documentary footage, coherent realistic scene, no subtitles, no watermark."
    )
    replacements = {
        "{{PROMPT}}": prompt_text,
        "{{NEGATIVE_PROMPT}}": "watermark, subtitles, captions, distorted text, low quality, duplicate subjects",
        "{{SCENE_TITLE}}": scene.title,
        "{{WIDTH}}": width,
        "{{HEIGHT}}": height,
        "{{SEED}}": secrets.randbelow(2**31 - 1),
        "{{FRAMES}}": int(os.environ.get("ASTRA_WORKER_SCENE_FRAMES", "81")),
        "{{FPS}}": int(os.environ.get("ASTRA_WORKER_SCENE_FPS", "16")),
    }
    return _replace_placeholders(copy.deepcopy(template), replacements)


def _wait_for_comfy_result(prompt_id: str, timeout_seconds: int = 1800) -> dict:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        response = _comfy_get(f"/history/{prompt_id}")
        history = response.json()
        item = history.get(prompt_id) or {}
        if item.get("outputs"):
            return item["outputs"]
        if item.get("status", {}).get("status_str") == "error":
            raise RuntimeError("ComfyUI reported a workflow execution error.")
        time.sleep(2)
    raise TimeoutError("ComfyUI generation exceeded the 30-minute worker limit.")


def _download_first_media(outputs: dict) -> tuple[bytes, str]:
    candidates = []
    for node_output in outputs.values():
        for key in ("videos", "gifs", "images"):
            entries = node_output.get(key, [])
            if isinstance(entries, list):
                for entry in entries:
                    filename = Path(str(entry.get("filename") or "")).name
                    suffix = Path(filename).suffix.lower()
                    if filename and suffix in _ALLOWED_EXTENSIONS:
                        priority = 0 if suffix in {".mp4", ".mov", ".m4v", ".webm"} else 1
                        candidates.append((priority, filename, str(entry.get("subfolder") or ""), str(entry.get("type") or "output")))
    if not candidates:
        raise RuntimeError("ComfyUI workflow completed but returned no supported image/video output.")
    candidates.sort(key=lambda item: item[0])
    _, filename, subfolder, file_type = candidates[0]
    if ".." in Path(subfolder).parts or Path(subfolder).is_absolute():
        raise RuntimeError("ComfyUI returned an invalid output subfolder.")
    response = _comfy_get("/view", {"filename": filename, "subfolder": subfolder, "type": file_type})
    data = response.content
    if not data or len(data) > MAX_ASSET_BYTES:
        raise RuntimeError("Generated scene exceeds the 15 MB ASTRA per-asset limit.")
    return data, filename


def _transcribe(audio_path: str, language: str | None) -> dict:
    from faster_whisper import WhisperModel
    model = _load_whisper_model(WHISPER_MODEL, WHISPER_DEVICE, WHISPER_COMPUTE)
    segments, info = model.transcribe(
        audio_path,
        language=language or None,
        word_timestamps=True,
        vad_filter=True,
        beam_size=5,
    )
    text_parts, words = [], []
    for segment in segments:
        if segment.text and segment.text.strip():
            text_parts.append(segment.text.strip())
        for word in segment.words or []:
            token = (word.word or "").strip()
            if token and word.start is not None and word.end is not None:
                words.append({"text": token, "start": max(0.0, float(word.start)), "end": max(float(word.start) + 0.01, float(word.end))})
    transcript = " ".join(text_parts).strip()
    if not transcript or not words:
        raise ValueError("No speech or word timestamps were detected in the supplied narration.")
    return {
        "text": transcript,
        "words": words,
        "language": getattr(info, "language", None),
        "language_probability": getattr(info, "language_probability", None),
        "model": WHISPER_MODEL,
        "device": WHISPER_DEVICE,
    }


@lru_cache(maxsize=2)
def _load_whisper_model(model_name: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel
    return WhisperModel(model_name, device=device, compute_type=compute_type)


@app.get("/health")
def health():
    try:
        _comfy_get("/system_stats")
        candidates = _workflow_candidates("video_preferred")
        ready = bool(candidates)
    except Exception:
        candidates, ready = [], False
    return {
        "status": "ready" if ready and TOKEN and FREE_ONLY else "unavailable",
        "worker_name": "ASTRA Free GPU Worker",
        "models": [str(item.get("model") or "ComfyUI model")[:100] for item in candidates],
        "free_only": FREE_ONLY,
        "comfyui_ready": ready,
        "available_vram_gb": _available_vram_gb() if ready else None,
    }

@app.post("/v1/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    language: str = Form(default=""),
    authorization: str | None = Header(default=None),
):
    _authorize(authorization)
    suffix = Path(audio.filename or "narration.wav").suffix.lower()
    if suffix not in {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}:
        raise HTTPException(status_code=415, detail="Unsupported narration audio format.")
    data = await audio.read(MAX_AUDIO_BYTES + 1)
    await audio.close()
    if not data or len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio must be between 1 byte and 100 MB.")
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(data)
        path = handle.name
    try:
        return await run_in_threadpool(_transcribe, path, language.strip() or None)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Worker transcription failed: {str(exc)[:250]}") from exc
    finally:
        Path(path).unlink(missing_ok=True)


@app.post("/v1/generate-scenes")
def generate_scenes(payload: GenerateRequest, authorization: str | None = Header(default=None)):
    _authorize(authorization)
    if not FREE_ONLY or not payload.free_only or payload.allow_paid_apis:
        raise HTTPException(status_code=403, detail="ASTRA worker is configured for free-only inference; paid APIs are forbidden.")
    if len(payload.scenes) > MAX_SCENES:
        raise HTTPException(status_code=413, detail="Too many scenes in one generation request.")
    candidates = _workflow_candidates(payload.output_preference)
    if not candidates:
        raise HTTPException(status_code=503, detail="No compatible ComfyUI model workflow is installed for this GPU.")
    assets, total, selected_models = [], 0, []
    with _generation_lock:
        for scene in payload.scenes:
            last_error = None
            generated = None
            for model_entry in candidates:
                try:
                    workflow = _workflow_for_scene(scene, payload, model_entry)
                    queued = _comfy_post("/prompt", {"prompt": workflow})
                    prompt_id = queued.get("prompt_id")
                    if not prompt_id:
                        raise RuntimeError("ComfyUI did not accept the generation workflow.")
                    outputs = _wait_for_comfy_result(str(prompt_id))
                    generated = _download_first_media(outputs)
                    selected_models.append(str(model_entry.get("model") or "ComfyUI model"))
                    break
                except Exception as exc:
                    last_error = exc
            if generated is None:
                raise HTTPException(
                    status_code=502,
                    detail=f"No configured free model could generate scene {scene.scene_index}: {str(last_error)[:220]}",
                )
            data, filename = generated
            total += len(data)
            if total > MAX_TOTAL_BYTES:
                raise HTTPException(status_code=413, detail="Generated scenes exceed ASTRA's 100 MB total limit.")
            assets.append({
                "scene_index": scene.scene_index,
                "filename": filename,
                "data_base64": base64.b64encode(data).decode("ascii"),
            })
    return {"free_only": True, "model": "ASTRA Auto Model Router", "models_used": sorted(set(selected_models)), "assets": assets}
