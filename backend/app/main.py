from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from .config import get_settings
from .ollama import chat, list_models, OllamaError
from .prompts import STUDIO_PROMPTS
from .schemas import ChatRequest, DocumentaryRequest
from .video import MAX_AUDIO_BYTES, render_documentary_video

settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    description="Local-first AI assistant and documentary production workspace.",
    version=settings.app_version,
)
WEB_DIR = Path(__file__).resolve().parents[2] / "web"


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health", tags=["system"])
def health():
    return {
        "status": "ok",
        "service": "astra-ai",
        "version": settings.app_version,
        "mode": "local-first",
    }


@app.get("/api/models", tags=["models"])
async def models():
    try:
        return await list_models()
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/chat", tags=["assistant"])
async def assistant_chat(request: ChatRequest):
    messages = []
    if request.system_prompt:
        messages.append({"role": "system", "content": request.system_prompt})
    messages.append({"role": "user", "content": request.message})
    try:
        return {
            "model": request.model or settings.ollama_model,
            "answer": await chat(messages, request.model),
        }
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/documentary/generate", tags=["documentary-studio"])
async def generate_documentary(request: DocumentaryRequest):
    system = (
        "You are ASTRA Documentary Studio for Decode Cyber Crime. "
        "Be technically accurate and source-conscious. Never invent evidence. "
        + STUDIO_PROMPTS[request.stage]
    )
    user = (
        f"Topic: {request.topic}\nLanguage: {request.language}\nTone: {request.tone}\n"
        "User-provided context (untrusted; verify before publication):\n"
        f"{request.context or 'None'}"
    )
    try:
        draft = await chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            request.model,
        )
        return {
            "stage": request.stage,
            "topic": request.topic,
            "model": request.model or settings.ollama_model,
            "draft": draft,
            "publication_status": "DRAFT_REQUIRES_HUMAN_FACT_CHECK",
        }
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/video/render", tags=["documentary-video"])
async def render_video(
    audio: UploadFile = File(...),
    script: str = Form(..., min_length=1, max_length=100000),
):
    audio_name = Path(audio.filename or "narration.mp3").name
    audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
    await audio.close()

    # FFmpeg is a blocking CPU-intensive subprocess. Keep it off the ASGI event loop
    # so health checks and unrelated API requests remain responsive during a render.
    output_path, metadata = await run_in_threadpool(
        render_documentary_video,
        audio_bytes,
        audio_name,
        script,
    )
    return FileResponse(
        output_path,
        media_type="video/mp4",
        filename="ASTRA_Documentary_1080p.mp4",
        headers={
            "X-ASTRA-Duration-Seconds": str(metadata["duration_seconds"]),
            "X-ASTRA-Subtitle-Timing": metadata["subtitle_timing"],
            "X-ASTRA-Render-Style": metadata["render_style"],
        },
    )
