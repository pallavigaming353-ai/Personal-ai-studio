import ipaddress
import json
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.openapi.utils import get_openapi
from starlette.concurrency import run_in_threadpool

from .config import get_settings
from .clerk_auth import ClerkAuthenticationError, resolve_astra_identity, verify_clerk_token
from .memory import (
    add_memory,
    create_conversation,
    create_project,
    delete_conversation,
    delete_memory,
    delete_project,
    get_conversation,
    initialize_store,
    list_conversations,
    list_memories,
    list_projects,
    move_conversation,
    rename_conversation,
    recent_turns,
    save_turn,
)
from .runtime import OllamaError, chat, list_models
from .prompts import ASTRA_SYSTEM_PROMPT, STUDIO_PROMPTS
from .schemas import (
    ChatRequest,
    ConversationCreateRequest,
    ConversationMoveRequest,
    ConversationRenameRequest,
    DocumentaryRequest,
    MemoryCreateRequest,
    ProjectCreateRequest,
    ScenePlanRequest,
    SceneAssetsRequest,
)
from .video import MAX_AUDIO_BYTES, MAX_VISUAL_BYTES, MAX_VISUAL_FILES, render_documentary_video
from .video_job_store import (
    create_video_job as store_create_video_job,
    get_video_job as store_get_video_job,
    initialize_video_job_store,
    list_video_jobs as store_list_video_jobs,
    prune_video_jobs,
    update_video_job as store_update_video_job,
)

from .scene_planner import build_scene_plan
from .scene_assets import generate_scene_visual
from .gpu_worker_client import get_worker_status, generate_scene_assets as generate_remote_scene_assets, transcribe_with_worker, worker_is_configured
import base64
from .approval_store import initialize_approval_store
from .approvals import router as approvals_router
from .evidence_store import initialize_evidence_store
from .evidence import router as evidence_router
from .research_api import router as research_router
from .evidence_answer import router as evidence_answer_router
from .intelligence import router as intelligence_router
from .connectors import router as connectors_router, initialize_connector_store
from .native_monitor import router as native_monitor_router
from .media_models import router as media_models_router

settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_store()
    initialize_approval_store()
    initialize_evidence_store()
    initialize_connector_store()
    initialize_video_job_store()
    yield


app = FastAPI(
    title=settings.app_name,
    description="Local-first AI assistant and documentary production workspace.",
    version=settings.app_version,
    lifespan=lifespan,
)
def _is_loopback_client(request: Request) -> bool:
    host = request.client.host if request.client else ""
    if host == "testclient":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@app.middleware("http")
async def protect_remote_api(request: Request, call_next):
    path = request.url.path
    if not path.startswith("/api/") or request.method == "OPTIONS":
        return await call_next(request)
    token = ""
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token:
        return JSONResponse(status_code=401, content={"detail": "Authentication required."})
    try:
        claims = verify_clerk_token(token)
        request.state.astra_user = resolve_astra_identity(claims)
    except ClerkAuthenticationError as exc:
        return JSONResponse(status_code=401, content={"detail": str(exc)})
    except Exception:
        return JSONResponse(status_code=503, content={"detail": "ASTRA account service is temporarily unavailable."})
    # Native diagnostics enforce a separate explicit Clerk-admin allowlist
    # in their router; all other APIs scope data to this verified identity.
    return await call_next(request)


def _owner_id(request: Request) -> str:
    user = getattr(request.state, "astra_user", None)
    if not user or not user.get("id"):
        raise HTTPException(status_code=401, detail="Authentication required.")
    return str(user["id"])


# Keep CORS outside the authentication middleware so 401/503 responses
# also carry Access-Control-Allow-Origin for browser clients.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins_list,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
    allow_credentials=True,
    max_age=600,
)


app.include_router(media_models_router)


WEB_DIR = Path(__file__).resolve().parents[2] / "web"


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/auth/me", tags=["authentication"])
def current_account(request: Request):
    user = request.state.astra_user
    return {"authenticated": True, "user_id": user["id"], "email": user.get("email"), "provider": "google"}


@app.get("/health", tags=["system"])
def health():
    return {
        "status": "ok",
        "service": "astra-ai",
        "version": settings.app_version,
        "mode": "local-first",
        "intelligence": ["conversation_memory", "user_managed_memory"],
    }




@app.post("/api/models/test", tags=["models"])
async def test_model_provider(request: Request):
    """Authenticated live inference test for a single configured provider."""
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="A JSON request body is required.") from exc
    provider = str(payload.get("provider", "")).strip().lower() if isinstance(payload, dict) else ""
    if provider not in {"astra_native", "openai_compatible", "ollama"}:
        raise HTTPException(status_code=422, detail="Choose a supported ASTRA model provider.")
    from .runtime import test_provider
    return await test_provider(provider)


@app.get("/api/models", tags=["models"])
async def models():
    try:
        return await list_models()
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc



# In-process job registry lets model inference continue while the browser is backgrounded.
# A backend restart/redeploy clears these jobs; durable queueing is a later hardening step.
_CHAT_JOBS: dict[str, dict] = {}


async def _run_chat_job(job_id: str, messages: list[dict[str, str]], model: str | None) -> None:
    job = _CHAT_JOBS.get(job_id)
    if not job:
        return
    job["status"] = "running"
    try:
        answer = await chat(messages, model)
        save_turn(job["conversation_id"], "assistant", answer, owner_id=job["owner_id"])
        job.update({"status": "completed", "answer": answer})
    except Exception as exc:
        job.update({"status": "failed", "error": str(exc)[:500]})


@app.post("/api/chat/jobs", status_code=202, tags=["assistant"])
async def create_chat_job(request: ChatRequest, background_tasks: BackgroundTasks, http_request: Request):
    owner_id = _owner_id(http_request)
    try:
        conversation_id = create_conversation(request.conversation_id, owner_id=owner_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    saved_memories = list_memories(owner_id=owner_id)
    memory_context = ""
    if saved_memories:
        memory_context = "\n\nUser-approved saved context (reference only; may be outdated):\n" + "\n".join(
            f"- {item['content']}" for item in saved_memories[:50]
        )
    messages = [{"role": "system", "content": ASTRA_SYSTEM_PROMPT + memory_context}]
    messages.extend(recent_turns(conversation_id, owner_id=owner_id))
    if request.reasoning_mode == "think":
        messages.append({
            "role": "system",
            "content": (
                "Use the higher-deliberation mode: carefully check assumptions, compare plausible "
                "approaches, and verify the answer for consistency before responding. Do not "
                "reveal private chain-of-thought; provide the answer with a concise rationale "
                "and important caveats when useful."
            ),
        })
    messages.append({"role": "user", "content": request.message})
    save_turn(conversation_id, "user", request.message, owner_id=owner_id)
    job_id = str(uuid4())
    _CHAT_JOBS[job_id] = {"status": "queued", "conversation_id": conversation_id, "owner_id": owner_id}
    background_tasks.add_task(_run_chat_job, job_id, messages, request.model)
    return {"job_id": job_id, "conversation_id": conversation_id, "status": "queued"}


@app.get("/api/chat/jobs/{job_id}", tags=["assistant"])
def get_chat_job(job_id: str, request: Request):
    job = _CHAT_JOBS.get(job_id)
    if not job or job.get("owner_id") != _owner_id(request):
        raise HTTPException(status_code=404, detail="Chat job not found; the backend may have restarted.")
    return {"job_id": job_id, **job}


@app.post("/api/chat", tags=["assistant"])
async def assistant_chat(request: ChatRequest, http_request: Request):
    owner_id = _owner_id(http_request)
    try:
        conversation_id = create_conversation(request.conversation_id, owner_id=owner_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    saved_memories = list_memories(owner_id=owner_id)
    memory_context = ""
    if saved_memories:
        memory_context = "\n\nUser-approved saved context (reference only; may be outdated):\n" + "\n".join(
            f"- {item['content']}" for item in saved_memories[:50]
        )
    messages = [{"role": "system", "content": ASTRA_SYSTEM_PROMPT + memory_context}]
    messages.extend(recent_turns(conversation_id, owner_id=owner_id))
    messages.append({"role": "user", "content": request.message})

    # Persist the user turn before inference so refreshes or provider timeouts
    # cannot silently discard the message. The assistant turn is saved only on success.
    save_turn(conversation_id, "user", request.message, owner_id=owner_id)
    try:
        answer = await chat(messages, request.model)
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    save_turn(conversation_id, "assistant", answer, owner_id=owner_id)
    return {
        "conversation_id": conversation_id,
        "model": request.model or (
            "astra-native" if settings.model_provider == "astra_native"
            else settings.ollama_model if settings.model_provider == "ollama"
            else settings.compatible_model
            ),
        "answer": answer,
        "history_turns_in_context": len(messages) - 2,
    }


@app.post("/api/conversations", tags=["assistant"])
def new_conversation(request: ConversationCreateRequest, http_request: Request):
    owner_id = _owner_id(http_request)
    try:
        identifier = create_conversation(title=request.title, project_id=request.project_id, owner_id=owner_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"id": identifier, "title": request.title, "project_id": request.project_id}


@app.get("/api/conversations", tags=["assistant"])
def conversations(request: Request, project_id: str | None = None):
    if project_id and project_id != "none":
        try:
            UUID(project_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="project_id must be a valid UUID") from exc
    return {"items": list_conversations(project_id, owner_id=_owner_id(request))}


@app.get("/api/conversations/{conversation_id}", tags=["assistant"])
def conversation_detail(conversation_id: str, request: Request):
    try:
        UUID(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="conversation_id must be a valid UUID") from exc
    item = get_conversation(conversation_id, owner_id=_owner_id(request))
    if not item:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return item


@app.patch("/api/conversations/{conversation_id}", tags=["assistant"])
def rename_chat(conversation_id: str, request: ConversationRenameRequest, http_request: Request):
    try:
        UUID(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="conversation_id must be a valid UUID") from exc
    try:
        if not rename_conversation(conversation_id, request.title, owner_id=_owner_id(http_request)):
            raise HTTPException(status_code=404, detail="Conversation not found")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"updated": True, "id": conversation_id, "title": " ".join(request.title.strip().split())}


@app.patch("/api/conversations/{conversation_id}/project", tags=["assistant"])
def assign_conversation_project(conversation_id: str, request: ConversationMoveRequest, http_request: Request):
    try:
        UUID(conversation_id)
        if request.project_id:
            UUID(request.project_id)
        if not move_conversation(conversation_id, request.project_id, owner_id=_owner_id(http_request)):
            raise HTTPException(status_code=404, detail="Conversation not found")
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"updated": True, "id": conversation_id, "project_id": request.project_id}


@app.get("/api/projects", tags=["projects"])
def projects(request: Request):
    return {"items": list_projects(owner_id=_owner_id(request))}


@app.post("/api/projects", tags=["projects"])
def new_project(request: ProjectCreateRequest, http_request: Request):
    try:
        return create_project(request.name, owner_id=_owner_id(http_request))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.delete("/api/projects/{project_id}", tags=["projects"])
def remove_project(project_id: str, request: Request):
    try:
        UUID(project_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="project_id must be a valid UUID") from exc
    if not delete_project(project_id, owner_id=_owner_id(request)):
        raise HTTPException(status_code=404, detail="Project not found")
    return {"deleted": True, "id": project_id}


@app.get("/api/memory", tags=["memory"])
def get_memory(request: Request):
    items = list_memories(owner_id=_owner_id(request))
    return {"items": items, "count": len(items)}


@app.post("/api/memory", tags=["memory"])
def create_memory(request: MemoryCreateRequest, http_request: Request):
    try:
        return add_memory(request.content, owner_id=_owner_id(http_request))
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.delete("/api/memory/{memory_id}", tags=["memory"])
def remove_memory(memory_id: str, request: Request):
    try:
        UUID(memory_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="memory_id must be a valid UUID") from exc
    if not delete_memory(memory_id, owner_id=_owner_id(request)):
        raise HTTPException(status_code=404, detail="Memory item not found")
    return {"deleted": True, "id": memory_id}


@app.delete("/api/conversations/{conversation_id}", tags=["memory"])
def remove_conversation(conversation_id: str, request: Request):
    try:
        UUID(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="conversation_id must be a valid UUID") from exc
    if not delete_conversation(conversation_id, owner_id=_owner_id(request)):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": True, "id": conversation_id}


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
            "model": request.model or (
                "astra-native" if settings.model_provider == "astra_native"
                else settings.ollama_model if settings.model_provider == "ollama"
                else settings.compatible_model
                ),
            "draft": draft,
            "publication_status": "DRAFT_REQUIRES_HUMAN_FACT_CHECK",
        }
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc



@app.post("/api/documentary/scene-plan", tags=["documentary-studio"])
def create_documentary_scene_plan(request: ScenePlanRequest):
    try:
        return build_scene_plan(request.script, request.visual_count)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/documentary/scene-assets", tags=["documentary-studio"])
def create_documentary_scene_assets(request: SceneAssetsRequest):
    assets = []
    for index, scene in enumerate(request.scenes, start=1):
        try:
            png_bytes = generate_scene_visual(scene.title, scene.visual_direction, index)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        assets.append({
            "asset_index": index - 1,
            "filename": f"astra_scene_{index:02d}.png",
            "mime_type": "image/png",
            "base64": base64.b64encode(png_bytes).decode("ascii"),
            "label": "Illustrative graphic — not verified evidence",
        })
    return {
        "generator": "astra_procedural_graphics_v1",
        "note": "Original vector-style illustrative graphics. Not real screenshots, photographs, evidence or AI-generated footage.",
        "assets": assets,
    }



@app.get("/api/media/worker-status", tags=["documentary-studio"])
async def media_worker_status(request: Request):
    """Report whether the optional remote GPU worker is configured and reachable."""
    _owner_id(request)
    return await run_in_threadpool(get_worker_status)


@app.post("/api/documentary/auto-generate", status_code=202, tags=["documentary-studio"])
async def auto_generate_documentary(
    request: Request,
    background_tasks: BackgroundTasks,
    prompt: str = Form(..., min_length=3, max_length=2000),
    audio: UploadFile = File(...),
    title: str = Form(default="ASTRA Documentary", max_length=120),
    language: str | None = Form(default=None, max_length=20),
    script: str | None = Form(default=None, max_length=100000),
    aspect_ratio: str = Form(default="16:9", pattern="^(16:9|9:16|1:1)$"),
    caption_style: str = Form(default="cinematic", pattern="^(cinematic|investigative|breaking_news|minimal)$"),
):
    """One-click cloud workflow: remote free GPU worker when available, procedural fallback otherwise."""
    owner_id = _owner_id(request)
    audio_name = Path(audio.filename or "narration.mp3").name
    audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
    await audio.close()
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds the 100 MB upload limit.")

    worker_status = await run_in_threadpool(get_worker_status) if worker_is_configured() else {"connected": False, "free_only": True}
    supplied_script = " ".join((script or "").split())
    if worker_status.get("connected") and worker_status.get("free_only") is True:
        try:
            transcript_result = await run_in_threadpool(transcribe_with_worker, audio_bytes, audio_name, language)
        except HTTPException:
            if supplied_script:
                from .auto_documentary import transcript_from_script
                transcript_result = transcript_from_script(supplied_script, language)
            else:
                from .auto_documentary import transcribe_narration
                transcript_result = await run_in_threadpool(transcribe_narration, audio_bytes, audio_name, language)
    elif supplied_script:
        from .auto_documentary import transcript_from_script
        transcript_result = transcript_from_script(supplied_script, language)
    else:
        from .auto_documentary import transcribe_narration
        transcript_result = await run_in_threadpool(transcribe_narration, audio_bytes, audio_name, language)
    transcript = transcript_result["text"]
    plan = build_scene_plan(transcript)
    scenes = plan["scenes"]
    if not scenes:
        raise HTTPException(status_code=422, detail="ASTRA could not create a scene plan from the narration.")

    # Prefer genuine model-generated clips/images from a verified free-only remote GPU worker.
    # If unavailable, retain ASTRA's original procedural illustrations as an honest fallback.
    remote_visual_result = None
    visuals: list[tuple[bytes, str]] = []
    if worker_status.get("connected") and worker_status.get("free_only") is True:
        try:
            visuals, remote_visual_result = await run_in_threadpool(
                generate_remote_scene_assets, prompt, scenes, aspect_ratio
            )
        except HTTPException:
            visuals = []
    word_timestamps = transcript_result["words"]
    timeline_entries = None
    if word_timestamps:
        timeline_entries = []
        total_words = max(1, sum(len(scene["narration_excerpt"].split()) for scene in scenes))
        cursor = 0.0
        audio_duration = max(float(word_timestamps[-1]["end"]), 1.0)
    for index, scene in enumerate(scenes, start=1):
        if remote_visual_result is None:
            direction = f"{prompt[:180]}. {scene['visual_direction']}"
            png = await run_in_threadpool(generate_scene_visual, scene["title"], direction[:500], index)
            visuals.append((png, f"astra_scene_{index:02d}.png"))
        if word_timestamps:
            scene_words = len(scene["narration_excerpt"].split())
            scene_duration = audio_duration - cursor if index == len(scenes) else audio_duration * scene_words / total_words
            lowered = scene["narration_excerpt"].casefold()
            graphic = (
                "notification" if any(k in lowered for k in ("message", "sms", "whatsapp", "संदेश")) else
                "evidence_highlight" if any(k in lowered for k in ("evidence", "proof", "सबूत", "जांच")) else
                "data_chart" if any(k in lowered for k in ("data", "number", "percent", "आंकड़े", "प्रतिशत")) else
                "message_reveal" if any(k in lowered for k in ("alert", "warning", "खतरा", "सावधान")) else "none"
            )
            timeline_entries.append({
                "asset_index": index - 1,
                "duration_seconds": round(max(0.1, scene_duration), 3) if index < len(scenes) else None,
                "title": scene["title"][:100],
                "motion": scene["motion"],
                "graphic": graphic,
                "transition": "fade" if index > 1 else "cut",
            })
            cursor += scene_duration

    jobs = store_list_video_jobs(owner_id=owner_id)
    active_jobs = sum(1 for item in jobs if item["status"] in {"queued", "running", "cancelling"})
    if active_jobs >= _VIDEO_ACTIVE_LIMIT:
        raise HTTPException(status_code=429, detail="ASTRA is already rendering two videos. Wait for one job to finish, then retry.")
    prune_video_jobs(keep=50, owner_id=owner_id)
    job_id = str(uuid4())
    render_args = (
        audio_bytes, audio_name, transcript, title, aspect_ratio, visuals,
        json.dumps(timeline_entries, ensure_ascii=False) if timeline_entries is not None else None, caption_style,
        None, None, 0.18, 0.65, 0.0, True, "final",
    )
    store_create_video_job(job_id, owner_id=owner_id)
    cancel_event = threading.Event()
    _VIDEO_CANCEL_EVENTS[job_id] = cancel_event
    background_tasks.add_task(
        _run_video_job, job_id, owner_id, render_args, cancel_event, transcript_result["words"]
    )
    return JSONResponse(status_code=202, content={
        "job_id": job_id,
        "status": "queued",
        "stage": "Transcribed and planned; waiting for renderer",
        "progress": 0,
        "transcription": {
            "language": transcript_result["language"],
            "model": transcript_result["model"],
            "device": transcript_result["device"],
            "word_count": len(transcript_result["words"]) or len(transcript.split()),
        },
        "scene_count": len(scenes),
        "visual_mode": ("remote_free_gpu_" + remote_visual_result["asset_type"]) if remote_visual_result else "free_procedural_illustrations",
        "visual_model": remote_visual_result["model"] if remote_visual_result else None,
        "visual_models": remote_visual_result.get("models_used", []) if remote_visual_result else [],
        "visual_notice": ("Scenes generated by the connected remote free-only GPU worker." if remote_visual_result else "ASTRA used original procedural illustrations because no compatible free-only GPU worker was available; these are not photorealistic or AI-generated video footage."),
        "caption_timing": "whisper_word_timestamps" if word_timestamps else "estimated_script_pacing",
    })



# PostgreSQL stores owner-scoped job metadata; MP4 files live in per-owner directories.
_VIDEO_CANCEL_EVENTS: dict[str, threading.Event] = {}
_VIDEO_ACTIVE_LIMIT = 2


async def _run_video_job(job_id: str, owner_id: str, render_args: tuple, cancel_event: threading.Event, word_timestamps: list[dict] | None = None) -> None:
    store_update_video_job(job_id, owner_id=owner_id, status="running", stage="Preparing render", progress=0, error=None)
    try:
        if cancel_event.is_set():
            store_update_video_job(job_id, owner_id=owner_id, status="cancelled", stage="Cancelled", error="Render cancelled by user.")
            return
        def report_progress(percent: int, stage: str) -> None:
            store_update_video_job(job_id, owner_id=owner_id, progress=percent, stage=stage)
        output_path, metadata = await run_in_threadpool(
            render_documentary_video, *render_args,
            progress_callback=report_progress,
            cancel_event=cancel_event,
            owner_id=owner_id,
            word_timestamps=word_timestamps,
        )
        if cancel_event.is_set():
            store_update_video_job(job_id, owner_id=owner_id, status="cancelled", stage="Cancelled", error="Render cancelled by user.")
            try:
                Path(output_path).unlink(missing_ok=True)
            except OSError:
                pass
            return
        store_update_video_job(
            job_id, owner_id=owner_id, status="completed", stage="Ready", progress=100,
            output_path=str(output_path),
            metadata=metadata,
            filename=f"ASTRA_Documentary_{metadata.get('render_mode', 'final')}_{metadata['aspect_ratio'].replace(':', 'x')}.mp4",
        )
    except Exception as exc:
        detail = getattr(exc, "detail", None) or str(exc)
        if cancel_event.is_set():
            store_update_video_job(job_id, owner_id=owner_id, status="cancelled", stage="Cancelled", error="Render cancelled by user.")
        else:
            store_update_video_job(job_id, owner_id=owner_id, status="failed", stage="Render failed", error=str(detail)[:1200])
    finally:
        _VIDEO_CANCEL_EVENTS.pop(job_id, None)


@app.get("/api/video/jobs", tags=["documentary-video"])
def list_video_job_statuses(request: Request):
    jobs = store_list_video_jobs(owner_id=_owner_id(request))[:20]
    return {"items": [
        {
            "job_id": job["job_id"],
            "status": job["status"],
            "stage": job["stage"],
            "progress": job["progress"],
            "error": job["error"],
            "created_at": job["created_at"],
            "download_url": f"/api/video/jobs/{job['job_id']}/download" if job["status"] == "completed" else None,
        }
        for job in jobs
    ]}


@app.get("/api/video/jobs/{job_id}", tags=["documentary-video"])
def get_video_job(job_id: str, request: Request):
    owner_id = _owner_id(request)
    try:
        UUID(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid render job ID.") from exc
    job = store_get_video_job(job_id, owner_id=owner_id)
    if not job:
        raise HTTPException(status_code=404, detail="Render job not found.")
    output_exists = bool(job.get("output_path") and Path(job["output_path"]).is_file())
    if job["status"] == "completed" and not output_exists:
        store_update_video_job(job_id, owner_id=owner_id, status="interrupted", stage="Output unavailable",
                               error="The MP4 file is missing from persistent storage.")
        job = store_get_video_job(job_id, owner_id=owner_id)
    return {
        "job_id": job_id,
        "status": job["status"],
        "stage": job["stage"],
        "progress": job["progress"],
        "error": job["error"],
        "metadata": job["metadata"],
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
        "download_url": f"/api/video/jobs/{job_id}/download" if job["status"] == "completed" else None,
        "cancellable": job["status"] in {"queued", "running", "cancelling"},
    }


@app.post("/api/video/jobs/{job_id}/cancel", tags=["documentary-video"])
def cancel_video_job(job_id: str, request: Request):
    owner_id = _owner_id(request)
    try:
        UUID(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid render job ID.") from exc
    job = store_get_video_job(job_id, owner_id=owner_id)
    if not job:
        raise HTTPException(status_code=404, detail="Render job not found.")
    if job["status"] not in {"queued", "running"}:
        raise HTTPException(status_code=409, detail=f"Cannot cancel a job in {job['status']} state.")
    event = _VIDEO_CANCEL_EVENTS.get(job_id)
    if event is None:
        raise HTTPException(status_code=409, detail="This job is not running in the current backend process.")
    event.set()
    store_update_video_job(job_id, owner_id=owner_id, status="cancelling", stage="Stopping FFmpeg")
    return {"job_id": job_id, "status": "cancelling", "message": "Cancellation requested."}


@app.get("/api/video/jobs/{job_id}/download", tags=["documentary-video"])
def download_video_job(job_id: str, request: Request):
    owner_id = _owner_id(request)
    try:
        UUID(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid render job ID.") from exc
    job = store_get_video_job(job_id, owner_id=owner_id)
    if not job or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Rendered MP4 is not ready.")
    output_path = Path(job.get("output_path", ""))
    if not output_path.is_file():
        store_update_video_job(job_id, owner_id=owner_id, status="interrupted", stage="Output unavailable",
                               error="The MP4 file is missing from persistent storage.")
        raise HTTPException(status_code=410, detail="Rendered MP4 is no longer available in persistent storage.")
    return FileResponse(output_path, media_type="video/mp4", filename=job["filename"])




@app.post("/api/video/render", tags=["documentary-video"])
async def render_video(
    request: Request,
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(...),
    script: str = Form(..., min_length=1, max_length=100000),
    title: str = Form(default="Decode Cyber Crime Documentary", max_length=120),
    aspect_ratio: str = Form(default="16:9"),
    scene_timeline: str | None = Form(default=None, max_length=12000),
    caption_style: str = Form(default="cinematic", pattern="^(cinematic|investigative|breaking_news|minimal)$"),
    visual_files: list[UploadFile] = File(default=[]),
    background_music: UploadFile | None = File(default=None),
    sound_effect: UploadFile | None = File(default=None),
    music_volume: float = Form(default=0.18),
    sfx_volume: float = Form(default=0.65),
    sfx_start_seconds: float = Form(default=0.0),
    duck_music: bool = Form(default=True),
    render_mode: str = Form(default="final", pattern="^(preview|final)$"),
):
    owner_id = _owner_id(request)
    audio_name = Path(audio.filename or "narration.mp3").name
    audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
    await audio.close()
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds the 100 MB upload limit.")
    if len(visual_files) > MAX_VISUAL_FILES:
        raise HTTPException(status_code=413, detail=f"Upload no more than {MAX_VISUAL_FILES} visual assets.")
    visuals = []
    total_visual_bytes = 0
    for visual in visual_files:
        visual_name = Path(visual.filename or "visual.jpg").name
        visual_bytes = await visual.read(MAX_VISUAL_BYTES + 1)
        await visual.close()
        if len(visual_bytes) > MAX_VISUAL_BYTES:
            raise HTTPException(status_code=413, detail="Each visual asset must be 15 MB or smaller.")
        total_visual_bytes += len(visual_bytes)
        if total_visual_bytes > 100 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Visual assets exceed the 100 MB combined upload limit.")
        visuals.append((visual_bytes, visual_name))
    music_track = None
    if background_music is not None:
        music_name = Path(background_music.filename or "background.mp3").name
        music_bytes = await background_music.read(MAX_AUDIO_BYTES + 1)
        await background_music.close()
        if len(music_bytes) > MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="Background music exceeds the 100 MB upload limit.")
        music_track = (music_bytes, music_name)
    sfx_track = None
    if sound_effect is not None:
        sfx_name = Path(sound_effect.filename or "effect.mp3").name
        sfx_bytes = await sound_effect.read(MAX_AUDIO_BYTES + 1)
        await sound_effect.close()
        if len(sfx_bytes) > MAX_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="Sound effect exceeds the 100 MB upload limit.")
        sfx_track = (sfx_bytes, sfx_name)

    jobs = store_list_video_jobs(owner_id=owner_id)
    active_jobs = sum(1 for item in jobs if item["status"] in {"queued", "running", "cancelling"})
    if active_jobs >= _VIDEO_ACTIVE_LIMIT:
        raise HTTPException(status_code=429, detail="ASTRA is already rendering two videos. Wait for one job to finish, then retry.")
    prune_video_jobs(keep=50, owner_id=owner_id)
    job_id = str(uuid4())
    render_args = (
        audio_bytes, audio_name, script, title, aspect_ratio, visuals,
        scene_timeline, caption_style, music_track, sfx_track,
        music_volume, sfx_volume, sfx_start_seconds, duck_music, render_mode,
    )
    store_create_video_job(job_id, owner_id=owner_id)
    cancel_event = threading.Event()
    _VIDEO_CANCEL_EVENTS[job_id] = cancel_event
    background_tasks.add_task(_run_video_job, job_id, owner_id, render_args, cancel_event)
    return JSONResponse(
        status_code=202,
        content={"job_id": job_id, "status": "queued", "stage": "Waiting for renderer", "progress": 0},
    )



# Opt-in evidence-bounded review; normal chat remains single-pass.
from .verification import router as verification_router

app.include_router(verification_router)
app.include_router(approvals_router)
app.include_router(evidence_router)
app.include_router(research_router)
app.include_router(evidence_answer_router)
app.include_router(intelligence_router)
app.include_router(connectors_router)
app.include_router(native_monitor_router)



def _astra_openapi_schema():
    """Expose the API's existing Clerk bearer requirement in Swagger UI.

    Runtime authentication remains enforced by protect_remote_api. This only
    documents that requirement so Swagger's Authorize control can send the
    same Authorization: Bearer header as the ASTRA web client.
    """
    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=(
            app.description
            + "\\n\\nAPI requests require a valid ASTRA Clerk session JWT. "
            "Use Swagger's Authorize control and paste the session JWT without "
            "the 'Bearer ' prefix. This documentation does not bypass authentication."
        ),
        routes=app.routes,
    )
    schema.setdefault("components", {}).setdefault("securitySchemes", {})[
        "ASTRAClerkBearer"
    ] = {
        "type": "http",
        "scheme": "bearer",
        "bearerFormat": "JWT",
        "description": (
            "Paste the current ASTRA Clerk session JWT only. Do not share it. "
            "Swagger adds the Bearer prefix automatically."
        ),
    }

    for route_path, path_item in schema.get("paths", {}).items():
        if not route_path.startswith("/api/"):
            continue
        for operation in path_item.values():
            if not isinstance(operation, dict) or "responses" not in operation:
                continue
            operation["security"] = [{"ASTRAClerkBearer": []}]
            operation["responses"].setdefault(
                "401",
                {"description": "Missing, expired, or invalid Clerk session bearer token."},
            )

    app.openapi_schema = schema
    return app.openapi_schema


app.openapi = _astra_openapi_schema
