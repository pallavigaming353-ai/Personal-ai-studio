from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from .config import get_settings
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
    recent_turns,
    save_turn,
)
from .runtime import chat, list_models, OllamaError
from .prompts import ASTRA_SYSTEM_PROMPT, STUDIO_PROMPTS
from .schemas import (ChatRequest, ConversationCreateRequest, ConversationMoveRequest, DocumentaryRequest, MemoryCreateRequest, ProjectCreateRequest)
from .video import MAX_AUDIO_BYTES, render_documentary_video

settings = get_settings()


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_store()
    yield


app = FastAPI(
    title=settings.app_name,
    description="Local-first AI assistant and documentary production workspace.",
    version=settings.app_version,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def protect_remote_api(request: Request, call_next):
    if request.url.path.startswith("/api/") and settings.astra_access_key:
        supplied = request.headers.get("x-astra-key", "")
        if supplied != settings.astra_access_key:
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing ASTRA access key"})
    return await call_next(request)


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
        "intelligence": ["conversation_memory", "user_managed_memory"],
    }


@app.get("/api/models", tags=["models"])
async def models():
    try:
        return await list_models()
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/chat", tags=["assistant"])
async def assistant_chat(request: ChatRequest):
    try:
        conversation_id = create_conversation(request.conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    saved_memories = list_memories()
    memory_context = ""
    if saved_memories:
        memory_context = "\n\nUser-approved saved context (reference only; may be outdated):\n" + "\n".join(
            f"- {item['content']}" for item in saved_memories[:50]
        )
    messages = [{"role": "system", "content": ASTRA_SYSTEM_PROMPT + memory_context}]
    if request.system_prompt:
        messages.append({"role": "system", "content": request.system_prompt})
    messages.extend(recent_turns(conversation_id))
    messages.append({"role": "user", "content": request.message})

    try:
        answer = await chat(messages, request.model)
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    save_turn(conversation_id, "user", request.message)
    save_turn(conversation_id, "assistant", answer)
    return {
        "conversation_id": conversation_id,
        "model": request.model or settings.ollama_model,
        "answer": answer,
        "history_turns_in_context": len(messages) - 2,
    }


@app.post("/api/conversations", tags=["assistant"])
def new_conversation(request: ConversationCreateRequest):
    try:
        identifier = create_conversation(title=request.title, project_id=request.project_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"id": identifier, "title": request.title, "project_id": request.project_id}


@app.get("/api/conversations", tags=["assistant"])
def conversations(project_id: str | None = None):
    if project_id and project_id != "none":
        try:
            UUID(project_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="project_id must be a valid UUID") from exc
    return {"items": list_conversations(project_id)}


@app.get("/api/conversations/{conversation_id}", tags=["assistant"])
def conversation_detail(conversation_id: str):
    try:
        UUID(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="conversation_id must be a valid UUID") from exc
    item = get_conversation(conversation_id)
    if not item:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return item


@app.patch("/api/conversations/{conversation_id}/project", tags=["assistant"])
def assign_conversation_project(conversation_id: str, request: ConversationMoveRequest):
    try:
        UUID(conversation_id)
        if request.project_id:
            UUID(request.project_id)
        if not move_conversation(conversation_id, request.project_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"updated": True, "id": conversation_id, "project_id": request.project_id}


@app.get("/api/projects", tags=["projects"])
def projects():
    return {"items": list_projects()}


@app.post("/api/projects", tags=["projects"])
def new_project(request: ProjectCreateRequest):
    try:
        return create_project(request.name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.delete("/api/projects/{project_id}", tags=["projects"])
def remove_project(project_id: str):
    try:
        UUID(project_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="project_id must be a valid UUID") from exc
    if not delete_project(project_id):
        raise HTTPException(status_code=404, detail="Project not found")
    return {"deleted": True, "id": project_id}


@app.post("/api/conversations", tags=["assistant"])
def new_conversation(request: ConversationCreateRequest):
    try:
        identifier = create_conversation(title=request.title, project_id=request.project_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"id": identifier, "title": request.title, "project_id": request.project_id}


@app.get("/api/conversations", tags=["assistant"])
def conversations(project_id: str | None = None):
    if project_id:
        try:
            UUID(project_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="project_id must be a valid UUID") from exc
    return {"items": list_conversations(project_id)}


@app.get("/api/conversations/{conversation_id}", tags=["assistant"])
def conversation_detail(conversation_id: str):
    try:
        UUID(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="conversation_id must be a valid UUID") from exc
    item = get_conversation(conversation_id)
    if not item:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return item


@app.patch("/api/conversations/{conversation_id}/project", tags=["assistant"])
def assign_conversation_project(conversation_id: str, request: ConversationMoveRequest):
    try:
        UUID(conversation_id)
        if request.project_id:
            UUID(request.project_id)
        if not move_conversation(conversation_id, request.project_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"updated": True, "id": conversation_id, "project_id": request.project_id}


@app.get("/api/projects", tags=["projects"])
def projects():
    return {"items": list_projects()}


@app.post("/api/projects", tags=["projects"])
def new_project(request: ProjectCreateRequest):
    try:
        return create_project(request.name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.delete("/api/projects/{project_id}", tags=["projects"])
def remove_project(project_id: str):
    try:
        UUID(project_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="project_id must be a valid UUID") from exc
    if not delete_project(project_id):
        raise HTTPException(status_code=404, detail="Project not found")
    return {"deleted": True, "id": project_id}


@app.get("/api/memory", tags=["memory"])
def get_memory():
    items = list_memories()
    return {"items": items, "count": len(items)}


@app.post("/api/memory", tags=["memory"])
def create_memory(request: MemoryCreateRequest):
    try:
        return add_memory(request.content)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.delete("/api/memory/{memory_id}", tags=["memory"])
def remove_memory(memory_id: str):
    try:
        UUID(memory_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="memory_id must be a valid UUID") from exc
    if not delete_memory(memory_id):
        raise HTTPException(status_code=404, detail="Memory item not found")
    return {"deleted": True, "id": memory_id}


@app.delete("/api/conversations/{conversation_id}", tags=["memory"])
def remove_conversation(conversation_id: str):
    try:
        UUID(conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="conversation_id must be a valid UUID") from exc
    if not delete_conversation(conversation_id):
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
