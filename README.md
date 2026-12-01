# Personal AI Studio

A local-first personal AI workspace with a dedicated **Decode Cyber Crime Studio** for source-backed documentary production.

## Project principles

- **Free-first:** no paid API is required for the initial development path. Optional hosted services must be clearly marked and opt-in.
- **Local-first:** model inference should run through a local provider such as Ollama where the user's hardware permits.
- **Honest capability boundaries:** large-model and video-generation workloads may require hardware or compute that is not available on an entry-level laptop.
- **Evidence before publication:** research claims must carry source URLs and dates; uncertain claims must be flagged rather than invented.
- **Human approval gates:** no automatic publishing, destructive file operations, or external side effects without explicit approval.
- **Security by default:** coding tools and media workflows must be sandboxed to the project workspace; secrets must never be committed.

## Planned capabilities

1. Personal assistant: chat, project context, file workflows, research and coding support.
2. Model gateway: local model discovery and a provider abstraction, beginning with Ollama.
3. Decode Cyber Crime Studio: research dossier, source verification, Hindi/Hinglish script, narration, scene plan, motion-graphics assets, FFmpeg render, subtitles, thumbnail brief, SEO and Shorts.
4. Resumable jobs: stage-level state, logs, retries and export manifests.

## Repository layout

- `backend/`: Python API and orchestration services.
- `frontend/`: browser UI (planned).
- `docs/`: architecture, threat model and implementation notes.
- `workspaces/`: local generated projects; ignored by Git.

## Initial development

The first milestone is a small FastAPI service with a health endpoint. The UI, Ollama integration and documentary pipeline will be added incrementally after hardware and runtime checks.

### Backend

```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -e ".[dev]"
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/docs`.

Run tests:

```bash
pytest
```

## Hardware note

Before selecting a local language or image/video model, confirm RAM, free disk space and GPU/VRAM. CPU-only inference can be slow; high-quality local video generation is not assumed to be feasible on integrated graphics.

## Status

Foundation branch: `develop/ai-platform-foundation`. The `main` branch is kept separate.
