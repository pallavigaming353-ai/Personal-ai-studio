# Personal AI Studio — ASTRA AI 6.2
A local-first AI assistant and Decode Cyber Crime documentary drafting workspace. This milestone uses Ollama on your own computer and requires no paid model API.

## Working in this milestone
- Browser chat UI backed by a local Ollama model.
- Local model discovery.
- Documentary drafting stages: research brief, script, scene plan, Shorts and SEO.
- FastAPI API and health endpoint.
- Human fact-check gate; documentary output is marked as draft.

## Hybrid deployment
Local runtime is the source of truth: browser UI and API run on your computer; Ollama runs locally. A free cloud host may later provide remote access, but it cannot use your laptop's Ollama unless you deliberately configure a secure tunnel or deploy inference elsewhere. Free cloud compute has quotas and cannot be assumed available for large-model inference.

Do not expose Ollama port 11434 publicly. The initial API is intended for local use, not public deployment.

## Requirements
- Windows 10/11, macOS or Linux.
- Python 3.11–3.13.
- Ollama: https://ollama.com/
- 8 GB RAM minimum for small quantized models; 16 GB+ recommended.
- Internet is needed to install packages and download a model. Local inference can work offline afterwards.

## Windows PowerShell
1. Install Ollama from https://ollama.com/download/windows and start it.
2. From repository root, download the starter model:
   ollama pull qwen2.5:3b
3. Set up backend:
   cd backend
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   python -m pip install -e ".[dev]"
   Copy-Item .env.example .env
4. Start:
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
5. Open http://127.0.0.1:8000 ; API docs: http://127.0.0.1:8000/docs

## macOS / Linux
   cd backend
   python3.11 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -e ".[dev]"
   cp .env.example .env
   ollama pull qwen2.5:3b
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

## Tests
From backend with the virtual environment active: pytest

## Configuration
Edit backend/.env:
- OLLAMA_BASE_URL=http://127.0.0.1:11434
- OLLAMA_MODEL=qwen2.5:3b
- REQUEST_TIMEOUT_SECONDS=180

## API
- GET /health
- GET /api/models
- POST /api/chat with JSON {"message":"Hello ASTRA"}
- POST /api/documentary/generate with JSON {"topic":"UPI fraud","stage":"script","language":"Hindi"}

## Boundaries and next milestones
This is a working local MVP, not a newly trained foundation model or a reproduction of a proprietary GPT model. The model can be wrong; verify cybercrime facts against primary sources. Live web research/citations, persistent conversation memory, authentication, voice generation, automatic video rendering and cloud deployment are planned, not implemented in this commit. Do not expose the local API publicly without authentication and HTTPS.

Development branch: feature/astra-ai-6.2-hybrid, based on develop/ai-platform-foundation. Main remains untouched.
