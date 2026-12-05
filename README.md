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
This is a working local MVP, not a newly trained foundation model or a reproduction of a proprietary GPT model. The model can be wrong; verify cybercrime facts against primary sources. Live web research/citations, persistent conversation memory, authentication, voice generation, scene-aware AI footage generation and cloud deployment are planned, not implemented in this commit. The first local FFmpeg audio-to-video renderer is implemented, but it uses estimated subtitle timing and a waveform visual rather than generated footage. Do not expose the local API publicly without authentication and HTTPS.

Development branch: feature/astra-ai-6.2-hybrid, based on develop/ai-platform-foundation. Main remains untouched.


## iPhone-only development with GitHub Codespaces

You can edit and run this project from Safari on an iPhone. Codespaces has a free monthly quota for eligible personal GitHub accounts; usage is limited and GitHub may require billing details for some configurations. Do not choose a paid machine or increase spending limits without checking the account's current quota and billing settings.

1. Sign in at https://github.com in Safari and open this repository.
2. Switch the branch selector to `feature/astra-ai-6.2-hybrid`.
3. Open the green **Code** menu, select **Codespaces**, then **Create codespace on feature/astra-ai-6.2-hybrid**. If the button is unavailable, open the branch's Code menu and check Codespaces access/eligibility.
4. Wait for the browser VS Code workspace to finish creating. The checked-in `.devcontainer/devcontainer.json` installs Python dependencies.
5. Open **Terminal → New Terminal** and run:

   ```bash
   cd backend
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

6. Open the forwarded port 8000 from the **Ports** tab. Keep its visibility **Private**.

### Important: model inference in Codespaces

The Codespaces workspace is a development/test environment, not a free GPU model host. The initial AI chat endpoint still expects an Ollama server at the configured URL. Without an Ollama instance, the health page and automated API tests work, but live model responses return a clear connection error. For actual inference at zero API cost, run Ollama on your own computer when available, or connect to a separately controlled machine you own. Never expose Ollama port 11434 publicly.

### Run tests in Codespaces

```bash
cd backend
pytest -q
```

GitHub Actions also runs the backend test suite on pushes and pull requests to this development branch.


## Website interface

The first website milestone is a responsive, same-origin workspace with four views:
- Overview dashboard.
- AI Assistant with session-only chat display and server-side model selection.
- Decode Cyber Crime Documentary Studio for research-brief, script, scene-plan, Shorts and SEO drafts.
- System status for API and Ollama connectivity.

The browser does not persist chat history in this milestone. The backend remains the source of model configuration. If Ollama is unreachable from the backend runtime, model actions return an actionable error; the website itself and health endpoint can still load.

### Laptop quick start

From the repository root, in PowerShell:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000`. In a second terminal, run `ollama pull qwen2.5:3b` after installing and starting Ollama. The model must fit the laptop's available RAM. Codespaces and the laptop are separate runtimes; a Codespaces backend cannot reach laptop-local Ollama at `127.0.0.1:11434` without a separately secured connection.

## Local documentary video rendering (first milestone)

The Documentary Studio includes an initial audio-to-video renderer:
- Upload narration audio (MP3, WAV, M4A, AAC, OGG or FLAC; up to 100 MB).
- Paste the matching script or insert the latest generated script.
- ASTRA probes the audio duration, estimates subtitle cue timing from script word counts, and renders a 1920×1080, 30 fps MP4 with a navy background and animated audio waveform.
- The MP4 is returned to the browser for download. Rendered job files remain in the local `workspaces/video_jobs` folder. FFmpeg runs in a worker thread so a render does not block the API event loop.

**Required local dependency:** install an FFmpeg Windows build that includes FFprobe, the `showwaves` filter, H.264 encoding (`libx264`) and subtitle rendering (`libass`). Add its `bin` directory to the Windows PATH, close and reopen Command Prompt, then check:

```cmd
ffmpeg -version
ffprobe -version
```

From the backend folder with the virtual environment active, install the new upload dependency and restart ASTRA:

```cmd
python -m pip install -e ".[dev]"
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Subtitle timing is an estimate based on word count; it is not speech recognition or forced alignment. The first renderer does not generate AI footage, select scene-specific images, or assemble supplied video clips. Hindi subtitle appearance depends on the fonts and Devanagari shaping support available in the installed FFmpeg/libass build; verify the rendered MP4 before publication. Video rendering is local and can be CPU-intensive.


## Current renderer test coverage

The backend test suite covers subtitle cue generation and validation, plus the video endpoint's MP4 response contract using a mocked renderer. These automated tests do not replace a real local render test with an actual narration file and the installed FFmpeg binaries.


## Intelligence layer (local-first)

The assistant now has a first persistent intelligence layer:

- **Conversation continuity:** each chat request can carry a UUID conversation ID. ASTRA stores user/assistant turns in a local SQLite database and sends the most recent 12 turns back to the configured Ollama model.
- **User-managed memory:** users can create, list and delete up to 500 saved notes through `/api/memory`. Saved notes are included as reference context in assistant requests; they are not silently inferred or automatically saved.
- **Conversation deletion:** `DELETE /api/conversations/{conversation_id}` removes a conversation and its turns.
- **Local storage:** the SQLite file is created under the configured workspace directory as `astra_memory.sqlite3`. Keep the workspace on a private local disk and include it in local backup decisions.

API examples:

```http
POST /api/memory
Content-Type: application/json

{"content":"My channel is Decode Cyber Crime."}
```

```http
GET /api/memory
POST /api/chat
Content-Type: application/json

{"message":"What is my channel?","conversation_id":"<UUID from the previous chat response>"}
```

```http
DELETE /api/memory/{memory_id}
DELETE /api/conversations/{conversation_id}
```

This is explicit, user-controlled local memory—not automatic long-term learning, model-weight training or cross-device synchronization. The model still runs through Ollama, and the quality of reasoning depends on the selected model. Saved memory can be stale or inaccurate; review and delete it when needed.


## Professional response and reasoning quality

ASTRA's assistant layer uses a professional communication and analytical-work standard:

- Conclusion-first answers, natural language matching and task-appropriate structure.
- Explicit separation of verified information, user-provided claims, assumptions, estimates and recommendations.
- Stronger technical response requirements: dependencies, risks, edge cases, validation and rollback guidance where relevant.
- Research and documentary prompts that prohibit fabricated evidence and distinguish a research plan from completed research.
- User-controlled memory treated as potentially stale context, not unquestionable truth.

Local Ollama generation settings are configurable through environment variables:

| Variable | Default | Purpose |
|---|---:|---|
| `MODEL_TEMPERATURE` | `0.35` | Lower variation for more consistent analytical answers |
| `MODEL_TOP_P` | `0.9` | Nucleus sampling threshold |
| `MODEL_REPEAT_PENALTY` | `1.08` | Reduces repetitive phrasing |

These are generation controls, not an intelligence upgrade by themselves. Response quality still depends substantially on the selected model, its quantization, available RAM/VRAM, context capacity and the quality of evidence supplied. ASTRA does not currently perform live web research unless a research integration is connected and used, and its answers should not be treated as independently verified merely because they sound professional.


## Intelligence evaluation benchmark

ASTRA includes an offline-first benchmark with six representative tasks: multi-step planning, code-change analysis, defensive cybersecurity, evidence grounding, Hindi/Hinglish explanation and strict instruction following.

Run from the `backend` directory with the virtual environment active and Ollama running:

```cmd
python scripts/evaluate_model.py
```

Run one category only:

```cmd
python scripts/evaluate_model.py --category cybersecurity
```

The runner saves prompts, model answers, criteria and an empty human-review scorecard to `evaluation-results.json` (or the path supplied with `--output`). Review each criterion independently and mark it true/false; do not treat the model's own assessment as a reliable score. Compare models only when the same benchmark cases and review criteria are used. This benchmark is a first baseline, not proof of general intelligence or a substitute for expert review.

Available categories: `reasoning`, `coding`, `cybersecurity`, `grounding`, `multilingual`, `instruction_following`.

The environment template is `backend/.env.example`; copy it to `.env` and set `OLLAMA_MODEL` to a model that is actually installed on the target machine. Do not change the selected model without checking available system memory first.


## ChatGPT-style workspace navigation

The web UI now provides a conversation workspace with:
- Persistent chat history backed by local SQLite, including conversation titles and full turn retrieval.
- New chat creation and switching between previous conversations.
- Project folders that can be created, used to filter chats, and assigned to or removed from conversations.
- Chat and Work navigation: Chat opens the conversation workspace; Work opens the existing Documentary Studio.
- Automatic restoration of the last active conversation in the browser.

Project and conversation APIs: `GET/POST /api/projects`, `DELETE /api/projects/{id}`, `GET/POST /api/conversations`, `GET /api/conversations/{id}`, `PATCH /api/conversations/{id}/project`, and `DELETE /api/conversations/{id}`. Deleting a project moves its conversations back to All chats rather than deleting the conversations. Storage remains local to the configured SQLite workspace; there is no account login or cross-device sync in this milestone.


## Mobile-accessible ASTRA web app

The `web/` directory is a responsive browser interface and installable PWA shell. It can be published as a static website independently of the local inference backend. The UI supports a configurable API base URL and an `X-ASTRA-KEY` value saved in that browser's local storage.

For remote use while keeping inference on the laptop:
1. Run the FastAPI backend on the laptop and keep Ollama running locally.
2. Set a strong random `ASTRA_ACCESS_KEY` in `backend/.env` before exposing the backend.
3. Expose only the FastAPI port through a secure HTTPS tunnel. Do not expose Ollama port 11434 directly.
4. Open the public ASTRA web app on the phone, visit System status, enter the HTTPS tunnel URL and the matching access key, then test the connection.
5. The laptop and backend must remain online for chat, Work generation, history, project folders and rendering. The browser shell can load offline, but model operations cannot.

To install the web app on iPhone, open its HTTPS website in Safari and use Share → Add to Home Screen. On Android, use the browser's Install app / Add to Home screen option. This PWA shell does not provide background model inference or cloud-synced storage.

Security: the backend checks `X-ASTRA-KEY` on `/api/*` routes when `ASTRA_ACCESS_KEY` is configured. The health endpoint is intentionally public for connection testing. CORS is enabled for the standalone web origin; keep the access key private and use HTTPS only.


## ASTRA Intelligence Core — provider-independent runtime

The backend supports two explicitly selected inference modes:
- `MODEL_PROVIDER=ollama`: local Ollama (default).
- `MODEL_PROVIDER=openai_compatible`: a cloud endpoint implementing the OpenAI Chat Completions contract. Groq's documented base URL is `https://api.groq.com/openai/v1`.

For Groq, configure these values in the hosting provider's environment settings:
- `MODEL_PROVIDER=openai_compatible`
- `COMPATIBLE_API_BASE_URL=https://api.groq.com/openai/v1`
- `COMPATIBLE_API_KEY`: secret value; never commit it or put it in browser storage.
- `COMPATIBLE_MODEL=openai/gpt-oss-20b`

ASTRA does not automatically fall back to another provider. A missing key, authentication failure, rate limit or provider outage returns an actionable error rather than silently consuming another service. Free-tier access and quotas are controlled by the provider and can change; check the account's live limits before relying on it. No paid upgrade is required or enabled by this code.

## Architecture specification

The target architecture, current baseline, safety requirements, cyber intelligence workflows, evidence model, audio-to-documentary pipeline, API direction, evaluation framework and phased implementation plan are documented in [ASTRA Intelligence Core & Documentary Studio Specification](docs/ASTRA_INTELLIGENCE_AND_DOCUMENTARY_SPEC.md).

The specification distinguishes implemented capabilities from planned work. It is an engineering plan, not a claim that all listed modules are already available.
