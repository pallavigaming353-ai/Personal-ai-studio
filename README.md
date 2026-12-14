# ASTRA AI 6.2 — Personal AI Studio

> **Read this first:** ASTRA is an AI application with an experimental, independently implemented native decoder-only language model and from-scratch training pipeline. No trained production-quality ASTRA weights are shipped. The native model requires a locally trained checkpoint before it can generate useful language output.

## Current status at a glance

| Area | Current implementation |
|---|---|
| Default model runtime | ASTRA Native (local experimental transformer; requires trained checkpoint) |
| Default model ID | `astra-native` (train locally before inference) |
| External model adapters | Legacy compatibility code remains; ASTRA Native mode does not call or fall back to external LLMs |
| Provider switching | Manual configuration only; no automatic fallback |
| Chat | Implemented with persistent SQLite conversations |
| Memory | User-created/listed/deleted notes; not automatic learning |
| Documentary writing | Research brief, script, scene plan, Shorts and SEO drafts |
| Video | FFmpeg 1080p/30fps renderer with editable scenes, animated captions and selectable notification/message/evidence/chart overlays |
| Evidence research | Live web research, source retrieval and claim ledger are not implemented yet |
| Audio intelligence | No ASR or forced alignment yet; subtitle timing is estimated |
| Visual generation | No scene-aware AI footage generation yet |
| Security | ASTRA owner login, revocable server-side sessions, HttpOnly cookie, CSRF validation and CORS allowlist; remote API fails closed until bootstrap credentials are configured |
| Training | ASTRA Native from-scratch experimental training pipeline added; no production-grade trained weights included |

**Current engineering branch:** `feature/astra-ai-6.2-hybrid`. Do not develop directly on `main`.

## ASTRA login and workspace access

ASTRA uses its own first-party, single-owner login system; it is separate from ScamSathi and any Emergent-hosted application. Set `ASTRA_ADMIN_EMAIL` and `ASTRA_ADMIN_PASSWORD` in the backend secret manager before remote use. The password must be at least 14 characters. On first startup, ASTRA creates the owner account and stores a scrypt password hash in `astra_auth.sqlite3`; public registration is disabled. The browser receives an opaque server-side session cookie (`HttpOnly`, `Secure` on HTTPS, and `SameSite=None` only on HTTPS for credentialed cross-origin frontend calls (`Lax` on local HTTP)) and a separate CSRF token cookie. Sessions expire after seven days and are revoked server-side on logout. All `/api/*` routes except login/session status/logout require authentication; unsafe methods also require the CSRF header. `/health` remains public for deployment health checks.

The first configured owner account is created only when the auth database has no user. Changing environment credentials after initial provisioning does not automatically reset the existing account. Keep the workspace directory persistent so the auth database and session revocations survive deploys. Do not expose the backend over plain HTTP.

## What is the model inside ASTRA?

ASTRA Native is the intended language generator. Its Transformer architecture, byte-fallback BPE tokenizer, training script, checkpoint format and inference loader are maintained in this repository. The model starts from random initialization and requires a separately prepared, legally usable corpus and substantial training before it can become useful.

The trainer records SHA-256 hashes for the exact prepared manifest, quality report and corpus files. The standalone evaluator refuses to score a checkpoint against a different or modified validation split.

### ASTRA compute profiler and scaling planner

The profiler is an analytical, local-only planning tool. It reports host/accelerator information when detectable, estimates parameter and training memory (weights, gradients, AdamW moments, activations, logits and a 30% reserve), uses currently available RAM/VRAM when detectable, and recommends the largest estimated-fitting micro-batch within a configurable search range. It does not allocate model weights, benchmark throughput, or start training.

Run from `backend/`:

```bash
python scripts/profile_astra_compute.py --device auto --d-model 128 --layers 2 --heads 4 --kv-heads 2 --sequence-length 128 --batch-size 1 --dtype fp32 --output ../workspaces/astra-native/compute_plan.json
```

For a known memory limit, pass `--memory-budget-gib 6`. Use `--max-recommended-batch-size 32` to widen the micro-batch search. The `--batch-size` is the micro-batch size; gradient accumulation affects effective batch size, not activation memory for an individual step. The trainer defaults to FP32. It now supports opt-in CUDA FP16 (with gradient scaling) and CUDA/CPU BF16 autocast; model weights and gradients remain FP32. Always run a short measured smoke test before a longer training job.

### ASTRA Native evaluation

After a training run, execute from `backend/`:

```bash
python scripts/evaluate_astra_native.py --model ../workspaces/astra-native --corpus ./training_prepared --output ../workspaces/astra-native/evaluation_report.json
```

The evaluator loads only the ASTRA Native checkpoint, verifies its integrity and corpus provenance, and reports supervised-token-weighted cross-entropy and perplexity over the held-out validation documents. It also reports results grouped by each document's dominant Unicode script; these labels are not language identification.

Optional operator-authored prompt checks use JSONL records such as:

```json
{"id":"hindi_001","prompt":"SIM swap fraud ko Hindi mein samjhao.","expected_contains":["SIM"],"forbidden_contains":["guaranteed"]}
```

Run them with `--cases ./evaluation_cases.jsonl --max-new-tokens 96`. To generate responses for ASTRA's built-in reasoning, coding, cybersecurity, grounding, multilingual and instruction-following cases for independent review, add `--human-review-benchmark`. The report stores each response beside reviewer criteria and leaves every review as `NOT_REVIEWED`; the model never grades itself. These substring checks are transparent smoke tests only. They are not validated reasoning, factuality, safety or instruction-following benchmarks. The separate benchmark manifest in `app/evaluation.py` provides human-review criteria; ASTRA must never grade its own answers.

A low perplexity does not establish factual accuracy, reasoning ability, safe behaviour or production readiness. Keep evaluation reports with the checkpoint and review generated answers independently.

No pretrained third-party model weights or external LLM API are required by the ASTRA Native runtime. Legacy Ollama and OpenAI-compatible adapter code remains in the repository for compatibility, but the default `MODEL_PROVIDER=astra_native` path does not call those services or fall back to them.

## Documentary audio mixing

The documentary renderer accepts optional user-supplied background music and one sound-effect track. Background music loops to narration length, supports a configurable gain and optional narration-driven sidechain ducking. A sound effect supports configurable gain and start offset. The final narration/music/SFX mix is encoded into the MP4; no external audio service is required. Only upload audio you have permission to use.

## Persistent documentary render jobs

The documentary renderer now submits background jobs and stores job state in SQLite beside the rendered MP4 files. The browser can poll real FFmpeg encoding progress, request cancellation, and download completed output. A backend restart marks queued/running jobs as `interrupted`; an FFmpeg process itself cannot be resumed after its process is terminated. Completed jobs and their MP4s remain available across restarts only when the job directory is on persistent storage.

Set `ASTRA_VIDEO_JOBS_DIR` to a persistent mounted directory on the host (for example, `/var/data/astra-video-jobs` when a Render persistent disk is mounted at `/var/data`). Ensure the service user can read/write this directory and that the mount is retained across deploys. Without a persistent disk, the SQLite database and MP4s are on ephemeral storage and may be lost on restart/redeploy. Keep the disk private; job download endpoints are protected by the same ASTRA authenticated-session middleware as other API routes.

The job API exposes status/progress, cancellation, and download routes under `/api/video/jobs/{job_id}`. Progress is FFmpeg's encoded media time relative to narration duration, not a guaranteed wall-clock ETA. Only two render jobs may run concurrently per backend process. Run a single backend worker unless a shared queue/worker coordination service is configured; SQLite alone does not coordinate in-memory cancellation events across multiple worker processes.

## Documentary video compositor

The Work studio supports a reviewed scene timeline with per-scene motion (slow zoom, pan left/right or static) and optional animated overlays: security notification, message reveal, evidence highlight and illustrative data chart. These are composited with FFmpeg over uploaded or ASTRA-generated illustrative scene graphics. They are visual storytelling devices, not verified evidence or screenshots. The renderer also detects clear audio pauses to adjust scene cuts when possible; subtitle timing remains estimated from script text and is not speech recognition or forced alignment. FFmpeg must be installed on the backend with `libx264`, `libass`, `drawtext`, `drawbox`, `zoompan` and `showwaves` support.

## Model and application flow

```text
Browser / iPhone PWA
        |
        v
ASTRA FastAPI backend
        |
        +--> Trusted ASTRA system instructions
        +--> Conversation history (SQLite)
        +--> User-managed memory (SQLite)
        |
        v
Provider runtime (one explicitly selected)
        |
        +--> Local Ollama --> installed local model
        |
        +--> OpenAI-compatible API --> configured hosted model
        |
        v
Generated response --> ASTRA API --> Browser
```

For documentary work, ASTRA currently sends a stage-specific prompt and your topic/context to the selected model. The returned material is a draft. A research brief generated without retrieved sources is a research plan, not completed research. A scene plan is text direction, not actual scene footage.

## Security behaviour after hardening

- `/health` is public for connection checks.
- `/health` is public for deployment checks.
- ASTRA remote access uses its own owner login, not the legacy shared `ASTRA_ACCESS_KEY`.
- `/api/auth/login`, `/api/auth/me` and `/api/auth/logout` are the only unauthenticated auth routes; all other `/api/*` routes require a valid server-side session when bootstrap credentials are configured.
- Mutating API requests also require the session-bound `X-ASTRA-CSRF` header.
- Sessions use opaque random tokens stored only as hashes, HttpOnly cookies, seven-day expiry and server-side logout revocation.
- CORS is allowlist-based. Configure the exact frontend origin in `CORS_ALLOWED_ORIGINS`; do not use `*`.
- The chat request schema rejects caller-supplied `system_prompt`.
- Ollama port 11434 must never be exposed directly to the internet.

**Scope:** this release is intentionally single-owner. It gates the complete workspace and model API behind one owner account; it is not yet a multi-user tenant system with separate per-user project databases. Public signup is disabled.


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
This is a working local MVP, not a newly trained foundation model or a reproduction of a proprietary GPT model. The model can be wrong; verify cybercrime facts against primary sources. Live web research/citations, voice generation, scene-aware AI footage generation and multi-user tenant isolation remain planned. Persistent conversation memory and the first-party single-owner login gate are implemented; neither is automatic learning nor multi-user account isolation. The FFmpeg documentary renderer supports branded title overlays, animated waveform, estimated subtitles, ordered JPG/JPEG/PNG/WEBP scene stills, scene-specific duration, optional on-screen heading, and slow-zoom/pan-left/pan-right/static motion presets. The final scene can automatically fill the remaining narration duration. Exports support landscape (16:9), portrait (9:16) and square (1:1). Subtitle timing is still estimated from word counts, not speech recognition or forced alignment. It does not yet generate original AI footage or provide a multi-track audio/video editor.

For a Render Python service whose **Root Directory** is `backend`, `backend/apt.txt` lists the FFmpeg and DejaVu font packages required by this renderer. Confirm the deploy log installs these packages and that `ffmpeg -filters` includes `drawtext`, `drawgrid`, `zoompan`, `showwaves` and `subtitles`, and `ffmpeg -encoders` includes `libx264`. Other hosts must install the same system packages themselves. The renderer executes on the connected backend; it does not use the phone's CPU. Do not expose the local API publicly without authentication and HTTPS.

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

The Codespaces workspace is a development/test environment, not a free GPU model host. When `MODEL_PROVIDER=ollama`, the AI chat endpoint expects an Ollama server at the configured URL. If the OpenAI-compatible provider is explicitly selected, it uses that configured endpoint instead. Without an Ollama instance, the health page and automated API tests work, but live model responses return a clear connection error. For actual inference at zero API cost, run Ollama on your own computer when available, or connect to a separately controlled machine you own. Never expose Ollama port 11434 publicly.

### Run tests in Codespaces

```bash
cd backend
pytest -q
```

GitHub Actions also runs the backend test suite on pushes and pull requests to this development branch.


## Website interface

The website is a responsive, mobile-accessible workspace with a simplified ChatGPT-style layout:
- A persistent, text-labelled top navigation: **Chat**, **Work** and **Settings**.
- Chat is the default landing view, with conversation history, project folders and a focused message composer.
- The history sidebar can be collapsed or reopened with the toggle beside the conversation title. Its collapsed preference is remembered in this browser, and **New chat** stays available even while history is hidden.
- The message log and composer are centred with a readable maximum width; the message box grows as you type, up to its height limit.
- Model selection and connection status are tucked into a collapsed **Model settings** disclosure, keeping the composer uncluttered while retaining model choice.
- Work opens the Decode Cyber Crime Documentary Studio.
- Settings contains backend connection and runtime diagnostics.
- Chat history is stored by the backend in local SQLite; the browser restores the last active conversation.

The backend remains the source of model configuration. If Ollama is unreachable from the backend runtime, model actions return an actionable error; the website itself and health endpoint can still load.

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

The web UI now provides a persistent text-labelled **Chat / Work / Settings** top navigation. Chat opens by default; Work opens the documentary production workspace; Settings contains runtime and backend connection controls. The conversation workspace includes:
- Persistent chat history backed by local SQLite, including conversation titles and full turn retrieval.
- New chat creation and switching between previous conversations.
- Project folders that can be created, used to filter chats, and assigned to or removed from conversations.
- Chat and Work navigation: Chat opens the conversation workspace; Work opens the existing Documentary Studio.
- Automatic restoration of the last active conversation in the browser.

Project and conversation APIs: `GET/POST /api/projects`, `DELETE /api/projects/{id}`, `GET/POST /api/conversations`, `GET /api/conversations/{id}`, `PATCH /api/conversations/{id}/project`, and `DELETE /api/conversations/{id}`. Deleting a project moves its conversations back to All chats rather than deleting the conversations. Storage remains local to the configured SQLite workspace. ASTRA owner login protects remote API access; the initial release is single-owner and does not provide multi-user tenant isolation.


## Mobile-accessible ASTRA web app

The `web/` directory is a responsive browser interface and installable PWA shell. It can be published as a static website independently of the local inference backend. The UI supports a configurable API base URL and signs in using the ASTRA owner session cookie; credentials are never stored in browser local storage.

For remote use while keeping inference on the laptop:
1. Run the FastAPI backend on the laptop and keep the selected model runtime available.
2. Set `ASTRA_ADMIN_EMAIL` and a unique `ASTRA_ADMIN_PASSWORD` (minimum 14 characters) in `backend/.env` or the host's secret manager.
3. Expose only the FastAPI port through a secure HTTPS tunnel. Do not expose Ollama port 11434 directly.
4. Set `CORS_ALLOWED_ORIGINS` to the exact HTTPS origin of the browser UI.
5. Open the ASTRA web app on the phone and sign in with the owner credentials. The backend and model runtime must remain online for model operations, history and rendering.

To install the web app on iPhone, open its HTTPS website in Safari and use Share → Add to Home Screen. On Android, use the browser's Install app / Add to Home screen option. This PWA shell does not provide background model inference or cloud-synced storage.

Security: `/health` is public. All other workspace APIs require the ASTRA owner session, and mutating requests require CSRF validation. CORS is restricted to exact configured origins. Use HTTPS and persistent storage for the authentication database.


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


## Opt-in evidence-bounded self-review

The API exposes `POST /api/verification/review` for an explicit second-stage review of a draft. It runs two model calls: (1) a claim audit against only the evidence text supplied in the request, then (2) a cautious revision using that audit. The response includes the audit, revised draft, whether evidence was supplied, and the status `MODEL_ASSISTED_REVIEW_NOT_INDEPENDENT_VERIFICATION`.

Example request:

```json
{
  "draft": "Paste the draft to review (minimum 20 characters).",
  "evidence": "Paste relevant source excerpts here. Leave empty if none is available."
}
```

This is not live web research, source authentication, or a guarantee that the model's audit is correct. A source URL or title without relevant source content is not treated as proof. With no evidence, factual claims must remain unverified. The endpoint is opt-in; normal chat is unchanged. Each explicit review uses two completions from the currently configured provider. If a paid provider is configured, those calls may incur charges; keep the local Ollama provider selected for local inference.


## Evidence ledger API (implemented baseline)

The local SQLite evidence ledger stores source material, provenance metadata, content hashes and atomic claims linked to source IDs. It is a record-keeping and review foundation—not a web crawler or an independent fact checker.

- `POST /api/evidence/sources`: store user-supplied text, a URL plus content already obtained by the user, or a file reference. URL records require absolute HTTP(S) URLs; the API does **not** fetch the URL.
- `GET /api/evidence/sources`: list source metadata and content hashes.
- `GET /api/evidence/sources/{source_id}`: retrieve a source record and stored content.
- `POST /api/evidence/claims`: create an atomic claim with source IDs. Status defaults to `UNVERIFIED`; a claim and its linked sources must share the same project scope.
- `PATCH /api/evidence/claims/{claim_id}`: explicitly update a claim's review status and rationale. This is a manual label, not an automatic model verdict.
- `GET /api/evidence/claims`: list claim records and source links.

Each stored source includes a SHA-256 hash of the exact normalized content. The response explicitly labels supplied material `USER_SUPPLIED_CONTENT_NOT_AUTHENTICATED`. A hash proves content identity relative to the stored record; it does not prove publisher identity, publication date or truth. Status values are review labels and are not automatically inferred by the model.

The evidence database is `astra_evidence.sqlite3` under the configured workspace directory. This initial version is single-owner and protected by the ASTRA login gate. It is not yet multi-user tenant-isolated; do not enable public signup or treat it as a shared SaaS workspace.

## Model Gateway hardening

The server validates provider selection (`ollama` or `openai_compatible`), absolute HTTP(S) provider base URLs, configured model identifiers and a positive request timeout capped at 600 seconds. Model output is capped by `MODEL_MAX_OUTPUT_TOKENS` (128–8192; default 2048). Arbitrary request-time model overrides are rejected; provider/model changes must be made in server configuration. Cloud authentication, rate-limit, HTTP and malformed-response failures are returned as generic safe errors without reflecting provider response bodies or secrets.


## OpenRouter connection (explicit provider)

To route assistant and Documentary Studio generation through OpenRouter, configure the backend environment (not the browser):

- `MODEL_PROVIDER=openai_compatible`
- `COMPATIBLE_API_BASE_URL=https://openrouter.ai/api/v1`
- `COMPATIBLE_API_KEY`: your OpenRouter key, stored as a server-side secret
- `COMPATIBLE_MODEL`: an exact model slug enabled in your OpenRouter account

The OpenAI-compatible adapter sends Chat Completions requests to `/chat/completions`. The server does not expose the key to the frontend. Model availability, free/paid status, rate limits and context limits are controlled by OpenRouter and the selected model; verify them in your account. ASTRA does not silently switch providers if OpenRouter fails. This connection is independent of ASTRA Native development: selecting OpenRouter does not train or improve the native weights.

## ASTRA Native — independent model engineering

ASTRA Native has an experimental decoder-only Transformer implemented in this repository and a locally trained model pipeline. It does not load Qwen, Llama, GPT, Ollama model weights or hosted-model weights. Its tokenizer is also implemented in this repository:

- **ASTRA byte-fallback BPE:** a deterministic pair-merging tokenizer trained only on the supplied training split. Its base vocabulary is all 256 UTF-8 byte values plus ASTRA's PAD/BOS/EOS IDs, so unseen scripts and Unicode characters remain representable without an external tokenizer.
- **Tokenizer artifacts:** training writes `astra_bpe.json`; checkpoint manifests record its SHA-256 and vocabulary size. The inference loader verifies the artifact before loading the model.
- **Model architecture:** RoPE, RMSNorm, SwiGLU, grouped-query attention, causal attention, tied token embeddings and KV-cache inference.
- **Training:** random initialization, next-token objective, optional assistant-only loss masking for role-marked data, held-out file-level validation, checkpointing and resumable optimizer state.

**This is an experimental model and training pipeline—not yet a capable conversational assistant.** No trained weights or corpus are included. A small model trained for a few hundred steps is only a pipeline smoke test, not evidence of general intelligence or reliable multilingual ability.

### Train an experimental native checkpoint

Install the local training dependency:

```bash
python -m pip install -e ".[local-model]"
```

Prepare a source folder containing legally usable UTF-8 `.txt`, `.md` or schema-checked `.jsonl` files. JSONL accepts `{"text":"..."}`, `{"role":"user|assistant|system","content":"..."}`, or `{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}`. Invalid UTF-8 files and malformed JSONL files are reported and excluded. Private conversations and unlicensed copyrighted content must not be used.

Run the ASTRA-owned corpus preparation stage first:

```bash
python scripts/prepare_astra_corpus.py --input ./training_sources --output ./training_prepared --validation-ratio 0.1 --seed 42 --min-chars 40
```

The preparation stage normalizes Unicode text, removes exact and case-normalized duplicate documents, rejects short records, counts Unicode script blocks (not language labels), and creates a deterministic document-level train/validation split. It writes `train/`, `validation/` and `prepared_manifest.json`. The manifest records source hashes, output-file hashes, split membership, script counts, duplicate/rejection counts and the seed. The corpus itself stays local and is never uploaded.

Run the independent quality and approval audit before training:

```bash
python scripts/audit_astra_corpus.py --corpus ./training_prepared --rights-attested
```

The audit verifies the manifest and file hashes, measures document-length and script distributions, checks optional script-share targets, scans for likely email addresses, Indian phone numbers, exposed API credentials and corrupt control characters, and looks for high-overlap train/validation near-duplicates. It writes `quality_report.json`. Rights attestation is an explicit operator assertion; it is not legal verification. Sensitive-data and train/validation contamination findings block approval. Script targets are configurable with a JSON file, for example `--script-targets ./script_targets.json`, whose values are minimum shares of detected script characters. Script-block counts do not identify languages or prove language proficiency.

Only a report with status `APPROVED`, bound to the exact current prepared-manifest hash, is accepted by the trainer. If a source file changes, rerun preparation and audit. Resolve blockers before attesting and training.

Train only from the prepared output:

```bash
python scripts/train_astra_native.py --corpus ./training_prepared --output ../workspaces/astra-native --tokenizer bpe --tokenizer-vocab-size 1024 --steps 300 --batch-size 1 --sequence-length 128 --d-model 128 --layers 2 --heads 4 --kv-heads 2 --grad-accumulation 1 --warmup-steps 25 --min-lr-ratio 0.1 --eval-every 25 --eval-batches 8 --save-every 50 --script-balanced-sampling
```

The trainer automatically selects CUDA, Apple MPS or CPU with `--device auto` (or choose one explicitly). FP32 remains the safe default. Optional memory-saving and mixed-precision modes:

```bash
python scripts/train_astra_native.py --corpus ./training_prepared --output ../workspaces/astra-native --device auto --precision bf16 --gradient-checkpointing --steps 300 --batch-size 1 --sequence-length 128 --d-model 128 --layers 2 --heads 4 --kv-heads 2
```

Use `--precision fp16` only on CUDA; it enables gradient scaling. `--precision bf16` is accepted on CUDA devices reporting BF16 support and on CPU. MPS currently uses FP32. Gradient checkpointing trades extra compute for lower activation memory and is applied only to training forwards. Training logs include measured tokens/second; the training manifest records device, precision, elapsed time and CUDA peak allocated memory when applicable. Resume requires the same precision mode as the saved training state. These options are not enabled by default; benchmark short runs on the actual machine before increasing model size.

Before training, the trainer verifies the prepared manifest, every file SHA-256, the exact file set, duplicate-free split contents, and the approved quality report's binding to the current manifest. ASTRA learns BPE merges from the training documents only; validation documents are not used to build the tokenizer. Token IDs and loss masks are written to local int64 disk caches and memory-mapped for sampling, avoiding a second full in-RAM token copy. Sampling stays within document boundaries; `--script-balanced-sampling` samples dominant Unicode-script buckets evenly (this is not language identification). The optimizer uses linear warmup followed by cosine decay, configurable gradient clipping and weight decay, periodic validation, and a best-validation-loss snapshot. Outputs include `astra_bpe.json`, `config.json`, `model.pt`, `best_model.pt`, `best_model_manifest.json`, `training_state.pt`, `training_manifest.json` and `checkpoint_manifest.json`. Use `--resume` to continue from the saved optimizer/model state and exact tokenizer artifact. Best validation loss is only a training metric, not proof of assistant quality or safety.

The tokenizer's byte fallback preserves text not seen during tokenizer training, including Hindi, English, mixed-script text and emoji. Token compression and model quality still depend on corpus size and composition. A byte-fallback tokenizer guarantees representation, not language understanding.

Do not train on private conversations or unlicensed copyrighted material. Keep source corpora and checkpoints out of Git unless there is a deliberate, reviewed reason to version them. Before any real release, scale the lawful multilingual corpus, train substantially longer, evaluate each supported language and task, and perform safety testing.

### Current model limitations

- No trained checkpoint is shipped; ASTRA Native cannot yet produce useful answers.
- No GPU acceleration, distributed training, instruction tuning, preference optimization or retrieval-augmented generation is implemented in this first milestone.
- The starter architecture and BPE implementation are intentionally small and experimental; they are not comparable to frontier assistants.
- Training quality depends on corpus quality, diversity, licensing, compute and evaluation. Do not claim multilingual competence until benchmarked separately for each language and task.


## Current engineering additions (branch `feature/astra-ai-6.2-hybrid`)

- Chat user turns are written to SQLite before inference starts; successful assistant turns are stored after generation. A provider failure therefore does not discard the submitted user message.
- The browser keeps a bounded localStorage chat cache and merges cached conversations into the recent-history list when server history is missing. The server remains authoritative when its conversation endpoint responds.
- Server-side SQLite durability across host restarts depends on the deployment filesystem. On Render, configure a persistent disk and point `WORKSPACE_DIR` at its mounted path before expecting server-side history to survive instance replacement. Browser cache is a recovery copy, not a substitute for server backups or account-level sync.
- Deep Research local retrieval now uses BM25-style lexical ranking and returns excerpts with source IDs, content hashes and character offsets. These excerpts remain unauthenticated user-supplied evidence.
- `POST /api/intelligence/investigate` produces an evidence-bounded defensive investigation brief: candidate excerpts, manually reviewed claim statuses, contradictions/disputes, unknowns, next query ideas and explicit risk flags. It does not label excerpts as established facts.
- ASTRA Native training now supports held-out file-level validation, validation-loss reporting, periodic checkpointing and resume state. This remains experimental from-scratch training, not a pretrained assistant.

### Chat history persistence notes

The frontend cache is local to the browser profile and device. Clearing site data, using private browsing, switching browsers/devices or exhausting browser storage can remove that recovery copy. Server-side conversation history is stored in SQLite under the configured workspace directory. A cloud host with an ephemeral filesystem can lose SQLite data on restart/redeploy; use a persistent mounted disk or a managed database for durable remote history. No deployment or paid storage service is enabled by this code change.


### ASTRA Native Training Benchmark v1

Run a local synthetic compute benchmark from the `backend` directory:

```bash
python scripts/benchmark_astra_training.py --device cpu --precision fp32 --steps 20 --warmup-steps 3 --batch-size 1 --sequence-length 64 --d-model 64 --layers 2 --heads 4 --kv-heads 2 --threads 4 --output ./astra-training-benchmark.json
```

The benchmark performs actual forward/backward/optimizer steps on ASTRA Native, excludes warm-up steps from throughput timing, reports tokens/second and optimizer steps/second, records before/after process RSS when `psutil` is installed (and CUDA peak allocated memory on CUDA), measures validation loss on a separate deterministic synthetic token batch, and saves/reloads a temporary checkpoint to verify exact logits. It does not require a real corpus or write benchmark checkpoints into the repository.

**Interpretation:** this is a training-engine and checkpoint-integrity benchmark only. Synthetic tokens do not measure language learning, factuality, safety, multilingual competence or generalization. For model-quality evaluation, train on a legally usable corpus that has passed ASTRA's preparation and quality-approval gates, then run `scripts/evaluate_astra_native.py` on the exact held-out validation split. Compare throughput only on the same machine, PyTorch build, thread settings and thermal conditions. CPU RSS is sampled before/after, not a true peak-RSS measurement.


### Automatic script-to-scene planning

The Work studio includes a first-pass scene planner at `POST /api/documentary/scene-plan`. It groups narration into editable scene cards, suggests a short heading, an estimated duration, a motion preset and a visual direction. The v1 planner is deterministic sentence grouping plus transparent keyword rules; it does not call an external LLM, does not claim semantic understanding, does not generate footage, and does not verify visual evidence. When scene images are selected, the planner maps scene suggestions to their upload order. Review and edit every suggestion before rendering.


### Documentary caption engine v1

The Work studio's MP4 renderer supports four selectable caption presets: Cinematic (gold active-word fill), Investigative (cyan), Breaking News (red), and Minimal (white base with a restrained cyan active-word accent). Captions are rendered as ASS subtitles with per-word karaoke timing, keyword colour emphasis, a restrained fade-in/fade-out and a small scale settle. Layout is fixed to the selected output aspect ratio with consistent centre alignment, outline, shadow and safe-area margins. Caption cues are grouped to a maximum of five words to keep the reading rhythm compact on mobile.

Caption timing is estimated from script word weights across the measured audio duration. It is **not** speech recognition, forced alignment or a guarantee of word-accurate sync. The selected preset and timing method are returned in MP4 response headers. FFmpeg must include libass and the DejaVu Sans font family must be available on the host.


## Documentary preview mode

The Work studio offers a half-resolution preview render before final export. Preview mode preserves the selected aspect ratio and complete edit timeline while reducing output dimensions and render cost (for example, 960×540 for landscape). Final mode remains full resolution. Preview output is for editorial review, not publication.


## Scene transitions

Each scene can choose its incoming transition: hard cut, crossfade, wipe-left or dissolve. Non-cut transitions use short FFmpeg xfade overlaps and preserve the narration's total runtime by extending the final visual frame. The first scene has no incoming transition. Transition rendering is performed locally by FFmpeg.


## WebSocket chat transport (experimental)

The feature branch `feat/astra-websocket-transport` adds an authenticated WebSocket endpoint at `/api/ws/chat`. Use `wss://` in remote deployments; TLS is terminated by the ASGI server or trusted reverse proxy. ASTRA does not create raw TLS sockets inside the application.

The endpoint uses the existing ASTRA owner session cookie, checks browser Origin against `CORS_ALLOWED_ORIGINS`, rejects insecure remote WebSocket transport, and optionally negotiates the `astra.v1` subprotocol. Local loopback development remains available when owner authentication has not been configured.

Client messages are JSON objects:

```json
{"type":"chat","message":"Explain prompt injection","conversation_id":null,"reasoning_mode":"normal"}
```

Supported control messages are `{"type":"ping","id":"..."}` and `{"type":"pong","id":"..."}`. The server emits `status`, `completed`, `error`, `ping`, and `pong` events. A completed response includes the conversation ID, effective model ID, and answer.

The transport applies bounded incoming request and outgoing message queues, UTF-8 message-size checks, a pending-byte budget, heartbeat timeout, and connection cleanup. Queue saturation closes the connection with a retryable overload code rather than allowing unbounded memory growth.

**Current limitation:** this is a persistent WebSocket request/response transport, not token-by-token model streaming. The current ASTRA Native inference function returns a completed string; incremental token generation is a separate model-runtime change and is not simulated by splitting a completed answer into fake chunks.
