# ASTRA Remote Free GPU Worker

This worker is designed to run on a **remote GPU machine**, not on the iPhone and not on the ASTRA Render CPU service. It exposes the private worker API consumed by ASTRA's cloud backend and delegates image/video inference to a local ComfyUI instance.

No paid inference APIs are called. ComfyUI must use model weights installed on the GPU machine. Model and checkpoint licences remain the operator's responsibility.

## Architecture

- iPhone Safari: ASTRA webpage, prompt and audio upload.
- ASTRA cloud backend: authentication, orchestration, job tracking, FFmpeg final assembly.
- This worker: local Whisper transcription and remote ComfyUI scene generation.
- ComfyUI: runs whichever compatible open/free model workflows you install.

## Deploy on a remote GPU host

1. Install ComfyUI on the GPU host and install the model checkpoints/custom nodes needed by your selected workflow(s).
2. Export each ComfyUI workflow in **API format** (not the normal UI workflow format).
3. In each API workflow, replace the positive prompt text with `{{PROMPT}}`, negative prompt text with `{{NEGATIVE_PROMPT}}`, and set numeric values using `{{WIDTH}}`, `{{HEIGHT}}`, `{{SEED}}`, `{{FRAMES}}` and `{{FPS}}` where supported. Optional title placeholder: `{{SCENE_TITLE}}`.
4. Create a JSON model catalogue on the worker host, for example:

```json
[
  {"model":"Wan 2.2","kind":"video","path":"/opt/astra/workflows/wan22_api.json","priority":10,"min_vram_gb":16},
  {"model":"LTX-Video","kind":"video","path":"/opt/astra/workflows/ltx_api.json","priority":20,"min_vram_gb":12},
  {"model":"SDXL","kind":"image","path":"/opt/astra/workflows/sdxl_api.json","priority":30,"min_vram_gb":8}
]
```

These are examples, not included weights or guaranteed compatible workflows. Use paths for workflows that you have actually installed and tested. The worker checks available VRAM when ComfyUI reports it, tries video workflows first, and falls back through compatible workflows in priority order. If no VRAM reading is available, entries with a non-zero `min_vram_gb` are skipped.

5. Run the worker beside ComfyUI (or on a host that can reach it):

```bash
docker build -f worker/Dockerfile -t astra-free-gpu-worker .
docker run --rm -p 8080:8080 \
  -e ASTRA_WORKER_TOKEN='SET_A_LONG_RANDOM_SECRET' \
  -e ASTRA_COMFYUI_URL='http://host.docker.internal:8188' \
  -e ASTRA_COMFYUI_WORKFLOW_CATALOG='/config/model_workflows.json' \
  -e ASTRA_WHISPER_MODEL='small' \
  -e ASTRA_WHISPER_DEVICE='cuda' \
  -e ASTRA_WHISPER_COMPUTE_TYPE='float16' \
  -v /absolute/path/model_workflows.json:/config/model_workflows.json:ro \
  -v /absolute/path/workflows:/opt/astra/workflows:ro \
  astra-free-gpu-worker
```

On Linux, `host.docker.internal` may need `--add-host=host.docker.internal:host-gateway`. For GPU access, configure the host's NVIDIA Container Toolkit and use the runtime options required by that host. If ComfyUI runs in the same container/network, set its reachable internal URL instead.

Expose the worker only through HTTPS (reverse proxy/tunnel). Do not publish ComfyUI's port publicly. Keep the worker token secret.

## Configure ASTRA backend

Set these environment variables on the ASTRA API service (never in browser JavaScript):

- `ASTRA_GPU_WORKER_URL=https://your-worker-host.example`
- `ASTRA_GPU_WORKER_TOKEN=<same long random secret as worker>`

The ASTRA backend validates HTTPS URLs and sends a bearer token. Once reachable, Documentary Studio checks worker status and automatically:
1. Sends narration to the worker for local faster-whisper word timestamps.
2. Sends scene prompts to the worker.
3. Selects the highest-priority compatible video workflow; if it fails, tries the next compatible workflow, then image workflows.
4. Returns generated scene MP4/image assets to ASTRA for captions, motion graphics, narration sync and final FFmpeg export.

If the worker is absent or not reachable, ASTRA uses its procedural illustration fallback. It never calls a paid API.

## Worker API contract

- `GET /health`: readiness, model catalogue and free-only flag.
- `POST /v1/transcribe`: multipart audio + optional language; returns transcript and word timestamps.
- `POST /v1/generate-scenes`: JSON scene plan; returns exactly one base64 MP4/image per scene, plus selected model and `free_only: true`.

The worker and ASTRA enforce 15 MB per scene asset and 100 MB total output limits. ComfyUI workflows should encode short clips efficiently (or return still images) to stay within those limits.

## Free hosting caveat

The worker software is free/open source, but GPU compute is a separate resource. Free GPU sessions are often temporary, queued, or capped; there is no guarantee of a free, always-on GPU endpoint. ASTRA's webpage and CPU backend can remain cloud-hosted without the worker, but photorealistic AI video generation requires a reachable GPU worker with installed weights.
