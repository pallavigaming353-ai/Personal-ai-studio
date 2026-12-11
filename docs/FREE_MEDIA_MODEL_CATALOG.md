# ASTRA Free Media Model Catalogue

ASTRA exposes a curated catalogue at `GET /api/media/models`. Optional filters:

- `category=video_generation`
- `category=image_generation`
- `category=speech_to_text`
- `category=text_to_speech`
- `category=video_image_enhancement`
- `commercial_only=true` returns only entries whose current metadata class is `allowed_subject_to_license`.

## Important scope

This first change registers model metadata only. It does **not** download model weights, start inference, or claim that a model is installed or ready. The response explicitly returns `catalogue_only=true` and `downloaded_or_ready=false`.

A downloadable checkpoint is not automatically unrestricted for commercial use. The catalogue distinguishes permissive licences from conditional or review-required terms. Check the exact release, checkpoint, voice and dataset licences before using generated assets in a monetized Decode Cyber Crime video.

## Integration plan

1. Keep the catalogue independent from ASTRA Native's language-model runtime.
2. Add a local media worker interface (ComfyUI first) with health checks and explicit workflow selection.
3. Add install manifests and hardware preflight; never download multi-GB weights automatically.
4. Integrate video generation first with Wan 2.2, then add compatible LTX/CogVideoX/Hunyuan/Mochi workflows after licence and hardware checks.
5. Add Whisper/faster-whisper transcription and forced alignment so captions use measured speech timing rather than estimated word timing.
6. Add image generation, TTS, upscaling and interpolation adapters.
7. Add per-model smoke tests, output provenance and a human review gate.

## Hardware and cost policy

The runtime must not call paid APIs or consume hosted generation credits. Model inference must run locally on user-controlled hardware. A free cloud notebook or GPU session is optional and must never be assumed to be continuously available. ASTRA should show hardware requirements and refuse an install/run action when the selected worker cannot meet its preflight checks.

## Current laptop limitation

The Intel i5-1135G7 laptop without a suitable discrete GPU can run editing, orchestration and some CPU-side speech tasks, but it is not a practical host for most modern text-to-video checkpoints. The model catalogue is still useful for future GPU hardware or a separately controlled free GPU session.


## One-click prompt + narration generation

The authenticated endpoint `POST /api/documentary/auto-generate` accepts multipart fields:
- `prompt`: documentary topic and visual direction.
- `audio`: original narration audio (MP3, WAV, M4A, AAC, OGG or FLAC).
- Optional `title`, `language`, `aspect_ratio` and `caption_style`.

The endpoint uses local faster-whisper word timestamps, plans scenes from the transcript, generates original procedural illustrative graphics, and queues the existing FFmpeg renderer. Caption timing is derived from Whisper word boundaries. The supplied narration remains the master audio track.

Install the optional local speech dependency in the backend environment with:

```bash
cd backend && pip install -e ".[speech,dev]"
```

Runtime settings:
- `ASTRA_WHISPER_MODEL` (default: `small`)
- `ASTRA_WHISPER_DEVICE` (default: `cpu`)
- `ASTRA_WHISPER_COMPUTE_TYPE` (default: `int8` on CPU)

The first transcription may download the selected Whisper checkpoint. This is a free local model download, not a paid API call. The model is cached by faster-whisper/Hugging Face on the worker.

**Current visual-generation boundary:** this endpoint currently uses ASTRA's original procedural illustrations, motion graphics and animated captions as its guaranteed free fallback. It does not yet invoke Wan, LTX, HunyuanVideo, CogVideoX or ComfyUI to generate photorealistic AI video clips. Those models remain catalogue entries until a compatible local GPU worker and model-specific workflows are installed and verified. A Render CPU instance should not be treated as an AI video inference machine.


## iPhone-first cloud generation and remote GPU routing

The Documentary Studio browser remains the user interface. The iPhone does not run Python, Whisper, ComfyUI or video-generation weights. The ASTRA cloud backend receives the prompt/audio and owns job orchestration and final FFmpeg assembly.

When `ASTRA_GPU_WORKER_URL` and `ASTRA_GPU_WORKER_TOKEN` are configured on the ASTRA API service, the backend checks `GET /health`, sends audio to `POST /v1/transcribe`, and sends the scene plan to `POST /v1/generate-scenes`. The worker must report `free_only: true`; otherwise ASTRA rejects generated assets and retains its procedural fallback. The browser can inspect readiness at authenticated `GET /api/media/worker-status`.

The remote worker implementation and deployment instructions are in `worker/`. It connects to a local ComfyUI API on a separate GPU host, transcribes with faster-whisper, and routes scenes across configured ComfyUI API workflow JSON files. Configure `ASTRA_COMFYUI_WORKFLOW_CATALOG` on the worker with model names, workflow paths, priorities, kind (video/image) and minimum VRAM. The worker tries compatible video workflows first, falls back across priority-ordered workflows, and then tries image workflows. It checks free VRAM when ComfyUI reports it.

ASTRA backend environment variables (server-side only):
- `ASTRA_GPU_WORKER_URL`: HTTPS public worker URL.
- `ASTRA_GPU_WORKER_TOKEN`: bearer secret shared with the worker.

Worker environment variables and deployment instructions are documented in `worker/README.md`. Do not expose ComfyUI's port publicly; expose only the worker behind HTTPS and keep the bearer token secret.

The cloud backend can remain on a CPU plan for orchestration and final assembly, but free CPU plans may have memory, execution-time, sleep and ephemeral-storage constraints. A free remote GPU endpoint is not guaranteed to be always available. If the worker is not connected, ASTRA reports that state and uses the procedural illustrative-visual fallback; it does not pretend that AI video models ran. No paid inference API is used.
