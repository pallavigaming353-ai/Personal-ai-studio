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
