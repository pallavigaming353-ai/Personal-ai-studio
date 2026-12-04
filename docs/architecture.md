# ASTRA AI 6.2 Architecture

## Current milestone (0.3.0)

- **Web UI:** responsive same-origin workspace served by FastAPI.
- **API:** health, local model discovery, assistant chat, documentary drafting and audio-to-video rendering endpoints.
- **Model gateway:** Ollama HTTP adapter; local model inference is the default. The selected model is configured through environment variables.
- **Documentary Studio:** prompt templates for research briefs, scripts, scene plans, Shorts and SEO drafts.
- **Video renderer:** local FFmpeg pipeline accepts narration audio and a matching script, estimates subtitle timing from word counts, and produces a 1920x1080, 30 fps MP4 with a navy background and animated audio waveform.
- **Tests:** API health, homepage, chat and documentary draft smoke tests, subtitle timing tests and video endpoint response tests.

The current build is a local-first MVP, not a newly trained foundation model. Video rendering is a first assembly milestone, not AI footage generation or a scene-aware video editor. Subtitle timing is estimated, not speech-aligned. Hindi subtitle shaping and font fallback must be checked on the target FFmpeg build.

## Hybrid deployment strategy

Local execution is authoritative: run the API and Ollama on the user's computer. Cloud development environments such as Codespaces can run tests and serve the UI, but they do not automatically have access to the user's laptop Ollama instance or FFmpeg installation. A free cloud service must not be assumed to provide continuous GPU inference. Do not expose the Ollama port directly to the internet. Any remote access requires authentication, HTTPS, rate limiting and an explicit network/security review.

## Planned assistant components

- Conversation persistence and project-scoped memory.
- Model-provider abstraction beyond the initial Ollama adapter.
- Tool/agent orchestration with typed, permission-scoped tools.
- Optional retrieval-augmented generation over user-approved documents.
- Optional web research connector with source URL, publisher, publication date, retrieval date and claim references.
- Job queue and resumable stage state.

## Documentary workflow

1. Topic intake and scope definition.
2. Research collection with source URLs and dates (planned; not yet implemented).
3. Claim ledger: supported, disputed, outdated or unverified (planned).
4. Script drafting in Hindi/Hinglish (draft generation implemented).
5. Human approval of research dossier and script.
6. Narration, scene plan and asset generation (scene-plan text drafting implemented; voice and visual media generation planned).
7. Local FFmpeg assembly, estimated subtitles and MP4 response (first milestone implemented; scene-aware editing and speech-aligned subtitles planned).
8. Thumbnail/SEO/Shorts package (SEO and Shorts text drafting implemented; image/video generation planned).
9. Final human review; publishing remains manual unless separately authorized.

Every future stage should save inputs, outputs, status and error details so failed runs can resume without repeating completed work.

## Security and reliability boundaries

- Never execute model-generated shell commands directly on the host.
- Restrict file operations to a configured workspace root and reject path traversal.
- Require explicit approval for destructive actions, installs, external uploads and publishing.
- Keep credentials in environment variables or an OS secret store; commit only safe examples.
- Treat web pages, uploaded files and model outputs as untrusted data.
- Log tool activity without logging secrets or unnecessary personal data.
- Bind the initial API to 127.0.0.1; do not expose it publicly without authentication and HTTPS.
- Run blocking FFmpeg work in a worker thread so it does not block the FastAPI event loop.
- Apply upload size and media format limits before rendering.

## Next implementation order

1. Validate local setup, Ollama connectivity and a real MP4 render on target hardware.
2. Add conversation persistence and project memory.
3. Add safe web research/source registry with citations.
4. Add resumable agent workflows and permission-gated tools.
5. Improve video rendering with scene-specific assets, speech-aligned captions and render job status.
6. Add authentication and security review before any remote deployment.
7. Explore fine-tuning a specialised open-weight ASTRA model; training a foundation model from scratch is a separate long-term research and compute project.
