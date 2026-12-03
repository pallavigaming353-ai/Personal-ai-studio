# ASTRA AI 6.2 Architecture

## Current milestone (0.2.0)

- **Web UI:** same-origin single-page interface served by FastAPI.
- **API:** FastAPI health, model discovery, assistant chat and documentary draft endpoints.
- **Model gateway:** Ollama HTTP adapter; local model inference is the default.
- **Documentary Studio:** prompt templates for research briefs, scripts, scene plans, Shorts and SEO drafts.
- **Configuration:** environment-based Ollama URL, model and timeout.
- **Tests:** API health and homepage smoke tests.

The current build is a local-first MVP. It does not yet provide persistent chat memory, live web research, source ingestion, voice synthesis, video rendering, user accounts or cloud inference.

## Hybrid deployment strategy

Local execution is authoritative: run the API and Ollama on the user's computer. Cloud deployment is an optional later layer for remote access, metadata sync or a lightweight frontend. A free cloud service must not be assumed to provide continuous GPU inference. Do not expose the Ollama port directly to the internet. Any remote access requires authentication, HTTPS, rate limiting and an explicit network/security review.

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
6. Narration, scene plan and asset generation (scene-plan text drafting implemented; media generation planned).
7. FFmpeg assembly, subtitles and render validation (planned).
8. Thumbnail/SEO/Shorts package (SEO and Shorts text drafting implemented; image/video generation planned).
9. Final human review; publishing remains manual unless separately authorized.

Every future stage should save inputs, outputs, status and error details so failed runs can resume without repeating completed work.

## Security boundaries

- Never execute model-generated shell commands directly on the host.
- Restrict file operations to a configured workspace root and reject path traversal.
- Require explicit approval for destructive actions, installs, external uploads and publishing.
- Keep credentials in environment variables or an OS secret store; commit only safe examples.
- Treat web pages, uploaded files and model outputs as untrusted data.
- Log tool activity without logging secrets or unnecessary personal data.
- Bind the initial API to 127.0.0.1; do not expose it publicly without authentication and HTTPS.

## Next implementation order

1. Run local setup and validate Ollama connectivity on target hardware.
2. Add conversation persistence and project memory.
3. Add safe web research/source registry with citations.
4. Add resumable agent workflows and permission-gated tools.
5. Add TTS, subtitle generation and FFmpeg rendering.
6. Add optional cloud deployment after authentication and security review.
