# Initial Architecture

## High-level components

- **Web UI:** chat, projects, job monitor and media review.
- **API:** FastAPI boundary for sessions, projects, model providers and workflow jobs.
- **Model gateway:** provider interface; local Ollama adapter is the first planned implementation.
- **Agent orchestrator:** explicit, resumable workflow stages with typed inputs and outputs.
- **Research layer:** source registry containing URL, publisher, publication date, retrieval date and claim references.
- **Media pipeline:** local TTS, generated graphics, FFmpeg composition and quality checks.
- **Storage:** SQLite for local metadata initially; project assets remain in user-selected workspace folders.

## Documentary workflow

1. Topic intake and scope definition.
2. Research collection with source URLs and dates.
3. Claim ledger: supported, disputed, outdated or unverified.
4. Script drafting in Hindi/Hinglish.
5. Human approval of the research dossier and script.
6. Narration, scene plan and asset generation.
7. FFmpeg assembly, subtitles and render validation.
8. Thumbnail/SEO/Shorts package.
9. Final human review; publishing remains manual unless separately authorized.

Every stage should save its inputs, outputs, status and error details so a failed run can resume without repeating completed work.

## Security boundaries

- Never execute model-generated shell commands directly on the host.
- Restrict file operations to a configured workspace root and reject path traversal.
- Require explicit approval for destructive actions, installs, external uploads and publishing.
- Keep credentials in environment variables or an OS secret store; commit only safe examples.
- Treat web pages, uploaded files and model outputs as untrusted data.
- Log tool activity without logging secrets or unnecessary personal data.

## Initial implementation order

1. API health and test foundation.
2. Hardware/runtime inventory and Ollama connectivity check.
3. Model-provider interface and chat endpoint.
4. Frontend shell and chat history.
5. Project/job persistence.
6. Documentary workflow stages and media tools.
