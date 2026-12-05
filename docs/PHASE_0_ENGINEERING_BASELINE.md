# ASTRA Phase 0 — Engineering Baseline

**Date:** 2026-12-05  
**Branch:** `feature/astra-ai-6.2-hybrid`  
**Baseline commit:** `312adebb51521006cb8f058efd259ec1e6723fbc`  
**Scope:** Read-only repository and CI inspection. No runtime configuration, deployment, or paid provider was changed.

## 1. Baseline test result

The GitHub Actions workflow **ASTRA backend tests** completed successfully for the baseline commit.

- Workflow run: `47486420557`
- Job: `test` — success
- Python: 3.12.16
- FFmpeg/FFprobe installation and capability checks: passed
- Backend editable install: passed
- Pytest: **27 passed, 0 failed, 2 warnings** (1.76 seconds)

Warnings observed:
1. An upstream OpenTelemetry deprecation warning from the installed FastAPI dependency stack.
2. A Starlette deprecation warning about using httpx with `starlette.testclient`.

This is evidence that the existing CI suite passes in its GitHub Actions environment. It is not evidence of a successful local Windows run, live model-provider connectivity, or a production deployment health check.

## 2. Verified current capabilities

- FastAPI backend and same-origin browser workspace.
- Ollama is the default local model runtime.
- An OpenAI-compatible provider adapter exists; the runtime does not automatically switch providers.
- SQLite-backed conversation, project and user-managed memory operations.
- Documentary text-drafting stages: research brief, script, scene plan, Shorts and SEO.
- Local FFmpeg MP4 rendering accepts narration audio plus a supplied script.
- Current video renderer uses a navy background and animated waveform. Subtitle timing is estimated from script word counts, not aligned to speech.
- Existing tests cover health/homepage, mocked chat and documentary draft responses, memory/workspace operations, runtime routing, subtitle estimation, video API behavior and an FFmpeg integration test.

## 3. Findings requiring remediation

### P0 — Remote API authentication is fail-open when no key is configured

The API middleware checks `ASTRA_ACCESS_KEY` only when the setting is non-empty. If the service is reachable remotely and the variable is unset, `/api/*` requests are not challenged. The example environment file labels the key as required for remote exposure, but the code does not enforce that requirement.

**Required action:** Before any remote/public exposure, enforce a secure startup/configuration policy or otherwise make remote access impossible without authentication. Add tests for missing, incorrect and valid credentials. Do not change production environment variables as part of this baseline.

### P0 — CORS allows every origin

The current middleware uses `allow_origins=["*"]`, `allow_methods=["*"]` and `allow_headers=["*"]`.

**Required action:** Replace the wildcard with an explicit, environment-configured origin allowlist appropriate to the deployment topology. Add preflight and disallowed-origin tests. Do not assume the frontend origin until deployment configuration is verified.

### P1 — Duplicate route declarations

The conversation and project route group is declared twice in `backend/app/main.py`. The duplicate handlers use the same HTTP methods and paths, which can make route selection and generated OpenAPI behavior confusing. The two conversation-list implementations also differ in their handling of the special `project_id=none` filter.

**Required action:** Consolidate to one canonical declaration per method/path, preserve the intended `none` behavior, and add route-registration/behavior regression tests.

### P1 — Client-supplied content is elevated to system role

The chat endpoint accepts `system_prompt` from the request and appends it as another `system` message after ASTRA's base system prompt. This grants caller-controlled text system-level priority and creates an avoidable instruction-boundary weakness.

**Required action:** Remove this override or treat any user-provided customization as untrusted user-level data with a narrowly defined schema. Add a regression test proving user content cannot replace the trusted system policy.

### P1 — Upload and render resource controls need further review

The video endpoint reads at most `MAX_AUDIO_BYTES + 1` bytes before rendering, and the renderer has a 100 MB limit and a two-hour duration bound. However, operational controls such as per-user quotas, job cleanup/retention, concurrent render limits and request-level rate limits are not established by the inspected implementation.

**Required action:** Review and test resource exhaustion and workspace retention before remote exposure.

## 4. Gaps in the current automated test suite

The existing 27 tests do not establish:
- Authentication behavior for remote API access.
- CORS allowlist behavior.
- Duplicate route absence and OpenAPI uniqueness.
- Prompt-injection resistance at the chat API trust boundary.
- Evidence provenance or live-source verification (live research is not implemented).
- Permission gates for consequential external actions (agent tools are not implemented).
- Speech recognition or forced alignment (neither is implemented).
- Scene-aware visual generation or timeline editing (not implemented).

## 5. Recommended remediation sequence

1. Lock down authentication defaults and define the allowed-origin configuration.
2. Consolidate duplicate routes and add API contract regression tests.
3. Close the caller-controlled system-prompt trust-boundary issue.
4. Add typed evidence, task and permission-policy schemas with deterministic tests.
5. Add typed documentary scene-manifest validation and tests.
6. Only then begin ASR and timestamp-alignment adapters.

## 6. Change and deployment record

- Repository source was inspected through GitHub at the baseline commit.
- Existing GitHub Actions logs were inspected; the test result above is taken from the actual pytest output.
- This baseline report does not modify application behavior.
- No secrets were read or changed.
- No external provider calls, paid services, production environment changes or deployments were initiated.
- `main` was not modified.
