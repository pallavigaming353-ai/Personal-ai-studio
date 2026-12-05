# ASTRA Security Hardening — First Pass

**Branch:** `feature/astra-ai-6.2-hybrid`  
**Scope:** API access gate, CORS defaults, chat instruction boundary and duplicate route removal.

## Implemented

### 1. Remote API access fails closed without a shared key

- `/health` remains public for service reachability checks.
- When `ASTRA_ACCESS_KEY` is empty, API requests from loopback clients are allowed for local development.
- Requests from non-loopback clients are rejected with HTTP 503 until a key is configured.
- When a key is configured, non-OPTIONS `/api/*` requests must include `X-ASTRA-KEY`; missing or incorrect values receive HTTP 401.
- Key comparison uses `secrets.compare_digest`.
- CORS preflight OPTIONS requests are allowed to reach the CORS middleware; the actual API request remains protected.

This is a shared-key gate, not a user-account system. It does not provide per-user identity, roles, project ownership or multi-tenant isolation.

### 2. CORS is allowlist-based

- Wildcard origins, methods and headers were removed.
- `CORS_ALLOWED_ORIGINS` accepts comma-separated exact origins.
- Empty configuration disables cross-origin browser access while same-origin use continues to work.
- Allowed methods and headers are explicitly limited to the current API needs.

### 3. Client cannot supply a system-role prompt

- `ChatRequest` now rejects unknown fields.
- The caller-controlled `system_prompt` field was removed.
- The chat endpoint sends ASTRA's trusted system prompt, stored conversation turns and the current user message; it no longer inserts a second client-controlled system message.

### 4. Duplicate API route declarations removed

The duplicate conversation/project endpoint declarations were consolidated. The canonical conversation list retains the `project_id=none` filter behaviour.

## Regression tests added

- Remote request with no key is denied.
- Incorrect key is denied.
- Correct key is accepted.
- Loopback development request works without a key.
- Health and CORS preflight bypass the API-key challenge.
- CORS origin parsing is exact and comma-separated.
- Duplicate method/path route registrations are rejected by a test.
- Client-supplied `system_prompt` receives HTTP 422 and does not reach the model.

## Configuration

In `backend/.env`:

```dotenv
# Local-only development; no key needed for localhost
ASTRA_ACCESS_KEY=
CORS_ALLOWED_ORIGINS=

# For a remote backend, set a long random shared key.
# For a separately hosted browser frontend, add its exact origin:
# CORS_ALLOWED_ORIGINS=https://your-frontend.example
```

Remote browser access requires HTTPS, the shared key, and the exact frontend origin in the CORS allowlist. Do not expose Ollama port 11434.

## Remaining security work

This is not a production security certification. Before public or multi-user exposure, ASTRA still needs:
- Verified reverse-proxy/client-IP behaviour in the actual hosting environment.
- Per-user authentication, authorization and data isolation.
- Rate limiting and abuse controls.
- CSRF review if cookie-based authentication is introduced.
- Upload content validation, concurrency quotas, job cleanup and retention controls.
- Secret rotation and operational audit review.
- A deployment-specific HTTPS, network and CORS test.

No production environment variables were changed and no deployment was initiated.
