# ASTRA authentication setup

ASTRA has its own login system. It is not connected to ScamSathi or the separate Emergent project.

## Required backend environment

Set these as secrets on the ASTRA API service:

- `ASTRA_ADMIN_EMAIL`: the owner login email.
- `ASTRA_ADMIN_PASSWORD`: a unique password of at least 14 characters.

Do not put these values in the repository, browser storage, a public build, or a frontend environment variable. Public signup is disabled.

On first boot, ASTRA creates one owner account and stores a scrypt password hash, not the plaintext password. Set `DATABASE_URL` to the dedicated PostgreSQL database for persistent cloud sessions. If `DATABASE_URL` is blank, local development falls back to `astra_auth.sqlite3` under `WORKSPACE_DIR`. The first owner is created only when the auth database has no users; changing the environment values later does not reset the existing account.

## Session and API rules

- Successful login creates a cryptographically random opaque session token; only its SHA-256 digest is stored server-side.
- The session cookie is HttpOnly, SameSite=Lax, scoped to Path=/, and Secure when served over HTTPS.
- A separate CSRF cookie is paired with the `X-ASTRA-CSRF` request header for POST/PATCH/DELETE requests.
- Sessions expire after seven days. Logout revokes the server-side session and clears both cookies.
- Every `/api/*` endpoint except `/api/auth/login`, `/api/auth/me`, and `/api/auth/logout` requires an authenticated session when bootstrap credentials are configured.
- `/health` remains public. When bootstrap credentials are missing, remote API requests fail closed with HTTP 503. Local loopback development remains available for existing local tests.
- CORS must list the exact frontend origin in `CORS_ALLOWED_ORIGINS`; credentials are enabled only for those origins.

## First-run checklist

1. Set the two owner secrets on the backend service.
2. Confirm `DATABASE_URL` points to the dedicated ASTRA PostgreSQL database (or use persistent storage for local SQLite).
3. Set `CORS_ALLOWED_ORIGINS` to the exact HTTPS origin serving the ASTRA browser UI.
4. Deploy the backend and open the ASTRA UI over HTTPS.
5. Sign in with the owner email and password.
6. Confirm `/api/auth/me` returns `authenticated: true`, then verify model listing and a short chat request.
7. Confirm signing out makes protected API calls return HTTP 401.

There is no public account creation or self-service password reset in this initial single-owner release. If the owner password is lost, use a controlled admin recovery procedure rather than enabling public signup.
