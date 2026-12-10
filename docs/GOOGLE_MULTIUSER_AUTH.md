# ASTRA Google multi-user authentication

This branch introduces a separate Clerk application for ASTRA. It is not shared
with ScamSathi.

## Development authentication

- Provider: Google OAuth through the ASTRA Clerk development instance.
- Email/password sign-in: disabled.
- Email remains a required verified profile attribute for Google-created users.
- The browser obtains a Clerk session token and sends it as a Bearer token.
- The API verifies the token signature against the Clerk JWKS, checks the issuer,
  and maps the verified Clerk subject to an internal ASTRA identity.
- The browser-supplied user ID is never used as an ownership boundary.

The frontend's Clerk publishable key is public configuration. Never place a
Clerk secret key or Google OAuth client secret in browser code or Git.

## Render API environment

Set these on the ASTRA API service:

- `CLERK_PUBLISHABLE_KEY`
- `CLERK_ISSUER`
- `CLERK_JWKS_URL`

These values are configured on the service but have not been deployed from this
branch. The API fails closed when any required Clerk setting is absent or does
not match the publishable key.

Connector credentials also require `ASTRA_CONNECTOR_ENCRYPTION_KEY`, which is stored as a Render secret. `ASTRA_CONNECTOR_ALLOWED_HOSTS` is a comma-separated allowlist of public connector hostnames; it remains empty by default, so no external host is implicitly trusted.

## Data ownership

The first authenticated API request creates or resolves an internal ASTRA
identity and a private default workspace. Conversations, turns, projects,
memories and documentary video jobs are stored in ASTRA's separate PostgreSQL
database with owner predicates and composite foreign-key constraints.

Video output files are written under a directory derived from the internal
owner UUID. Render-job reads, updates, cancellation and downloads are owner
scoped.

The existing local SQLite data is not automatically migrated. It remains
unexposed by this branch; no legacy data is assigned to a new account.

## Modules still fail-closed

The native-monitoring API still relies on a legacy global store and remains
fail-closed with HTTP 503. Connectors (including encrypted credentials and tool
definitions), approval requests, one-time approval tokens, the evidence ledger,
local research, intelligence briefs and documentary video jobs use owner-scoped
PostgreSQL storage. Do not remove the remaining protection
simply to restore the endpoints.

## Tests

Run the backend integration tests against a disposable PostgreSQL database:

```powershell
$env:ASTRA_TEST_DATABASE_URL = "postgresql://..."
python -m pip install -e "backend[dev]"
pytest -q backend/tests/test_memory_tenant_isolation.py
```

The GitHub Actions workflow provisions a disposable PostgreSQL 17 service for
these tests.

## Production prerequisites

The development Clerk instance uses Clerk's shared Google OAuth credentials.
Before production, create a production Clerk instance, configure a domain owned
by the project, add the production frontend/API origins, and provide the
project's own Google OAuth client ID and client secret through Clerk's secure
dashboard configuration. Do not enable production sign-in until end-to-end
Google sign-in, cross-tenant API tests and the remaining module isolation work
have passed.


## Native diagnostics administrator policy

The native monitor and smoke-test endpoints are authenticated and separately
restricted by `ASTRA_ADMIN_CLERK_USER_IDS`. Set this Render environment variable
to a comma-separated allowlist of exact Clerk user IDs (the stable `user_...`
identifiers), not email addresses. If it is unset or empty, all accounts receive
HTTP 403. Regular users cannot inspect runtime telemetry or trigger native
inference diagnostics. Do not add an email supplied by the browser to this list;
obtain the Clerk user ID from the trusted Clerk dashboard.
