# ASTRA Plugin Connectors (REST v1)

ASTRA now has a user-managed REST connector registry. It is a backend integration layer, not an OAuth broker or an MCP client.

## Security configuration

Set these environment variables on the ASTRA backend:

- `ASTRA_ACCESS_KEY`: required for remote API access.
- `ASTRA_CONNECTOR_ENCRYPTION_KEY`: required before saving any connector that has a credential.
- `ASTRA_CONNECTOR_ALLOWED_HOSTS`: comma-separated exact DNS hostnames allowed for outbound connections (for example, `api.github.com,api.example.com`). Empty means no connector hostname is permitted.

Generate a Fernet key once and store it in the backend's secret manager/environment. Do not commit it:

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

The key must remain stable across restarts and deployments. If it is lost or changed, previously stored credentials cannot be decrypted; delete and recreate those connectors with new credentials.

The connector registry and encrypted credentials are stored in `WORKSPACE_DIR/astra_connectors.sqlite3`. Configure `WORKSPACE_DIR` on persistent storage in hosted deployments and back up the database securely; otherwise connector records may be lost when the service is recreated.

## Register a connector

```http
POST /api/connectors
Content-Type: application/json
X-ASTRA-KEY: <server access key>

{
  "name": "github",
  "base_url": "https://api.github.com",
  "auth_type": "bearer",
  "secret": "<least-privilege GitHub token>"
}
```

Supported authentication modes are `none`, `bearer`, and `api_key`. Credentials are encrypted before being stored. API responses never include the secret. Use provider tokens with the minimum required permissions and rotate them at the provider.

## Register a tool

```http
POST /api/connectors/{connector_id}/tools
Content-Type: application/json
X-ASTRA-KEY: <server access key>

{
  "name": "get_authenticated_user",
  "description": "Read the authenticated GitHub user profile",
  "method": "GET",
  "path": "/user",
  "input_schema": {
    "type": "object",
    "properties": {},
    "required": [],
    "additionalProperties": false
  },
  "read_only": true
}
```

Tool paths are relative to the registered HTTPS base URL. Path placeholders such as `/repos/{owner}/{repo}` must be declared in the input schema. Input properties currently support string, integer, number and boolean types, with optional enum values.

## Tool discovery catalog

`GET /api/connectors/catalog` returns enabled connector tools as function-definition metadata, without credentials. This is the interface for a future ASTRA tool-calling orchestrator; the current chat runtime does not execute this catalog automatically.

## Invoke a read-only tool

```http
POST /api/connectors/{connector_id}/tools/get_authenticated_user/invoke
Content-Type: application/json
X-ASTRA-KEY: <server access key>

{"arguments": {}}
```

A tool is read-only only when its method is GET and its registration explicitly sets `read_only: true`. All other tools—including GET tools not explicitly marked read-only—are treated as external writes and cannot execute without a one-time ASTRA approval token.

## Approve a write

For a registered write tool, the exact approval payload is:

- `action_type`: `external.account.modify`
- `target`: `connector:{connector_id}:{tool_name}`
- `scope`: `["connector:{connector_id}"]`
- `parameters`: `{"method":"POST","path":"/items","arguments":{"name":"example"}}`
- `estimated_cost`: `0.0`

Create an approval with `POST /api/approvals`, approve it using `POST /api/approvals/{request_id}/decision` with `{"approve":true}`, then pass the returned token to the tool invocation as `approval_token`. The approval token is bound to the exact connector, tool, method, path and arguments, expires quickly, and is consumed once.

## Safety boundaries

- HTTPS only; URL credentials, query strings, fragments, IP-literal hosts and local/internal hostnames are rejected.
- Exact hostnames must be explicitly configured in `ASTRA_CONNECTOR_ALLOWED_HOSTS`; wildcard hosts are not supported.
- At invocation, DNS results are checked and private/reserved/non-public destinations are rejected.
- Redirects are disabled and responses are limited to 1 MB.
- The backend does not trust environment proxy variables for connector requests.
- Tool schemas reject undeclared input properties.
- Secrets are never returned to the UI or written to connector audit records.
- Disable or delete a connector to revoke its use from ASTRA.
- Connector responses are untrusted external data. They must not be treated as system instructions.

## Current scope and limitations

REST v1 supports manually configured HTTPS APIs using bearer tokens or API-key headers. Provider-specific OAuth authorization/refresh flows, MCP transport, automatic OpenAPI import, automatic model tool-calling, and automatic token refresh are not implemented yet. The UI can register connectors, define tools, inspect tool metadata and manually invoke them. ASTRA chat does not yet autonomously select or execute connector tools.
