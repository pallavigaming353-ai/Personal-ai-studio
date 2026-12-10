"""Clerk JWT verification and stable ASTRA identity mapping.

The browser authenticates with Clerk. ASTRA never trusts a user ID supplied by
the browser; it derives the identity from a verified Clerk session JWT.
"""
from __future__ import annotations

from functools import lru_cache
import base64
from typing import Any
from uuid import uuid4

import jwt
import psycopg
from jwt import PyJWKClient
from psycopg.rows import dict_row

from .config import get_settings


class ClerkAuthenticationError(ValueError):
    """Raised when a Clerk session token cannot be verified."""


@lru_cache(maxsize=4)
def _jwks_client(url: str) -> PyJWKClient:
    return PyJWKClient(url, cache_jwk_set=True, lifespan=300, timeout=5)


def verify_clerk_token(token: str) -> dict[str, Any]:
    settings = get_settings()
    issuer = settings.clerk_issuer.rstrip("/")
    jwks_url = settings.clerk_jwks_url.strip()
    publishable_key = settings.clerk_publishable_key.strip()
    if not issuer or not jwks_url or not publishable_key:
        raise ClerkAuthenticationError("Google sign-in is not configured on ASTRA.")
    try:
        encoded_domain = publishable_key.split("_", 2)[2]
        padded_domain = encoded_domain + ("=" * (-len(encoded_domain) % 4))
        publishable_domain = base64.b64decode(padded_domain).decode("utf-8").rstrip("$")
    except Exception as exc:
        raise ClerkAuthenticationError("ASTRA Clerk application configuration is invalid.") from exc
    if issuer != "https://" + publishable_domain or jwks_url != issuer + "/.well-known/jwks.json":
        raise ClerkAuthenticationError("ASTRA Clerk application configuration does not match.")
    if not token or len(token) > 16_384:
        raise ClerkAuthenticationError("Missing or invalid session token.")
    try:
        signing_key = _jwks_client(jwks_url).get_signing_key_from_jwt(token)
        options = {"require": ["exp", "iat", "sub", "iss"]}
        decode_args: dict[str, Any] = {
            "key": signing_key.key,
            "algorithms": ["RS256"],
            "issuer": issuer,
            "options": options,
            "leeway": 30,
        }
        if settings.clerk_jwt_audience:
            decode_args["audience"] = settings.clerk_jwt_audience
        else:
            decode_args["options"]["verify_aud"] = False
        claims = jwt.decode(token, **decode_args)
    except Exception as exc:
        # Keep cryptographic/network details out of client responses.
        raise ClerkAuthenticationError("Clerk session token could not be verified.") from exc
    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject.startswith("user_"):
        raise ClerkAuthenticationError("The session does not identify a valid Clerk user.")
    return claims


def resolve_astra_identity(claims: dict[str, Any]) -> dict[str, str | None]:
    """Map a verified Clerk subject to a stable internal ASTRA owner ID."""
    settings = get_settings()
    if not settings.database_url:
        raise ClerkAuthenticationError("ASTRA account storage is unavailable.")
    clerk_user_id = str(claims["sub"])
    email = claims.get("email")
    if not isinstance(email, str) or not email.strip():
        email = None
    else:
        email = email.strip().lower()[:320]

    try:
        with psycopg.connect(settings.database_url, row_factory=dict_row, connect_timeout=8) as db:
            row = db.execute(
                """
                INSERT INTO astra_identities (id, clerk_user_id, email)
                VALUES (%s, %s, %s)
                ON CONFLICT (clerk_user_id) DO UPDATE
                SET email = COALESCE(EXCLUDED.email, astra_identities.email),
                    last_login_at = NOW()
                RETURNING id, clerk_user_id, email
                """,
                (str(uuid4()), clerk_user_id, email),
            ).fetchone()
            db.execute(
                """
                INSERT INTO astra_workspaces (id, owner_id, name)
                VALUES (%s, %s, 'Personal workspace')
                ON CONFLICT (owner_id, name) DO NOTHING
                """,
                (str(uuid4()), str(row["id"])),
            )
        return {
            "id": str(row["id"]),
            "clerk_user_id": row["clerk_user_id"],
            "email": row["email"],
        }
    except Exception as exc:
        raise ClerkAuthenticationError("ASTRA could not load the signed-in account.") from exc
