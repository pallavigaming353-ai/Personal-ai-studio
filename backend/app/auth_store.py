"""Single-owner ASTRA authentication with opaque, revocable server-side sessions."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .config import get_settings

SESSION_TTL_HOURS = 24 * 7
DB_PATH = Path(get_settings().workspace_dir).resolve() / "astra_auth.sqlite3"


class _PostgresAdapter:
    """Small DB-API compatibility layer for the SQLite-style queries below."""
    def __init__(self, connection):
        self.connection = connection

    def execute(self, sql, params=()):
        return self.connection.execute(sql.replace("?", "%s"), params)

    def executescript(self, script):
        for statement in script.split(";"):
            if statement.strip():
                self.connection.execute(statement)


def _now():
    return datetime.now(timezone.utc)


@contextmanager
def _db():
    settings = get_settings()
    if settings.database_url:
        import psycopg
        from psycopg.rows import dict_row

        connection = psycopg.connect(
            settings.database_url,
            row_factory=dict_row,
            connect_timeout=10,
        )
        try:
            with connection:
                yield _PostgresAdapter(connection)
        finally:
            connection.close()
    else:
        db_path = DB_PATH
        db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(db_path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=15000")
        try:
            with connection:
                yield connection
        finally:
            connection.close()


def _password_hash(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return "scrypt$16384$8$1$" + salt.hex() + "$" + digest.hex()


def _verify_password(password, encoded):
    try:
        algorithm, n, r, p, salt_hex, expected_hex = encoded.split("$")
        if algorithm != "scrypt":
            return False
        actual = hashlib.scrypt(
            password.encode(),
            salt=bytes.fromhex(salt_hex),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=32,
        )
        return hmac.compare_digest(actual.hex(), expected_hex)
    except (ValueError, TypeError):
        return False


def initialize_auth_store():
    with _db() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS astra_users(
            id TEXT PRIMARY KEY,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS astra_sessions(
            token_hash TEXT PRIMARY KEY,
            user_id TEXT NOT NULL REFERENCES astra_users(id) ON DELETE CASCADE,
            csrf_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            last_seen_at TEXT NOT NULL,
            revoked_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_astra_sessions_user
            ON astra_sessions(user_id, expires_at);
        """)
        settings = get_settings()
        email = settings.astra_admin_email.strip().lower()
        password = settings.astra_admin_password
        if email and password:
            if len(password) < 14:
                raise RuntimeError("ASTRA_ADMIN_PASSWORD must be at least 14 characters.")
            if "@" not in email or len(email) > 320:
                raise RuntimeError("ASTRA_ADMIN_EMAIL must be a valid email address.")
            if not db.execute("SELECT id FROM astra_users LIMIT 1").fetchone():
                import uuid
                db.execute(
                    "INSERT INTO astra_users(id,email,password_hash,created_at) VALUES(?,?,?,?)",
                    (str(uuid.uuid4()), email, _password_hash(password), _now().isoformat()),
                )


def auth_is_configured():
    settings = get_settings()
    return bool(settings.astra_admin_email.strip() and settings.astra_admin_password)


def authenticate(email, password):
    with _db() as db:
        row = db.execute(
            "SELECT * FROM astra_users WHERE LOWER(email)=LOWER(?)",
            (email.strip(),),
        ).fetchone()
    if not row or not _verify_password(password, row["password_hash"]):
        return None
    return {"id": row["id"], "email": row["email"]}


def create_session(user_id):
    token = secrets.token_urlsafe(48)
    csrf = secrets.token_urlsafe(32)
    now = _now()
    expires = now + timedelta(hours=SESSION_TTL_HOURS)
    with _db() as db:
        db.execute(
            "INSERT INTO astra_sessions(token_hash,user_id,csrf_hash,created_at,expires_at,last_seen_at) VALUES(?,?,?,?,?,?)",
            (
                hashlib.sha256(token.encode()).hexdigest(),
                user_id,
                hashlib.sha256(csrf.encode()).hexdigest(),
                now.isoformat(),
                expires.isoformat(),
                now.isoformat(),
            ),
        )
    return token, csrf, expires.isoformat()


def get_session(token):
    if not token or len(token) > 256:
        return None
    digest = hashlib.sha256(token.encode()).hexdigest()
    now = _now().isoformat()
    with _db() as db:
        row = db.execute(
            """SELECT s.token_hash,s.csrf_hash,s.expires_at,
                      u.id AS user_id,u.email
               FROM astra_sessions s
               JOIN astra_users u ON u.id=s.user_id
               WHERE s.token_hash=? AND s.revoked_at IS NULL AND s.expires_at>?""",
            (digest, now),
        ).fetchone()
        if not row:
            return None
        db.execute(
            "UPDATE astra_sessions SET last_seen_at=? WHERE token_hash=?",
            (now, digest),
        )
    return dict(row)


def csrf_is_valid(session, csrf_token):
    if not csrf_token or len(csrf_token) > 256:
        return False
    return hmac.compare_digest(
        hashlib.sha256(csrf_token.encode()).hexdigest(),
        session["csrf_hash"],
    )


def revoke_session(token):
    if not token:
        return
    with _db() as db:
        db.execute(
            "UPDATE astra_sessions SET revoked_at=? WHERE token_hash=? AND revoked_at IS NULL",
            (_now().isoformat(), hashlib.sha256(token.encode()).hexdigest()),
        )
