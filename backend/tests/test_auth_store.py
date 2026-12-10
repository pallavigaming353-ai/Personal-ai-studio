from app import auth_store

def test_password_hash_round_trip():
    encoded=auth_store._password_hash("long-test-password-123")
    assert auth_store._verify_password("long-test-password-123",encoded)
    assert not auth_store._verify_password("wrong-password",encoded)

def test_sessions_are_hashed_revocable_and_csrf_bound(monkeypatch,tmp_path):
    import sqlite3
    monkeypatch.setattr(auth_store,"DB_PATH",tmp_path/"auth.sqlite3")
    with auth_store._db() as db:
        db.execute("CREATE TABLE astra_users(id TEXT PRIMARY KEY,email TEXT,password_hash TEXT,created_at TEXT)")
        db.execute("CREATE TABLE astra_sessions(token_hash TEXT PRIMARY KEY,user_id TEXT,csrf_hash TEXT,created_at TEXT,expires_at TEXT,last_seen_at TEXT,revoked_at TEXT)")
        db.execute("INSERT INTO astra_users VALUES('u1','owner@example.com','unused','now')")
    token,csrf,_=auth_store.create_session("u1")
    session=auth_store.get_session(token)
    assert session and session["user_id"]=="u1"
    assert auth_store.csrf_is_valid(session,csrf)
    assert not auth_store.csrf_is_valid(session,"wrong")
    auth_store.revoke_session(token)
    assert auth_store.get_session(token) is None
