from fastapi.testclient import TestClient
from app.main import app
client = TestClient(app)
def test_health():
    r=client.get("/health")
    assert r.status_code==200 and r.json()["status"]=="ok"
def test_homepage():
    r=client.get("/")
    assert r.status_code==200 and "ASTRA AI" in r.text
