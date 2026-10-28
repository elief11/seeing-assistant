from fastapi.testclient import TestClient

from server.app.main import app

client = TestClient(app)


def test_health_returns_ok():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert len(body["languages"]) >= 2  # project requires at least two languages


def test_dashboard_is_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "Seeing Assistant" in r.text
