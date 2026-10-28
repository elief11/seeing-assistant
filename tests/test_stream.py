from fastapi.testclient import TestClient

from server.app import config
from server.app.main import app

client = TestClient(app)


def test_health_reports_stream_status():
    stream = client.get("/api/health").json()["stream"]
    assert set(stream) >= {"connected", "fps", "width", "height"}


def test_snapshot_is_404_before_any_frame():
    assert client.get("/api/stream/snapshot.jpg").status_code == 404


def test_webrtc_publish_reports_missing_mediamtx(monkeypatch):
    # Point at a port where nothing listens: the server must answer 502, not crash.
    monkeypatch.setattr(config, "MEDIAMTX_WEBRTC_URL", "http://127.0.0.1:1/phone")
    r = client.post("/api/webrtc/publish", content=b"v=0", headers={"Content-Type": "application/sdp"})
    assert r.status_code == 502


def test_mobile_page_is_served():
    r = client.get("/mobile/")
    assert r.status_code == 200
    assert "Start camera" in r.text
