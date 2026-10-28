"""Entry point of the server.

Run it from the `seeing-assistant` folder with:
    uvicorn server.app.main:app --reload --host 0.0.0.0 --port 8000
"""
import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import config

app = FastAPI(title="Seeing Assistant", version="0.1.0")

# Allow the dashboard and the phone app (other origins) to call this API.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

STARTED_AT = time.time()


@app.get("/api/health")
def health():
    """Tiny endpoint to check the server is alive. The dashboard polls it."""
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - STARTED_AT, 1),
        "stream_url": config.STREAM_URL,
        "languages": config.LANGUAGES,
        "frames_stored": len(list(config.FRAMES_DIR.glob("*.jpg"))),
    }


# Serve the web dashboard at http://localhost:8000/
app.mount("/", StaticFiles(directory=config.BASE_DIR / "dashboard", html=True), name="dashboard")
