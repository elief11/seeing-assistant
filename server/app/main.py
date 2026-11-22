"""Entry point of the server.

Run it from the `seeing-assistant` folder with HTTPS (needed for the phone camera):
    uvicorn server.app.main:app --host 0.0.0.0 --port 8000 --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem
"""
import json
import mimetypes
import socket
import time
from contextlib import asynccontextmanager

import cv2
import httpx
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel

from . import config
from .alerts import WarningWatcher
from .analyzer import AnalysisWorker
from .assistant import GeminiClient, answer_question
from .database import MediaDB
from .embedder import Embedder
from .recorder import Recorder
from .search import search
from .stream import StreamReader

mimetypes.add_type("application/manifest+json", ".webmanifest")  # phone app manifest (Step 8)

STARTED_AT = time.time()
db = MediaDB(config.DB_PATH)
embedder = Embedder()
llm = GeminiClient()


# How a frame flows into the database (Step 6):
#   recorder saves it      -> frame_saved     -> row in `frames`, queued for analysis
#   analysis reads it      -> frame_analysed  -> rows in `texts`, `objects`, `embeddings`
#   30-minute cleanup      -> db.delete_frame -> all its rows removed
def frame_saved(name):
    db.add_frame(name, json.loads((config.FRAMES_DIR / f"{name}.json").read_text()))
    analysis.submit(name)


def frame_analysed(name, result, image):
    db.add_analysis(name, result)
    if embedder.available():
        db.add_embedding(name, embedder.MODEL_ID, embedder.image(image))


def embed_missing_frames():
    """When idle: give an embedding to frames saved before the CLIP model was downloaded
    (or whose vector came from an older model version)."""
    if not embedder.available():
        return
    for name in db.frames_without_embedding(limit=5, model=embedder.MODEL_ID):
        image = cv2.imread(str(config.FRAMES_DIR / f"{name}.jpg"))
        if image is not None:
            db.add_embedding(name, embedder.MODEL_ID, embedder.image(image))


stream = StreamReader(config.STREAM_URL)
analysis = AnalysisWorker(config.FRAMES_DIR, on_analysed=frame_analysed, idle_task=embed_missing_frames)
recorder = Recorder(stream, config.FRAMES_DIR, config.FRAME_RETENTION_MINUTES, config.PROCESS_FPS,
                    enhance=config.ENHANCE, on_saved=frame_saved, on_deleted=db.delete_frame)
watcher = WarningWatcher(stream, embedder=embedder)


def _wifi_ip():
    """The laptop's address on the Wi-Fi, which the phone uses to reach us."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))  # no data is sent; this just picks the right network card
            return s.getsockname()[0]
    except OSError:
        return "<laptop-ip>"


@asynccontextmanager
async def lifespan(app):
    db.sync_with_folder(config.FRAMES_DIR)  # frames saved before the database existed, or files deleted by hand
    db.drop_embeddings_except(embedder.MODEL_ID)  # vectors from an older model version get recomputed
    stream.start()   # start reading the phone's video in the background
    recorder.start()  # start picking and saving the good frames
    analysis.start()  # start reading text and finding objects in saved frames
    if config.WARN_ENABLED:
        watcher.start()  # warnings without being asked (closed door, close obstacle)
    # Uvicorn prints "https://0.0.0.0:8000", which a browser can't open. Print the real links.
    print("\n" + "=" * 60)
    print("  Laptop dashboard : https://localhost:8000")
    print(f"  Phone            : https://{_wifi_ip()}:8000/mobile/")
    print("=" * 60 + "\n", flush=True)
    yield
    watcher.stop()
    analysis.stop()
    recorder.stop()
    stream.stop()


app = FastAPI(title="Seeing Assistant", version="0.2.0", lifespan=lifespan)

# Allow the dashboard and the phone app (other origins) to call this API.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health():
    """Tiny endpoint to check the server is alive. The dashboard polls it."""
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - STARTED_AT, 1),
        "stream_url": config.STREAM_URL,
        "stream": stream.status(),
        "selector": recorder.status(),
        "analysis": analysis.status(),
        "database": {**db.stats(), "meaning_search": embedder.available(),
                     "meaning_model_percent": embedder.download_percent()},
        "assistant": {"model": llm.model, "api_key_set": llm.available()},
        "warnings": watcher.status(),
        "cutoffs": {
            "brightness": [config.BRIGHTNESS_MIN, config.BRIGHTNESS_MAX],
            "sharpness": config.SHARPNESS_MIN,
            "contrast": config.CONTRAST_MIN,
            "edge_density": config.EDGE_DENSITY_MIN,
            "novelty_bits": config.NOVELTY_MIN_BITS,
        },
        "languages": config.LANGUAGES,
        "frames_stored": len(list(config.FRAMES_DIR.glob("*.json"))),  # one .json per saved frame
    }


@app.get("/api/stream/snapshot.jpg")
def snapshot():
    """The newest frame the server received, as a JPEG. Proves Python sees the video."""
    frame, _ = stream.latest()
    if frame is None:
        return Response(status_code=404, content="No frame received yet")
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return Response(content=jpg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/frames")
def recent_frames(limit: int = 12, minutes: float | None = None, has_text: bool = False, label: str | None = None):
    """The newest saved frames, from the database (search by time).

    Examples: /api/frames?minutes=1&has_text=true   frames with text from the last minute
              /api/frames?label=chair               the latest frames with a chair
    """
    since = time.time() - minutes * 60 if minutes else None
    return db.recent(limit, since=since, has_text=has_text, label=label)


@app.get("/api/search")
def search_frames(q: str, minutes: float | None = None, limit: int = 10):
    """Search by text read, object found and meaning, e.g. /api/search?q=pharmacy&minutes=5."""
    return search(db, q, embedder=embedder, minutes=minutes, limit=limit)


class Question(BaseModel):
    question: str
    language: str = "en"   # "en", "fr" or "ar"


@app.post("/api/ask")
def ask(q: Question):
    """The phone sends the spoken question (as text); the answer comes back to be read aloud."""
    return answer_question(db, q.question.strip(), q.language, stream=stream, embedder=embedder, llm=llm)


@app.get("/api/warnings")
def new_warnings(after: int = 0):
    """Warnings with an id greater than `after` (the phone asks every 1.5 s and speaks new ones)."""
    return watcher.recent(after)


@app.get("/api/questions")
def past_questions(limit: int = 20):
    """Past questions and answers, newest first (dashboard history)."""
    return db.recent_questions(limit)


# --- WebRTC signaling -------------------------------------------------------------
# To start a WebRTC connection, the browser sends an "offer" (SDP text describing its
# video) and gets back an "answer". WHIP is the standard for doing this to publish
# video, WHEP to watch it. We forward both to MediaMTX, so the browser only ever
# talks to this HTTPS server (no second certificate, no cross-origin problems).

async def _forward_sdp(request: Request, endpoint: str):
    offer = await request.body()
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.post(
                f"{config.MEDIAMTX_WEBRTC_URL}/{endpoint}",
                content=offer,
                headers={"Content-Type": "application/sdp"},
            )
    except httpx.HTTPError:
        return Response(status_code=502, content="MediaMTX is not running")
    return Response(content=r.content, status_code=r.status_code, media_type="application/sdp")


@app.post("/api/webrtc/publish")
async def webrtc_publish(request: Request):
    """Phone -> MediaMTX (WHIP)."""
    return await _forward_sdp(request, "whip")


@app.post("/api/webrtc/watch")
async def webrtc_watch(request: Request):
    """MediaMTX -> dashboard (WHEP)."""
    return await _forward_sdp(request, "whep")


# Phone page at https://<laptop-ip>:8000/mobile/ and dashboard at https://localhost:8000/
app.mount("/frames", StaticFiles(directory=config.FRAMES_DIR), name="frames")
app.mount("/mobile", StaticFiles(directory=config.BASE_DIR / "mobile", html=True), name="mobile")
app.mount("/", StaticFiles(directory=config.BASE_DIR / "dashboard", html=True), name="dashboard")
