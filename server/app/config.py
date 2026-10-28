"""Central settings for the server.

Every value can be overridden with an environment variable or a `.env` file,
so team members can use different machines without editing code.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Folder that holds the project (…/seeing-assistant)
BASE_DIR = Path(__file__).resolve().parents[2]

# Where saved frames (JPEG files) will go. Created automatically.
FRAMES_DIR = Path(os.getenv("FRAMES_DIR", BASE_DIR / "server" / "data" / "frames"))
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

# Address of the live stream the server reads frames from (MediaMTX, RTSP).
STREAM_URL = os.getenv("STREAM_URL", "rtsp://localhost:8554/phone")

# MediaMTX WebRTC endpoint. The server forwards the phone's and the dashboard's
# WebRTC handshake here (see the /api/webrtc routes in main.py).
MEDIAMTX_WEBRTC_URL = os.getenv("MEDIAMTX_WEBRTC_URL", "http://localhost:8889/phone")

# Ground rule from the project: delete old frames. Minutes to keep a frame.
FRAME_RETENTION_MINUTES = int(os.getenv("FRAME_RETENTION_MINUTES", "30"))

# Languages the assistant must support (at least two).
LANGUAGES = os.getenv("LANGUAGES", "en,fr,ar").split(",")
