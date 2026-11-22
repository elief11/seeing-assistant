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

# --- Frame selection (Step 3) ---------------------------------------------------
# How many frames per second the selector looks at. The phone sends 15; checking
# 3 is enough to never miss a scene and leaves CPU for OCR and AI later.
PROCESS_FPS = float(os.getenv("PROCESS_FPS", "3"))
# 1. Sharp: minimum variance of the Laplacian (measured on a 640-px-wide copy).
#    Measured with the phone: still = 100-165, shaking = about 50-90 -> cutoff 90.
SHARPNESS_MIN = float(os.getenv("SHARPNESS_MIN", "90"))
# 2. New: minimum number of different bits (out of 64) between the frame's
#    fingerprint and the last saved frame's fingerprint.
NOVELTY_MIN_BITS = int(os.getenv("NOVELTY_MIN_BITS", "10"))
# 3. Informative: not too dark/bright, enough contrast, enough edges.
BRIGHTNESS_MIN = float(os.getenv("BRIGHTNESS_MIN", "25"))
BRIGHTNESS_MAX = float(os.getenv("BRIGHTNESS_MAX", "235"))
CONTRAST_MIN = float(os.getenv("CONTRAST_MIN", "20"))
# 1 % edges: low on purpose, a closed door on a plain wall has few edges but matters.
EDGE_DENSITY_MIN = float(os.getenv("EDGE_DENSITY_MIN", "0.01"))

# --- Image enhancement (Step 4, bonus) ---------------------------------------------
# Turn off (ENHANCE=0) to compare results with and without enhancement.
ENHANCE = os.getenv("ENHANCE", "1") == "1"
# Frames darker than this mean grey level get brightened (gamma + CLAHE) before the checks.
DARK_LEVEL = float(os.getenv("DARK_LEVEL", "90"))
# Kept frames softer than this sharpness get an unsharp mask (helps OCR in Step 5).
SHARPEN_BELOW = float(os.getenv("SHARPEN_BELOW", "150"))
SHARPEN_AMOUNT = float(os.getenv("SHARPEN_AMOUNT", "0.6"))

# --- Text and object recognition (Step 5) -------------------------------------------
# EasyOCR language groups: languages in one group must share a script.
# "en,fr|ar,en" = one reader for Latin script, one for Arabic.
OCR_LANGUAGE_GROUPS = [g.split(",") for g in os.getenv("OCR_LANGUAGE_GROUPS", "en,fr|ar,en").split("|")]
OCR_MIN_CONFIDENCE = float(os.getenv("OCR_MIN_CONFIDENCE", "0.4"))
# Size (longest side, pixels) of the image given to the text detector. EasyOCR's default
# is 2560, made for scanned documents; camera frames are at most 1280.
OCR_CANVAS_SIZE = int(os.getenv("OCR_CANVAS_SIZE", "960"))  # measured: 2x faster than 1280, same text read
# Read at most this many text boxes per frame, biggest first (signs and labels matter most).
OCR_MAX_BOXES = int(os.getenv("OCR_MAX_BOXES", "10"))
# Ask the Arabic reader only about boxes the Latin reader read with less confidence than this.
OCR_RETRY_BELOW = float(os.getenv("OCR_RETRY_BELOW", "0.7"))
# YOLO11 nano: the smallest, fastest version (runs on a laptop CPU). Downloaded on first use.
YOLO_MODEL = os.getenv("YOLO_MODEL", "yolo11n.pt")
YOLO_MIN_CONFIDENCE = float(os.getenv("YOLO_MIN_CONFIDENCE", "0.35"))

# --- Multimedia database (Step 6) ---------------------------------------------------
DB_PATH = Path(os.getenv("DB_PATH", BASE_DIR / "server" / "data" / "media.db"))
# Size in bytes of the MobileCLIP2-S0 weights file, to know when the download is complete.
CLIP_WEIGHTS_SIZE = 299663092
# A frame only counts as a "meaning" match above this cosine similarity (CLIP scores
# for related image/text pairs are typically 0.2-0.35; unrelated ones are lower).
MEANING_MIN_SIMILARITY = float(os.getenv("MEANING_MIN_SIMILARITY", "0.2"))

# --- Question answering (Step 7) ----------------------------------------------------
# Your key goes in the .env file only (never in the code, never in Git).
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
# Tried in this order; the next one is used if a model is overloaded, out of quota or retired.
# (gemini-2.5-flash, the first choice, was already closed to new accounts on 2026-11-22.)
# Measured on the free tier, 1 image, 3 rounds: 3.1-flash-lite median 2.7 s (3/3 answered),
# 3.5-flash-lite 4.6 s (2/3), 3.5-flash 16.9 s (2/3).
GEMINI_MODELS = os.getenv("GEMINI_MODELS", "gemini-3.1-flash-lite,gemini-3.5-flash-lite,gemini-3.5-flash").split(",")
ASK_MODEL_TIMEOUT_SECONDS = float(os.getenv("ASK_MODEL_TIMEOUT_SECONDS", "25"))  # per model
# Each image adds a lot of waiting (measured: 3 images ~25 s, 1 image ~5 s on the free tier).
ASK_MAX_IMAGES = int(os.getenv("ASK_MAX_IMAGES", "3"))        # frames sent with a question
ASK_IMAGE_SIZE = int(os.getenv("ASK_IMAGE_SIZE", "512"))      # longest side in pixels (upload size)
ASK_RECENT_SECONDS = float(os.getenv("ASK_RECENT_SECONDS", "60"))  # "just passed" = the last minute
ASK_RECENT_FRAMES = int(os.getenv("ASK_RECENT_FRAMES", "3"))
ASK_TIMEOUT_SECONDS = float(os.getenv("ASK_TIMEOUT_SECONDS", "45"))  # whole question, all models together

# --- Warnings without being asked (Step 9, bonus) -----------------------------------
WARN_ENABLED = os.getenv("WARN_ENABLED", "1") == "1"
WARN_INTERVAL_SECONDS = float(os.getenv("WARN_INTERVAL_SECONDS", "1.0"))   # one check per second
WARN_COOLDOWN_SECONDS = float(os.getenv("WARN_COOLDOWN_SECONDS", "15"))    # don't repeat a warning sooner
WARN_MIN_AREA = float(os.getenv("WARN_MIN_AREA", "0.15"))                  # obstacle box >= 15 % of the frame = close
WARN_DOOR_MIN_PROBABILITY = float(os.getenv("WARN_DOOR_MIN_PROBABILITY", "0.5"))

# Languages the assistant must support (at least two).
LANGUAGES = os.getenv("LANGUAGES", "en,fr,ar").split(",")
