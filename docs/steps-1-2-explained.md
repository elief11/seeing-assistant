# Steps 1 and 2 – Explained (what, how, and why this tool)

This document explains everything built so far: the server skeleton (Step 1) and the live
video stream from the phone (Step 2). For each tool, it says **why it was chosen over the
alternatives**. Use it to prepare the presentation and the questions after the demo.

---

## The big picture

The final system has four parts:

| Part | Job | Status |
|---|---|---|
| Phone (mobile web app) | Films the scene, later listens and speaks | ✅ films (Step 2) |
| Server (Python on the laptop) | The "brain": receives video, processes frames, answers | ✅ receives video |
| Multimedia database | Remembers frames with text, objects and time | Step 6 |
| Web dashboard | Shows live video, status, timeline, Q&A history | ✅ live video + status |

---

# Step 1 – The server skeleton

### What was built

| File | Role |
|---|---|
| `server/app/main.py` | The web server: API routes, and it also serves the web pages |
| `server/app/config.py` | All settings in one place (stream address, languages, frame retention) |
| `dashboard/index.html` | Control-room page: asks the server "are you alive?" every 2 seconds |
| `tests/` | Automatic checks that the server answers correctly |
| `README.md`, `.gitignore`, `requirements.txt` | Project description, files Git must ignore, list of libraries |

### Tools and why

#### Python (programming language)
**Why:** every AI and image library we need is Python-first: OpenCV (image processing),
EasyOCR (reading text), YOLO (objects), Whisper (speech-to-text), PyTorch (AI models).

| Alternative | Why not |
|---|---|
| Java | Few AI/vision libraries; much more code for the same thing |
| Node.js (JavaScript) | Good for web servers, weak for AI and image processing |
| C++ | Very fast, but slow to write and debug: too risky for a solo project |

#### FastAPI (web framework)
**Why:**
- **Asynchronous:** it can serve the phone, the dashboard and the video handshake at the same time without blocking.
- **Automatic API documentation** at `/docs`: useful for testing and for the presentation.
- Very little code: one function = one route.

| Alternative | Why not |
|---|---|
| Flask | Simpler but not asynchronous by default, no automatic docs |
| Django | Very large (admin panel, templates, ORM): too much for an API |

#### Uvicorn (server program that runs FastAPI)
**Why:** FastAPI is only the code. Uvicorn is the program that listens on a port (8000) and
passes requests to it. It runs on Windows and supports HTTPS with two options
(`--ssl-keyfile`, `--ssl-certfile`).

Alternative: Gunicorn only runs on Linux/macOS.

#### Virtual environment (`.venv`)
**Why:** it gives this project its own private copy of Python libraries, so installing a library
for this project can't break another one, and `requirements.txt` lists exactly what is needed.

Alternative: Conda works too, but it's a much bigger install and we don't need it.

#### `config.py` + `.env` (python-dotenv)
**Why:** settings (like the stream address) are read from a `.env` file instead of being
written inside the code, so they can change without touching the code.
`FRAME_RETENTION_MINUTES` is there for the ground rule "delete old frames".

#### Plain HTML + JavaScript for the dashboard
**Why:** no build tools, no extra installation; the server serves the file directly.

Alternative: React or Vue need Node.js and a build step. We can switch later if the dashboard grows.

#### pytest (tests)
**Why:** the standard Python test tool. A test is a simple function with `assert`.
The tests also feed the "test results" deliverable.

#### Git
**Why:** required deliverable ("code in a Git repository with a README"). It also gives
history (go back if something breaks), backup (with GitHub), and proof of step-by-step work.

---

# Step 2 – Live streaming from the phone

### The path of the video

```
 PHONE                       LAPTOP
 ─────                       ──────
 Camera                                                   
   │  (1) phone opens https://<laptop-ip>:8000/mobile/  ──► our server (FastAPI) sends the page
   │  (2) tap "Start camera" → browser asks for camera permission
   │  (3) browser prepares a WebRTC "offer"
   │  (4) offer ──► /api/webrtc/publish ──► FastAPI forwards ──► MediaMTX
   │      answer ◄───────────────────────── FastAPI forwards ◄── MediaMTX
   │  (5) the video itself flows ════ UDP port 8189 ════► MediaMTX
                                                            │
                                    (6) MediaMTX re-serves it as RTSP (port 8554)
                                                            │
                                    (7) Python thread (OpenCV) reads frames ──► "latest frame"
                                                            │
                                    (8) Dashboard: watches the live video (WebRTC, /api/webrtc/watch)
                                        and shows the frame Python sees (/api/stream/snapshot.jpg)
```

### Step by step

1. **The phone opens our page.** FastAPI serves `mobile/index.html` at `/mobile/`.
2. **Camera permission.** The page calls `getUserMedia`: rear camera, 1280×720, 15 frames per second.
   Browsers only allow this on **HTTPS** pages, which is why we made a certificate.
3. **WebRTC offer.** The browser creates a connection (`RTCPeerConnection`) and writes an
   "offer": a text (SDP) that says "I want to send H.264 video, here are my network addresses".
4. **The handshake (signaling).** The phone sends the offer to **our** server
   (`/api/webrtc/publish`). Our server forwards it to MediaMTX using the **WHIP** standard and
   returns MediaMTX's "answer". Now both sides know how to reach each other.
5. **The video flows** directly from the phone to MediaMTX over UDP port 8189.
6. **MediaMTX converts** the stream and offers it as **RTSP** at `rtsp://localhost:8554/phone`.
7. **Python reads it.** In `stream.py`, a background thread opens the RTSP stream with OpenCV,
   reads frames non-stop, and always keeps only the **newest** frame in memory.
8. **The dashboard** watches the live video through `/api/webrtc/watch` (the **WHEP** standard), and
   shows the frame Python received via `/api/stream/snapshot.jpg`, which proves the brain sees it.

### Ports used

| Port | Who | What |
|---|---|---|
| 8000 (HTTPS) | Our FastAPI server | Pages, API, WebRTC handshake |
| 8889 | MediaMTX | WebRTC handshake (only our server talks to it) |
| 8189 (UDP) | MediaMTX | The video itself from the phone |
| 8554 | MediaMTX | RTSP: Python reads the video here |

### Tools and why

#### A mobile web app (instead of a native app)
**Why:** it runs on **Android and iPhone** with no installation. The browser already provides the
camera, WebRTC, speech recognition and text-to-speech (needed in Step 8). Working alone, this
saves weeks.

| Alternative | Why not |
|---|---|
| Native Android (Kotlin/Java) | Android only, much more code for camera + streaming |
| Flutter / React Native | Cross-platform, but WebRTC publishing needs extra plugins and setup |

Limitation: the page must stay open with the screen on while streaming.

#### WebRTC (the streaming protocol)
The project PDF allows WebRTC, RTSP or HLS.

| Protocol | Typical delay | Can a phone browser send it? | Verdict |
|---|---|---|---|
| **WebRTC** | **under 0.5 s** | **Yes, built into every browser** | ✅ chosen |
| RTSP | about 1 s | No, it needs a separate streaming app | Used inside the laptop only (MediaMTX → Python) |
| HLS | 5–30 s | No, HLS is for *watching*, not sending | Too slow: "what's in front of me" must be answered now |

**Why WebRTC:** an assistant for a blind person must describe *what is in front of them now*,
not 10 seconds ago. WebRTC is also the only one of the three that a browser can send.

#### WHIP and WHEP (how a WebRTC connection is started)
WebRTC needs both sides to exchange an offer and an answer first. **WHIP** (to publish) and
**WHEP** (to watch) are standards that do this with a single HTTP POST.
**Why:** no need to build our own signaling server (with WebSockets, rooms, etc.).

#### MediaMTX (media server)
**Why:** one small free program (a single `.exe`, open source). It receives WebRTC from the
phone and re-serves it as RTSP for Python and as WebRTC for the dashboard, with a 20-line
config file. We write no video-protocol code ourselves.

| Alternative | Why not |
|---|---|
| aiortc (WebRTC in Python) | We would write and debug the WebRTC handling ourselves; uses a lot of CPU |
| Janus / Kurento | Powerful but complex to install and configure |
| Wowza / cloud services | Paid; video would leave the laptop (privacy) |

#### OpenCV (reads the video in Python)
**Why:** it opens an RTSP stream in one line (`cv2.VideoCapture(url)`), **and** it contains all the
image processing functions for the next steps: sharpness (Laplacian), brightness correction
(CLAHE), resizing, JPEG encoding. One library for both jobs.

| Alternative | Why not |
|---|---|
| PIL / Pillow | Images only, can't read video streams |
| PyAV | Reads streams, but has no image processing functions |

Detail: RTSP is read **over TCP** (`rtsp_transport;tcp`) so no packets are lost on Wi-Fi.
Lost packets produce grey, smeared frames, which would hurt OCR.

#### A background thread that keeps only the latest frame
**Why:** video arrives non-stop (15 frames per second). If we only read when we need a frame,
frames pile up in a queue and we would analyse old images. The thread empties the queue
continuously and keeps only the newest one, so whoever asks always gets the present moment.
It also reconnects automatically if the phone stops.

#### H.264 video codec, 720p, 15 fps
- **H.264:** phones encode it in hardware (low battery use) and OpenCV/FFmpeg decode it everywhere.
  The alternative VP8 is less supported over RTSP.
- **720p:** enough detail to read signs; 1080p doubles the data for little gain.
- **15 fps:** plenty for describing a scene; 30 fps doubles network and CPU use for nothing.

#### HTTPS with a self-signed certificate (`scripts/make_cert.py`, library `cryptography`)
**Why:** browsers only give camera access on HTTPS pages (a "secure context"). A self-signed
certificate works offline, on Android and iPhone, for free. You accept a warning once.

| Alternative | Why not |
|---|---|
| Let's Encrypt (real certificate) | Needs a public domain name and an internet-reachable server |
| ngrok / Cloudflare tunnel | Puts the camera stream on the internet: bad for privacy |
| Chrome flag "treat insecure origin as secure" | Android Chrome only, not iPhone |

#### Forwarding the handshake through FastAPI (instead of letting the phone talk to MediaMTX)
**Why:** the phone and the dashboard talk to **one address only** (our HTTPS server). So only one
certificate is needed, there are no cross-origin (CORS) problems, and MediaMTX stays hidden
inside the laptop.

#### httpx (HTTP client used for forwarding)
**Why:** it is asynchronous like FastAPI, so forwarding a handshake doesn't block the server.
The common alternative `requests` blocks the server while waiting.

---

## Accessibility choices in the phone page

- One **huge yellow button** (40% of the screen) with very high contrast.
- Every status message is **spoken aloud** (`speechSynthesis`) and placed in an `aria-live` region,
  so screen readers (TalkBack, VoiceOver) announce it.
- The rear camera is selected automatically.

---

## Likely questions at the demo (with short answers)

**Why WebRTC and not HLS?**
HLS has 5–30 seconds of delay and a browser can't send it. A blind user needs to know what is in front of them now. WebRTC has under half a second.

**What does MediaMTX do?**
It is a media server. It receives the phone's WebRTC stream and re-serves it as RTSP for Python and as WebRTC for the dashboard.

**Why do you need HTTPS?**
Browsers only allow camera access on secure (HTTPS) pages. We use a self-signed certificate because the system runs on a local network.

**What is SDP / an offer and an answer?**
A text description of the media (codec, resolution, network addresses). The phone sends an offer, MediaMTX replies with an answer, and then the video can flow.

**Why does Python read RTSP and not WebRTC directly?**
OpenCV can read RTSP in one line. Reading WebRTC in Python would need a whole extra library and much more code.

**Why keep only the latest frame?**
Otherwise frames queue up and we would analyse the past. The assistant must describe the present.

**Why a web app instead of an Android app?**
It works on both Android and iPhone with no install, and the browser already includes the camera, WebRTC, speech recognition and speech synthesis.

**What happens if the phone disconnects?**
The reader thread notices the stream ended, waits, and reconnects automatically. The dashboard shows "Waiting for the phone…".

**How did you test it?**
Automatic tests (pytest) check the API routes. A live test showed 15 frames per second at 720×1280 with about 0 seconds of frame age.
