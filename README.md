# Seeing Assistant – An AI That Describes the World Out Loud

Multimedia Database and Image Processing project, Fall 2026/2027.

A voice assistant with eyes for blind and visually impaired users. A phone streams live video to a
server. The server keeps the useful frames, reads text (OCR) and detects objects, and stores everything
in a multimedia database. The user asks a question by voice, and the system answers out loud using only
what the camera saw.

> **Important:** This is a helper, not a replacement for a white cane or a guide dog. The assistant
> never says that something is "safe", and it says "I'm not sure" when the evidence is weak.

## Architecture

```
Phone camera ──live video──► Media server ──► Frame selector ──► OCR + objects ──► Database
Phone mic ──question──► Speech-to-text ──► Search DB ──► Vision-language model ──► spoken answer
Web dashboard: live stream, frame timeline, question/answer history
```

## Project structure

| Folder | Content | Lead |
|---|---|---|
| `server/app/` | Python API (FastAPI): streaming intake, image processing, database, AI | – |
| `dashboard/` | Web dashboard (served by the server at `/`) | – |
| `mobile/` | Phone app: camera streaming, voice question, spoken answer | – |
| `tests/` | Automated tests | everyone |
| `docs/` | Design notes, test results, presentation | everyone |

## Setup (Windows)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install the dependencies
pip install -r requirements.txt

# 3. Create your local settings
copy .env.example .env

# 4. Create the HTTPS certificate (phones only allow the camera on HTTPS pages)
python scripts/make_cert.py
```

The AI models for Step 5 (EasyOCR ~300 MB, YOLO11n 6 MB) are downloaded automatically into
`models/` the first time the server analyses a frame. On a weak connection, download them by hand
(see `docs/step-5-explained.md`, "Installation notes").

Download MediaMTX (the media server) from https://github.com/bluenviron/mediamtx/releases: the
`mediamtx_..._windows_amd64.zip` file. Extract `mediamtx.exe` into `tools\mediamtx\`.

## Run

Two terminals, both in the project folder:

```powershell
# Terminal 1 – media server
tools\mediamtx\mediamtx.exe mediamtx.yml

# Terminal 2 – our server (HTTPS)
uvicorn server.app.main:app --host 0.0.0.0 --port 8000 --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem
```

When Windows asks whether to allow `python` and `mediamtx` on the network, allow **Private networks**.

- Dashboard: https://localhost:8000 (accept the certificate warning once)
- API documentation: https://localhost:8000/docs
- Phone (same Wi-Fi as the laptop): `https://<laptop-wifi-ip>:8000/mobile/`. `make_cert.py` prints the
  address. Accept the warning, then tap **Start camera**.

Run the tests with `pytest`.

## Streaming design (Step 2)

```
phone browser ──WebRTC video (UDP 8189)──► MediaMTX ──RTSP :8554──► Python (OpenCV) ──► frames
      │                                       │
      └─ offer/answer via /api/webrtc/publish ─┘  (our HTTPS server forwards it to MediaMTX)
dashboard ◄──WebRTC video── MediaMTX           (offer/answer via /api/webrtc/watch)
```

- **WebRTC** gives the lowest delay (under 1 second), which matters for a live assistant. HLS has 5–10 s.
- **MediaMTX** converts WebRTC to **RTSP**, which OpenCV can read directly.
- The phone and the dashboard only talk to our own server for the handshake, so one certificate is enough.

## Ground rules

- No face recognition.
- Keep only the frames we need, and delete old frames automatically (`FRAME_RETENTION_MINUTES`).
- Test only with people who agree.

## Team responsibilities

This is a solo project: one member led and built all four areas.

| Member | Area | What was built |
|---|---|---|
| Elie Farah | Mobile app and streaming | Accessible web app (voice, vibration, 3 languages, wake lock, auto-reconnect, home-screen icon); WebRTC streaming through MediaMTX |
| Elie Farah | Images and multimedia database | Frame selection (sharpness, informativeness, novelty), enhancement (stretch, bilateral, gamma, CLAHE, unsharp mask), OCR + object detection, SQLite database with time / text / object / meaning search |
| Elie Farah | AI assistant | Evidence selection, Gemini vision-language answers, project rules enforced in code, Q&A history |
| Elie Farah | Web dashboard | Live status, live stream, timeline with filters and details, Q&A history, search, frame selector view |

## Progress

- [x] Step 1 – Project setup, server skeleton, dashboard skeleton
- [x] Step 2 – Live streaming from the phone
- [x] Step 3 – Frame selection (sharp, new, informative) – see `docs/step-3-explained.md`
- [x] Step 4 – Image enhancement (bonus) – see `docs/step-4-explained.md`
- [x] Step 5 – OCR and object detection – see `docs/step-5-explained.md`
- [x] Step 6 – Multimedia database and search – see `docs/step-6-explained.md`
- [x] Step 7 – Question answering pipeline – see `docs/step-7-explained.md`
- [x] Step 8 – Mobile app and dashboard – see `docs/step-8-explained.md`
- [x] Step 9 – Proactive warnings (bonus) and test results – see `docs/step-9-explained.md` and `docs/test-results.md`
