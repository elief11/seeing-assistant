# Step 8 – The accessible mobile app and the web dashboard, explained

The project asks for *"an accessible mobile app and a web dashboard"*. Most pieces were built along
the way (streaming in Step 2, voice in Step 7). Step 8 checks every requirement of the PDF and fills
the gaps found while testing with the real phone.

---

## Requirements checklist

| PDF requirement | Where | Status |
|---|---|---|
| Phone streams the camera live to the server | `mobile/index.html` (WebRTC, Step 2) | ✅ |
| Listens to the user's question and speaks the answer | Web Speech API (Step 7) | ✅ English and French; Arabic voice depends on the phone (see limits) |
| **Accessible** mobile app | big buttons, voice, vibration, screen kept on, auto-reconnect, home-screen app | ✅ (Step 8) |
| Dashboard shows **live status** | status lights at the top | ✅ (Step 8) |
| Dashboard shows the **timeline of stored frames** | timeline grouped by minute, filters, details | ✅ (Step 8) |
| Dashboard shows **past questions and answers** | history next to the live stream (Step 7) | ✅ |
| Dashboard displays the **live stream** from the device | WebRTC player (Step 2) | ✅ |

---

## The mobile app: what makes it accessible

The user may not see the screen at all, so the app is designed to be used **by sound and touch**:

| Feature | Why |
|---|---|
| Two **huge buttons** (ask: ~26 % of the screen, camera: ~22 %), high contrast (yellow/black, blue/white) | Easy to hit without looking; readable for low vision |
| Every status is **spoken** (speech synthesis) and placed in an `aria-live` region | Works alone or with a screen reader (TalkBack, VoiceOver) |
| **Vibration** when listening starts and when the question is sent | The phone must not *speak* while the microphone listens, so touch feedback is used instead |
| Three **languages** for the interface, the questions and the answers; the page's `lang` and text direction change too | TalkBack pronounces each language correctly; Arabic reads right to left |
| **Screen kept on** while streaming (Screen Wake Lock API) | During tests the stream stopped every time the screen turned off |
| **Automatic reconnection** (3 tries: after 2, 4, 6 s), short Wi-Fi drops ignored for 4 s | A blind user can't easily notice and fix a dropped connection; never retries a refused camera permission |
| **Clear error messages** with a code (`[not-allowed]`, `[no-ar-voice]`…) | Found while testing: "something went wrong" helped no one |
| **App icon and "Add to home screen"** (web app manifest) | Opens full-screen like an installed app, from an icon, instead of typing an address |

### Why a web app and not a native Android/iOS app?

| Option | Why / why not |
|---|---|
| **Web app (HTML + JavaScript)** ✅ | One code for Android and iPhone; camera, WebRTC, speech recognition, speech synthesis, vibration, wake lock are all built into the browser; nothing to install from a store |
| Native Android (Kotlin) | More control (background camera, offline voices), but Android only and much more code for one person |
| Flutter / React Native | Cross-platform, but WebRTC publishing and speech need extra plugins; more setup |

**Limits of the web approach:** the page must stay open (no background streaming); a self-signed
certificate shows a warning and may prevent full "installation" (the icon still works as a shortcut).

---

## The dashboard

### Live status: one light per part of the system

```
● Server: online 12 min   ● Phone: streaming 15 fps   ● Analysis: 43 done, 0 waiting (OCR 3.4 s)
● Database: 43 frames · 109 texts · 71 objects   ● Assistant: gemini-3.1-flash-lite   ● Meaning search: model 82% downloaded
```

Green = working, orange = waiting (analysis queue > 3, model still downloading), red = problem
(server offline, phone not streaming, no API key). The whole row is an `aria-live` region.

### Timeline of stored frames

- All frames in the database (newest first), **grouped by minute**, with "Show older frames".
- **Filters:** all / with text / with objects / enhanced.
- **Click (or Enter on) a frame** → details: the image, before/after enhancement, every quality score,
  the dHash fingerprint, the text read and objects found with positions and confidence, the analysis time.
- A reminder that frames are deleted after 30 minutes (ground rule).

### Layout

1. Status lights
2. Live stream | Ask box + question & answer history
3. Timeline (full width)
4. Search | Frame selector (scores of the latest frame, before/after)

Plain HTML, CSS and JavaScript, served by the FastAPI server: no build tools, nothing to install.
Tested in the built-in browser against a copy of the server (status lights, timeline grouping,
filters, details window).

---

## Files

| File | Change |
|---|---|
| `mobile/index.html` | Wake lock, auto-reconnect, translated camera button, `lang` attribute, manifest link |
| `mobile/manifest.webmanifest` | Web app manifest: name, icons, full-screen, colours |
| `mobile/icons/icon-192.png`, `icon-512.png` | App icon, drawn by `scripts/make_icons.py` |
| `dashboard/index.html` | New layout, status lights, timeline with filters and details window |
| `server/app/main.py` | Correct type for `.webmanifest`; model download progress in `/api/health` |
| `server/app/embedder.py` | `download_percent()` |

---

## Known limits (honest, for the report)

| Limit | Why | Workaround |
|---|---|---|
| Arabic answers are shown but **not spoken** on the test phone | The phone has no Arabic text-to-speech voice; installing one in the settings didn't work on this device | The app detects it and says so (`[no-ar-voice]`); a server-side voice (e.g. a TTS model) could be added later |
| Streaming stops if the page is closed | Web pages can't use the camera in the background | Keep the page open; the screen stays on while streaming |
| Certificate warning, limited "install" | Self-signed HTTPS certificate on a local network | Accept once; use the home-screen icon |

---

## How to test it

1. Restart the server (Terminal 1: Ctrl + C, ↑, Enter).
2. Phone: reload the page. In Chrome's menu (⋮) choose **"Add to Home screen"**: a yellow eye icon appears.
   Open the app from the icon.
3. Start the camera and leave the phone untouched for a minute: the screen stays on and the stream continues.
4. Turn the laptop's Wi-Fi off and on (or restart the server): the phone says "reconnecting" and reconnects.
5. Dashboard: watch the status lights, try the timeline filters, click a frame.

---

## Likely questions at the demo (with short answers)

**What makes the app accessible?**
It can be used without seeing the screen: two huge high-contrast buttons, everything spoken, vibration feedback, works with TalkBack, three languages, the screen stays on and it reconnects by itself.

**Why a web app?**
One code for Android and iPhone, and the browser already provides the camera, WebRTC, speech recognition and speech synthesis. No store, no installation; it can still be added to the home screen with an icon.

**Why doesn't the phone say "listening"?**
The microphone would hear it. It vibrates instead.

**What does the dashboard show?**
Live status of every part, the live stream, the timeline of stored frames with filters and details, the question/answer history, search, and the frame selector's scores.

**What happens if the Wi-Fi drops?**
Short drops are ignored for 4 seconds; then the phone reconnects up to 3 times and says so; if it fails it tells the user to tap the camera button.
