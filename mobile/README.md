# Mobile app

A mobile web app, served by the server at `https://<laptop-ip>:8000/mobile/`.

- **Step 2 (done):** streams the rear camera live to the server with WebRTC (WHIP).
- **Step 8:** voice question and spoken answer.

Why a web app instead of a native app: it runs on both Android and iPhone with no install,
and the browser already provides the camera, WebRTC, speech recognition and text-to-speech.
The phone must open the page over **HTTPS**, otherwise the browser blocks the camera.
