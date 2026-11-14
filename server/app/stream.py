"""Reads the phone's live video from MediaMTX and keeps the latest frame in memory.

A background thread opens the RTSP stream with OpenCV and reads frames as fast as
they arrive. Other parts of the server (frame selection in Step 3, the dashboard
snapshot) just ask for `latest()` and never wait on the network.

If the phone is not streaming yet, or the stream drops, the thread waits and retries.
"""
import os
import threading
import time

# Ask OpenCV's FFmpeg backend to read RTSP over TCP: no lost packets on Wi-Fi,
# so no grey, smeared frames. Must be set before cv2 opens a stream.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2  # noqa: E402

OPEN_TIMEOUT_MS = 3000


class StreamReader:
    def __init__(self, url):
        self.url = url
        self._lock = threading.Lock()
        self._frame = None          # latest frame (numpy array, BGR colours)
        self._frame_time = 0.0      # when it was received (time.time())
        self._fps = 0.0             # measured frames per second
        self._connected = False
        self._running = False
        self._thread = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, name="stream-reader", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    def latest(self):
        """Return (frame, timestamp) of the newest frame, or (None, 0) if none yet."""
        with self._lock:
            return self._frame, self._frame_time

    def status(self):
        with self._lock:
            age = time.time() - self._frame_time if self._frame is not None else None
            h, w = self._frame.shape[:2] if self._frame is not None else (0, 0)
            return {
                "connected": self._connected,
                "fps": round(self._fps, 1),
                "width": w,
                "height": h,
                "last_frame_age_seconds": round(age, 1) if age is not None else None,
            }

    def _run(self):
        while self._running:
            # Give up after 3 s instead of FFmpeg's default 30 s, so the server
            # notices a stopped phone quickly and Ctrl+C stops it quickly.
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
            ])
            if not cap.isOpened():
                # Phone not streaming yet: try again in a moment.
                self._set_connected(False)
                time.sleep(2)
                continue

            self._set_connected(True)
            count, window_start = 0, time.time()
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    break  # stream ended (phone stopped) -> reconnect
                now = time.time()
                count += 1
                with self._lock:
                    self._frame, self._frame_time = frame, now
                    if now - window_start >= 1.0:
                        self._fps = count / (now - window_start)
                        count, window_start = 0, now
            cap.release()
            self._set_connected(False)
            time.sleep(1)

    def _set_connected(self, value):
        with self._lock:
            self._connected = value
            if not value:
                self._fps = 0.0
