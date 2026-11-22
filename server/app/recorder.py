"""Saves the good frames to disk (Step 3).

A background thread takes the newest frame from the stream a few times per
second, asks the FrameSelector whether to keep it, and if so saves:
    <frames_dir>/20261114-153012-250.jpg    the picture
    <frames_dir>/20261114-153012-250.json   its time and scores (used by the database in Step 6)

If a frame was enhanced (Step 4), the untouched camera frame is also kept as
    <frames_dir>/20261114-153012-250.orig.jpg   for the before/after comparison

It also deletes frames older than the retention time (project ground rule:
"keep only what you need and delete old frames").
"""
import json
import threading
import time
from collections import Counter

import cv2

from . import config, enhancer
from .frame_selector import FrameSelector

CLEANUP_EVERY_SECONDS = 30


class Recorder:
    def __init__(self, stream, frames_dir, retention_minutes, process_fps, enhance=True, on_saved=None,
                 on_deleted=None):
        self.stream = stream
        self.frames_dir = frames_dir
        self.enhance = enhance
        self.on_saved = on_saved      # called with the frame's name after saving (Step 5: OCR + objects)
        self.on_deleted = on_deleted  # called with the frame's name after deleting it (Step 6: database)
        self.retention_seconds = retention_minutes * 60
        self.interval = 1.0 / process_fps
        self.selector = FrameSelector()
        self._lock = threading.Lock()
        self._last_result = None
        self._counts = Counter()      # how many frames were kept / rejected and why
        self._running = False
        self._thread = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, name="recorder", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    def status(self):
        with self._lock:
            return {
                "last": self._last_result,
                "evaluated": sum(self._counts.values()),
                "kept": self._counts["kept"],
                "reasons": dict(self._counts),
            }

    def recent(self, limit=12):
        """The newest saved frames, newest first, with their scores."""
        frames = []
        for meta_path in sorted(self.frames_dir.glob("*.json"), reverse=True)[:limit]:
            try:
                meta = json.loads(meta_path.read_text())
            except (OSError, ValueError):
                continue  # file being written or deleted right now
            meta["url"] = f"/frames/{meta_path.stem}.jpg"
            if meta.get("enhanced"):
                meta["original_url"] = f"/frames/{meta_path.stem}.orig.jpg"
            frames.append(meta)
        return frames

    def process(self, frame, timestamp):
        """Judge one frame and save it if it is good. Returns the selector's result."""
        # Step 4: fix dark frames BEFORE judging, so they aren't wrongly rejected.
        fixed, steps = enhancer.fix_lighting(frame) if self.enhance else (frame, [])
        result = self.selector.evaluate(fixed)
        result["time"] = timestamp
        if result["keep"]:
            # Step 4: sharpen soft frames AFTER judging, so sharpening can't fool the blur check.
            if self.enhance and result["sharpness"] < config.SHARPEN_BELOW:
                fixed = enhancer.sharpen(fixed)
                steps = steps + ["sharpened"]
            result["enhanced"] = steps
            self._save(fixed, timestamp, result, original=frame if steps else None)
        else:
            result["enhanced"] = steps
        with self._lock:
            self._last_result = result
            self._counts[result["reason"]] += 1
        return result

    def cleanup(self, now=None):
        """Delete frames older than the retention time. Returns how many were deleted."""
        cutoff = (now or time.time()) - self.retention_seconds
        deleted = 0
        for meta_path in self.frames_dir.glob("*.json"):
            try:
                taken_at = json.loads(meta_path.read_text())["time"]
            except (OSError, ValueError, KeyError):
                continue
            if taken_at < cutoff:
                for path in self.frames_dir.glob(meta_path.stem + ".*"):  # .jpg, .orig.jpg, .json
                    path.unlink(missing_ok=True)
                if self.on_deleted:
                    self.on_deleted(meta_path.stem)
                deleted += 1
        return deleted

    def _save(self, frame, timestamp, result, original=None):
        name = time.strftime("%Y%m%d-%H%M%S", time.localtime(timestamp)) + f"-{int(timestamp * 1000) % 1000:03d}"
        cv2.imwrite(str(self.frames_dir / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if original is not None:
            cv2.imwrite(str(self.frames_dir / f"{name}.orig.jpg"), original, [cv2.IMWRITE_JPEG_QUALITY, 85])
        meta = {k: v for k, v in result.items() if k != "keep"}
        (self.frames_dir / f"{name}.json").write_text(json.dumps(meta, indent=2))
        if self.on_saved:
            self.on_saved(name)

    def _run(self):
        last_seen = 0.0
        last_cleanup = 0.0
        while self._running:
            frame, timestamp = self.stream.latest()
            if frame is not None and timestamp != last_seen:
                last_seen = timestamp
                self.process(frame, timestamp)
            if time.time() - last_cleanup > CLEANUP_EVERY_SECONDS:
                self.cleanup()
                last_cleanup = time.time()
            time.sleep(self.interval)
