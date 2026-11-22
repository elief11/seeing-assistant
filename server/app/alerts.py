"""Warnings without being asked (Step 9, bonus): "Careful: closed door ahead."

A background thread looks at the LIVE camera frame about once per second:

  1. Closed door   -> CLIP "zero-shot" classification: the frame's meaning vector is compared
                      with short descriptions ("a closed door right in front of me", "an open
                      doorway", "a wall", "a wardrobe"...). YOLO has no "door" class, CLIP needs
                      no extra training or download: it was already loaded for Step 6.
  2. Close obstacle -> YOLO: a person, chair, table, bicycle, car... straight ahead (middle third
                      of the picture) that fills a large part of it (big box = close).

To avoid false alarms, a hazard must be seen in 2 checks in a row, and the same warning is not
repeated for WARN_COOLDOWN_SECONDS. Warnings never say that something is safe or clear: they
only point out a possible obstacle. The phone fetches new warnings and speaks them.
"""
import itertools
import threading
import time
from collections import deque

import numpy as np

from . import config

# Descriptions for CLIP. Several phrasings per idea make the decision steadier; the "other"
# group gives CLIP alternatives, so "closed door" only wins when it really fits best.
DOOR_PROMPTS = {
    "closed_door": ["a photo of a closed door", "a closed door right in front of me",
                    "a wooden door, closed, seen up close"],
    "open_door": ["a photo of an open door", "an open doorway leading to another room"],
    "other": ["a photo of a wall", "a photo of a room", "a photo of a corridor", "a photo of a window",
              "a photo of a wardrobe", "a photo of a bed", "a photo of a laptop on a desk",
              "a photo of a street", "a photo of a person", "a photo of furniture"],
}

# Objects worth a warning when close and straight ahead (COCO class names, as YOLO says them).
OBSTACLES = {"person", "chair", "couch", "bench", "dining table", "bicycle", "motorcycle", "car",
             "bus", "truck", "dog", "potted plant", "suitcase", "bed", "toilet", "refrigerator",
             "fire hydrant", "stop sign"}

NAMES = {
    "fr": {"person": "une personne", "chair": "une chaise", "couch": "un canapé", "bench": "un banc",
           "dining table": "une table", "bicycle": "un vélo", "motorcycle": "une moto", "car": "une voiture",
           "bus": "un bus", "truck": "un camion", "dog": "un chien", "potted plant": "une plante",
           "suitcase": "une valise", "bed": "un lit", "toilet": "des toilettes", "refrigerator": "un frigo",
           "fire hydrant": "une bouche d'incendie", "stop sign": "un panneau stop"},
    "ar": {"person": "شخص", "chair": "كرسي", "couch": "أريكة", "bench": "مقعد", "dining table": "طاولة",
           "bicycle": "دراجة", "motorcycle": "دراجة نارية", "car": "سيارة", "bus": "حافلة", "truck": "شاحنة",
           "dog": "كلب", "potted plant": "نبتة", "suitcase": "حقيبة سفر", "bed": "سرير", "toilet": "مرحاض",
           "refrigerator": "ثلاجة", "fire hydrant": "صنبور إطفاء", "stop sign": "إشارة توقف"},
}


def messages(kind, label=None):
    """The warning in the three languages."""
    if kind == "door":
        return {"en": "Careful: closed door ahead.",
                "fr": "Attention : porte fermée devant vous.",
                "ar": "انتبه: باب مغلق أمامك."}
    return {"en": f"Careful: {label} close ahead.",
            "fr": f"Attention : {NAMES['fr'].get(label, label)} juste devant vous.",
            "ar": f"انتبه: {NAMES['ar'].get(label, label)} قريب أمامك."}


class WarningWatcher:
    def __init__(self, stream, embedder=None, detector=None):
        self.stream = stream
        self.embedder = embedder
        self.detector = detector          # callable(image) -> list of {label, position, area}; YOLO by default
        self._lock = threading.Lock()
        self._warnings = deque(maxlen=50)
        self._ids = itertools.count(1)
        self._last_said = {}              # kind -> time of the last warning of that kind
        self._seen_before = set()         # hazards seen in the previous check (must repeat to count)
        self._door_text = None            # CLIP vectors of DOOR_PROMPTS, computed once
        self._last_frame_time = 0.0
        self._last_check = None
        self._running = False
        self._thread = None

    # ------------------------------------------------------------------ thread

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, name="warnings", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self):
        while self._running:
            started = time.time()
            frame, taken_at = self.stream.latest()
            if frame is not None and taken_at != self._last_frame_time and time.time() - taken_at < 2:
                self._last_frame_time = taken_at
                try:
                    self.check(frame)
                except Exception as exc:  # keep watching even if one check fails
                    with self._lock:
                        self._last_check = {"error": f"{type(exc).__name__}: {exc}"}
            time.sleep(max(0.1, config.WARN_INTERVAL_SECONDS - (time.time() - started)))

    # ------------------------------------------------------------------ one check

    def check(self, frame, now=None):
        """Look at one live frame; returns the new warnings it produced (usually none)."""
        now = now or time.time()
        hazards = {}                                  # kind -> label
        door_prob = self.door_probability(frame)
        if door_prob is not None and door_prob >= config.WARN_DOOR_MIN_PROBABILITY:
            hazards["door"] = "closed door"
        for obj in self._detect(frame):
            if obj["label"] in OBSTACLES and obj["position"] == "ahead" and obj["area"] >= config.WARN_MIN_AREA:
                hazards[f"obstacle:{obj['label']}"] = obj["label"]

        new = []
        with self._lock:
            confirmed = {k: v for k, v in hazards.items() if k in self._seen_before}  # seen twice in a row
            self._seen_before = set(hazards)
            for kind, label in confirmed.items():
                if now - self._last_said.get(kind, 0) < config.WARN_COOLDOWN_SECONDS:
                    continue
                self._last_said[kind] = now
                warning = {"id": next(self._ids), "time": now, "kind": kind.split(":")[0], "label": label,
                           "messages": messages(kind.split(":")[0], label)}
                self._warnings.append(warning)
                new.append(warning)
            self._last_check = {"time": now, "door_probability": door_prob, "hazards": list(hazards)}
        return new

    def door_probability(self, frame):
        """Probability (0..1) that the frame shows a closed door, by CLIP zero-shot; None without CLIP."""
        if self.embedder is None or not self.embedder.available():
            return None
        if self._door_text is None:
            self._door_text = [(group, self.embedder.text(p)) for group, ps in DOOR_PROMPTS.items() for p in ps]
        image = self.embedder.image(frame)
        sims = np.array([float(v @ image) for _, v in self._door_text])
        probs = np.exp(100 * (sims - sims.max()))   # CLIP's usual "temperature": x100, then softmax
        probs /= probs.sum()
        return round(float(sum(p for (group, _), p in zip(self._door_text, probs) if group == "closed_door")), 3)

    def _detect(self, frame):
        if self.detector is None:
            self.detector = _YoloDetector()
        return self.detector(frame)

    # ------------------------------------------------------------------ reading

    def recent(self, after_id=0):
        with self._lock:
            return [w for w in self._warnings if w["id"] > after_id]

    def status(self):
        with self._lock:
            return {"enabled": config.WARN_ENABLED, "count": len(self._warnings),
                    "last": self._warnings[-1] if self._warnings else None, "last_check": self._last_check}


class _YoloDetector:
    """Its own small YOLO (5.6 MB), separate from the analysis thread's, so both can run at once."""

    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO(str(config.BASE_DIR / "models" / config.YOLO_MODEL))

    def __call__(self, frame):
        from .analyzer import position
        r = self.model(frame, conf=config.YOLO_MIN_CONFIDENCE, verbose=False)[0]
        return [{"label": r.names[int(c)], "position": position((b[0] + b[2]) / 2), "area": (b[2] - b[0]) * (b[3] - b[1])}
                for b, c in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist())]
