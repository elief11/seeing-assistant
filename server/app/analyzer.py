"""Reads text (OCR) and finds objects in the saved frames (Step 5).

    EasyOCR -> the text in the picture, with where it is ("EXIT", on the left)
    YOLO    -> the objects in the picture, with where they are ("chair", ahead)

Both are deep-learning models, much slower than the checks of Step 3 (around a
second per frame on a laptop CPU). That's why they only run on the few frames
the selector kept, in their own background thread (see AnalysisWorker below).

"Where" matters for a blind user, so every result gets a position: left /
ahead / right (from the horizontal centre of its box) and how much of the
picture it fills (a big box usually means close).

Privacy: YOLO can say "person", but nothing here identifies who it is
(project rule: no face recognition).
"""
import json
import queue
import threading
import time

import cv2

from . import config

MODELS_DIR = config.BASE_DIR / "models"
_IDLE = object()  # marker: the queue stayed empty


def position(x_center):
    """Horizontal position of a box centre (0 = left edge, 1 = right edge)."""
    if x_center < 1 / 3:
        return "left"
    if x_center > 2 / 3:
        return "right"
    return "ahead"


class Analyzer:
    """Loads the two models once (slow: a few seconds) and analyses images."""

    def __init__(self):
        self._ocr_readers = None
        self._yolo = None

    def _load(self):
        if self._yolo is not None:
            return
        import easyocr  # imported here: loading PyTorch takes seconds, only do it when needed
        from ultralytics import YOLO

        MODELS_DIR.mkdir(exist_ok=True)
        # EasyOCR can only mix languages of compatible scripts in one reader:
        # one reader for Latin script (English + French), one for Arabic (+ English).
        self._ocr_readers = [
            easyocr.Reader(group, gpu=False, verbose=False,
                           model_storage_directory=str(MODELS_DIR / "easyocr"))
            for group in config.OCR_LANGUAGE_GROUPS
        ]
        self._yolo = YOLO(str(MODELS_DIR / config.YOLO_MODEL))

    def analyze(self, image):
        """Return {"text": [...], "objects": [...], "timing_ms": {...}} for one BGR image."""
        self._load()
        h, w = image.shape[:2]

        t0 = time.time()
        texts = []
        # OCR has two stages: DETECT where text is (CRAFT network, the slow part), then
        # RECOGNIZE the letters in each box. Measured on a laptop CPU:
        #   detection ~2 s per frame, recognition ~0.2 s per box (Latin), ~0.35 s (Arabic).
        # So: detect once (it doesn't depend on the language), read only the biggest
        # boxes (signs and labels, not tiny print), and ask the Arabic reader only about
        # boxes the Latin reader was unsure of (Arabic script gives it low confidence).
        reader, *other_readers = self._ocr_readers
        boxes, free_boxes = reader.detect(image, canvas_size=config.OCR_CANVAS_SIZE)
        boxes = _biggest_boxes(boxes[0], free_boxes[0], config.OCR_MAX_BOXES)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        results = list(reader.recognize(gray, boxes, [])) if boxes else []
        unsure = [_bounding_box(box) for box, _, conf in results if conf < config.OCR_RETRY_BELOW]
        for other in other_readers:
            results = self._retry_with(other, gray, results, unsure)
        for box, text, conf in results:
            text = text.strip()
            if conf < config.OCR_MIN_CONFIDENCE or len(text) < 2:
                continue
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            texts.append({
                "text": text,
                "confidence": round(float(conf), 2),
                "position": position(sum(xs) / len(xs) / w),
                "area": round((max(xs) - min(xs)) * (max(ys) - min(ys)) / (w * h), 4),
            })
        texts = _drop_duplicate_texts(texts)
        t1 = time.time()

        objects = []
        result = self._yolo(image, conf=config.YOLO_MIN_CONFIDENCE, verbose=False)[0]
        for (x1, y1, x2, y2), cls, conf in zip(result.boxes.xyxyn.tolist(),
                                               result.boxes.cls.tolist(),
                                               result.boxes.conf.tolist()):
            objects.append({
                "label": result.names[int(cls)],
                "confidence": round(float(conf), 2),
                "position": position((x1 + x2) / 2),
                "area": round((x2 - x1) * (y2 - y1), 4),
            })
        t2 = time.time()

        return {
            "text": texts,
            "objects": objects,
            "timing_ms": {"ocr": round((t1 - t0) * 1000), "objects": round((t2 - t1) * 1000)},
        }


    @staticmethod
    def _retry_with(other, gray, results, unsure):
        """Ask another language reader about the unsure boxes, but probe first.

        Blurry or tiny text also makes the first reader unsure, and the Arabic reader can't
        read it either: with real phone frames of a laptop screen, retrying every unsure box
        took 11-17 s for nothing. So the other reader first tries the 2 biggest unsure boxes
        (they are sorted biggest first). Only if it confidently reads Arabic letters in one of
        them, i.e. the scene really contains Arabic, does it try the remaining ones.
        (Confidence alone wasn't enough: on a real frame the Arabic reader gave 0.87 to a
        blurry English "E;", and the retry wasted 8 s.)
        """
        if not unsure:
            return results
        probe, rest = unsure[:2], unsure[2:]
        probe_results = other.recognize(gray, probe, [])
        results = _keep_best(results, probe_results)
        found_arabic = any(conf >= config.OCR_RETRY_BELOW and _has_arabic(text)
                           for _, text, conf in probe_results)
        if rest and found_arabic:
            results = _keep_best(results, other.recognize(gray, rest, []))
        return results


def _has_arabic(text):
    """True if the text contains Arabic letters (Unicode block U+0600 to U+06FF)."""
    return any("؀" <= ch <= "ۿ" for ch in text)


def _bounding_box(points):
    """4 corner points -> EasyOCR's horizontal box format [x_min, x_max, y_min, y_max]."""
    xs = [int(p[0]) for p in points]
    ys = [int(p[1]) for p in points]
    return [min(xs), max(xs), min(ys), max(ys)]


def _biggest_boxes(boxes, free_boxes, limit):
    """All detected text boxes as [x_min, x_max, y_min, y_max], biggest first, at most `limit`.

    free_boxes are tilted text (4 corner points): we read them through their bounding box.
    """
    all_boxes = [list(map(int, b)) for b in boxes] + [_bounding_box(b) for b in free_boxes]
    all_boxes.sort(key=lambda b: (b[1] - b[0]) * (b[3] - b[2]), reverse=True)
    return all_boxes[:limit]


def _keep_best(results, retries):
    """For each retried box, keep whichever reading (first reader or retry) is more confident."""
    def centre(box):
        return (sum(p[0] for p in box) / 4, sum(p[1] for p in box) / 4)

    merged = list(results)
    for r_box, r_text, r_conf in retries:
        cx, cy = centre(r_box)
        for i, (box, _, conf) in enumerate(merged):
            x_min, x_max, y_min, y_max = _bounding_box(box)
            if x_min <= cx <= x_max and y_min <= cy <= y_max:  # same text box
                if r_conf > conf:
                    merged[i] = (r_box, r_text, r_conf)
                break
    return merged


def _drop_duplicate_texts(texts):
    """Both OCR readers know English, so the same word can come back twice: keep the best one."""
    best = {}
    for t in texts:
        key = t["text"].lower()
        if key not in best or t["confidence"] > best[key]["confidence"]:
            best[key] = t
    return list(best.values())


class AnalysisWorker:
    """Background thread: analyses each saved frame and adds the results to its .json file."""

    def __init__(self, frames_dir, analyzer=None, on_analysed=None, idle_task=None):
        self.frames_dir = frames_dir
        self.analyzer = analyzer or Analyzer()
        self.on_analysed = on_analysed  # called with (name, analysis, image) after each frame (Step 6: database)
        self.idle_task = idle_task      # called when there is nothing to analyse (Step 6: missing embeddings)
        # Last in, first out: when frames are saved faster than they can be analysed
        # (a busy scene), the newest one, what is in front of the user NOW, goes first.
        # The backlog is analysed afterwards, when the scene calms down.
        self._queue = queue.LifoQueue()
        self._lock = threading.Lock()
        self._done = 0
        self._last = None
        self._error = None
        self._running = False
        self._thread = None

    def start(self):
        self._running = True
        # Frames saved while the server was stopped haven't been analysed yet.
        for meta_path in sorted(self.frames_dir.glob("*.json")):
            self.submit(meta_path.stem)
        self._thread = threading.Thread(target=self._run, name="analysis", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        self._queue.put(None)  # wake the thread up so it can exit
        if self._thread:
            self._thread.join(timeout=5)

    def submit(self, name):
        """Ask for frame <name> (file name without extension) to be analysed."""
        self._queue.put(name)

    def status(self):
        with self._lock:
            return {"analysed": self._done, "waiting": self._queue.qsize(),
                    "last": self._last, "error": self._error}

    def process(self, name):
        """Analyse one saved frame now. Returns the analysis, or None if there is nothing to do."""
        meta_path = self.frames_dir / f"{name}.json"
        image_path = self.frames_dir / f"{name}.jpg"
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            return None  # deleted by the retention cleanup in the meantime
        if "analysis" in meta:
            return None  # already done
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        analysis = self.analyzer.analyze(image)
        meta["analysis"] = analysis
        # Default ensure_ascii=True writes Arabic as ص... escapes: the file stays plain
        # ASCII, so Windows' default encoding can read it back without errors.
        meta_path.write_text(json.dumps(meta, indent=2))
        with self._lock:
            self._done += 1
            self._last = {"frame": name, **analysis}
        if self.on_analysed:
            self.on_analysed(name, analysis, image)
        return analysis

    def _run(self):
        while self._running:
            try:
                name = self._queue.get(timeout=5)
            except queue.Empty:  # nothing to analyse for 5 s
                name = _IDLE
            if name is None:
                continue
            try:
                if name is not _IDLE:
                    self.process(name)
                elif self.idle_task:
                    self.idle_task()
                with self._lock:
                    self._error = None
            except Exception as exc:  # keep the thread alive; show the problem on the dashboard
                with self._lock:
                    self._error = f"{type(exc).__name__}: {exc}"
