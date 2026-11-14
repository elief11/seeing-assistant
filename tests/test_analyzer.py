import json

from server.app.analyzer import (AnalysisWorker, _biggest_boxes, _bounding_box, _drop_duplicate_texts,
                                 _keep_best, position)
from tests.test_frame_selector import scene
from tests.test_recorder import make_recorder


class FakeAnalyzer:
    """Stands in for the real models so these tests run in milliseconds."""

    def __init__(self):
        self.calls = 0

    def analyze(self, image):
        self.calls += 1
        return {"text": [{"text": "EXIT", "confidence": 0.9, "position": "left", "area": 0.01}],
                "objects": [{"label": "door", "confidence": 0.8, "position": "ahead", "area": 0.3}],
                "timing_ms": {"ocr": 1, "objects": 1}}


def test_position_from_box_centre():
    assert [position(x) for x in (0.1, 0.5, 0.9)] == ["left", "ahead", "right"]


def test_duplicate_words_from_both_readers_are_merged():
    texts = [{"text": "EXIT", "confidence": 0.6}, {"text": "exit", "confidence": 0.9}, {"text": "Room", "confidence": 0.7}]
    merged = _drop_duplicate_texts(texts)
    assert len(merged) == 2 and {"text": "exit", "confidence": 0.9} in merged


def test_only_the_biggest_text_boxes_are_read():
    small = [0, 10, 0, 10]          # [x_min, x_max, y_min, y_max]
    big = [0, 300, 0, 100]
    tilted = [[0, 0], [200, 20], [200, 80], [0, 60]]  # 4 corner points
    assert _biggest_boxes([small, big], [tilted], limit=2) == [big, _bounding_box(tilted)]


def test_retry_replaces_unsure_reading_only_if_more_confident():
    box = [[0, 0], [100, 0], [100, 40], [0, 40]]
    first = [(box, "ةيل", 0.30), ([[200, 0], [300, 0], [300, 40], [200, 40]], "EXIT", 0.95)]
    better = [(box, "صيدلية", 0.80)]
    worse = [(box, "xyz", 0.10)]
    assert _keep_best(first, better)[0][1] == "صيدلية"
    assert _keep_best(first, worse)[0][1] == "ةيل"
    assert _keep_best(first, better)[1][1] == "EXIT"   # other boxes untouched


def test_saved_frame_gets_analysed_and_result_stored(tmp_path):
    worker = AnalysisWorker(tmp_path, analyzer=FakeAnalyzer())
    rec = make_recorder(tmp_path)
    rec.on_saved = worker.submit
    rec.process(scene(1), 1_700_000_000.0)
    name = next(tmp_path.glob("*.json")).stem
    worker.process(name)
    meta = json.loads((tmp_path / f"{name}.json").read_text())
    assert meta["analysis"]["text"][0]["text"] == "EXIT"
    assert meta["analysis"]["objects"][0]["label"] == "door"
    assert rec.recent()[0]["analysis"]["objects"][0]["position"] == "ahead"


def test_frame_is_not_analysed_twice(tmp_path):
    fake = FakeAnalyzer()
    worker = AnalysisWorker(tmp_path, analyzer=fake)
    make_recorder(tmp_path).process(scene(1), 1_700_000_000.0)
    name = next(tmp_path.glob("*.json")).stem
    worker.process(name)
    worker.process(name)
    assert fake.calls == 1


def test_deleted_frame_is_skipped(tmp_path):
    # The 30-minute cleanup may delete a frame while it waits in the queue.
    assert AnalysisWorker(tmp_path, analyzer=FakeAnalyzer()).process("does-not-exist") is None
