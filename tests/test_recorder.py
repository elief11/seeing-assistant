import json

from server.app.recorder import Recorder
from tests.test_frame_selector import scene


def make_recorder(tmp_path, enhance=False):
    # The stream is not used by process()/cleanup(), so None is fine here.
    # Enhancement is off by default here: these tests check Step 3 only.
    return Recorder(stream=None, frames_dir=tmp_path, retention_minutes=30, process_fps=3, enhance=enhance)


def test_good_frame_is_saved_with_its_scores(tmp_path):
    rec = make_recorder(tmp_path)
    rec.process(scene(1), timestamp=1_700_000_000.0)
    assert len(list(tmp_path.glob("*.jpg"))) == 1
    meta = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert meta["time"] == 1_700_000_000.0 and meta["sharpness"] > 0


def test_duplicate_frame_is_not_saved(tmp_path):
    rec = make_recorder(tmp_path)
    rec.process(scene(1), timestamp=1_700_000_000.0)
    rec.process(scene(1), timestamp=1_700_000_001.0)
    assert len(list(tmp_path.glob("*.jpg"))) == 1
    assert rec.status()["reasons"] == {"kept": 1, "same as last saved": 1}


def test_old_frames_are_deleted(tmp_path):
    rec = make_recorder(tmp_path)
    rec.process(scene(1), timestamp=1_700_000_000.0)
    deleted = rec.cleanup(now=1_700_000_000.0 + 31 * 60)  # 31 minutes later
    assert deleted == 1
    assert not list(tmp_path.iterdir())


def test_recent_lists_newest_first(tmp_path):
    rec = make_recorder(tmp_path)
    rec.process(scene(1), timestamp=1_700_000_000.0)
    rec.process(scene(2), timestamp=1_700_000_010.0)
    times = [f["time"] for f in rec.recent()]
    assert times == [1_700_000_010.0, 1_700_000_000.0]
