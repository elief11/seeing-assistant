import json
import time

import numpy as np
import pytest

from server.app.database import MediaDB
from server.app.search import search

NOW = time.time()


def analysis(texts=(), objects=()):
    return {"text": [{"text": t, "confidence": 0.9, "position": "ahead", "area": 0.01} for t in texts],
            "objects": [{"label": o, "confidence": 0.8, "position": "left", "area": 0.2} for o in objects],
            "timing_ms": {"ocr": 100, "objects": 10}}


@pytest.fixture
def db(tmp_path):
    db = MediaDB(tmp_path / "test.db")
    frames = {
        "f-old-exit":     (NOW - 600, analysis(["EXIT", "Sortie de secours"], ["door"])),
        "f-pharmacy-ar":  (NOW - 120, analysis(["صيدلية النور"], [])),
        "f-cafe-chairs":  (NOW - 30,  analysis(["Café Central"], ["chair", "dining table"])),
        "f-room":         (NOW - 10,  analysis(["Room 204"], ["person"])),
        "f-not-analysed": (NOW - 5,   None),
    }
    for name, (t, an) in frames.items():
        meta = {"time": t, "sharpness": 150.0, "enhanced": []}
        if an:
            meta["analysis"] = an
        db.add_frame(name, meta)
    return db


def names(frames):
    return [f["name"] for f in frames]


# --- by time ---------------------------------------------------------------------

def test_recent_is_newest_first(db):
    assert names(db.recent(limit=3)) == ["f-not-analysed", "f-room", "f-cafe-chairs"]


def test_recent_within_time_window_with_text(db):
    # "what was written in the last minute?"
    assert names(db.recent(since=NOW - 60, has_text=True)) == ["f-room", "f-cafe-chairs"]


def test_recent_with_object(db):
    assert names(db.recent(label="chair")) == ["f-cafe-chairs"]


# --- by text ---------------------------------------------------------------------

def test_text_search_ignores_case_and_accents_and_matches_word_starts(db):
    ids = {f["id"]: f["name"] for f in db.recent(limit=10)}
    assert [ids[i] for i in db.search_text("exit")] == ["f-old-exit"]
    assert [ids[i] for i in db.search_text("secour")] == ["f-old-exit"]      # word start
    assert [ids[i] for i in db.search_text("cafe")] == ["f-cafe-chairs"]     # é == e
    assert [ids[i] for i in db.search_text("صيدلية")] == ["f-pharmacy-ar"]   # Arabic


def test_text_search_needs_all_words(db):
    ids = {f["id"]: f["name"] for f in db.recent(limit=10)}
    assert [ids[i] for i in db.search_text("room 204")] == ["f-room"]
    assert db.search_text("room 999") == {}


def test_text_search_with_symbols_does_not_break(db):
    assert db.search_text('"; DROP TABLE frames; --') == {}
    assert len(db.recent(limit=10)) == 5


# --- by object -------------------------------------------------------------------

def test_object_search_understands_plural(db):
    ids = {f["id"]: f["name"] for f in db.recent(limit=10)}
    assert [ids[i] for i in db.search_objects("chairs")] == ["f-cafe-chairs"]


# --- by meaning ------------------------------------------------------------------

def test_meaning_search_ranks_by_cosine_similarity(db):
    db.add_embedding("f-room", "fake", [1, 0, 0])
    db.add_embedding("f-cafe-chairs", "fake", [0.6, 0.8, 0])
    ids = {f["id"]: f["name"] for f in db.recent(limit=10)}
    hits = db.search_meaning(np.array([1, 0, 0], np.float32))
    assert [ids[i] for i in hits] == ["f-room", "f-cafe-chairs"]
    assert list(hits.values()) == [1.0, 0.6]


def test_vectors_from_an_old_model_version_are_ignored_and_dropped(db):
    # Found for real: vectors stored with the wrong image preparation gave 12 % precision.
    db.add_embedding("f-room", "old-version", [1, 0, 0])
    db.add_embedding("f-cafe-chairs", "new-version", [1, 0, 0])
    ids = {f["id"]: f["name"] for f in db.recent(limit=10)}
    hits = db.search_meaning(np.array([1, 0, 0], np.float32), model="new-version")
    assert [ids[i] for i in hits] == ["f-cafe-chairs"]
    assert "f-room" in db.frames_without_embedding(model="new-version")
    assert db.drop_embeddings_except("new-version") == 1
    assert db.stats()["embeddings"] == 1


def test_frames_without_embedding(db):
    db.add_embedding("f-room", "fake", [1, 0, 0])
    assert "f-room" not in db.frames_without_embedding()


# --- combined search -------------------------------------------------------------

class FakeEmbedder:
    MODEL = "fake"

    def available(self):
        return True

    def text(self, sentence):
        return np.array([0, 1, 0], np.float32)  # "points towards" the café frame


def test_combined_search_uses_text_objects_and_meaning(db):
    db.add_embedding("f-cafe-chairs", "fake", [0, 1, 0])
    db.add_embedding("f-room", "fake", [1, 0, 0])
    r = search(db, "chair", embedder=FakeEmbedder())
    top = r["results"][0]
    assert top["name"] == "f-cafe-chairs"
    assert set(top["matched_by"]) == {"object", "meaning"}
    assert "f-room" not in names(r["results"])  # similarity 0: below the meaning threshold


def test_combined_search_time_window(db):
    assert names(search(db, "exit")["results"]) == ["f-old-exit"]
    assert search(db, "exit", minutes=1)["results"] == []   # it was 10 minutes ago


def test_search_without_model_still_works(db):
    r = search(db, "room", embedder=None)
    assert r["meaning_search"] is False and names(r["results"]) == ["f-room"]


# --- keeping the database in step with the files ---------------------------------

def test_delete_frame_removes_everything(db):
    db.delete_frame("f-old-exit")
    assert db.search_text("exit") == {}
    assert db.stats()["objects"] == 3  # chair, dining table, person: the door went with its frame


def test_sync_with_folder_adds_and_removes(tmp_path, db):
    folder = tmp_path / "frames"
    folder.mkdir()
    (folder / "f-room.json").write_text(json.dumps({"time": NOW - 10, "analysis": analysis(["Room 204"])}))
    (folder / "f-new.json").write_text(json.dumps({"time": NOW, "analysis": analysis(["Pharmacie"])}))
    result = db.sync_with_folder(folder)
    assert result == {"added": 1, "removed": 4}
    assert sorted(names(db.recent(limit=10))) == ["f-new", "f-room"]
    assert db.search_text("pharmacie")
