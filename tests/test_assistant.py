import time

import cv2
import httpx
import numpy as np
import pytest

from server.app import assistant, config
from server.app.assistant import answer_question, enforce_rules, gather_evidence, keywords
from server.app.database import MediaDB
from tests.test_frame_selector import scene


class FakeLLM:
    """Stands in for Gemini: returns a fixed reply and remembers what it was sent."""

    def __init__(self, answer="There is a door ahead.", confident=True, fail=False):
        self.reply = {"answer": answer, "confident": confident}
        self.fail = fail
        self.parts = None

    def available(self):
        return True

    def generate(self, system, parts):
        self.parts = parts
        if self.fail:
            raise httpx.ConnectError("no internet")
        return self.reply


class FakeStream:
    def __init__(self, frame=None, age=0.0):
        self.frame, self.t = frame, time.time() - age

    def latest(self):
        return self.frame, self.t


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FRAMES_DIR", tmp_path)
    db = MediaDB(tmp_path / "test.db")
    now = time.time()
    for name, ago, texts, objects in (("f-exit", 20, ["EXIT"], ["door"]),
                                      ("f-cafe", 300, ["Café Central"], ["chair"])):
        cv2.imwrite(str(tmp_path / f"{name}.jpg"), scene(1))
        db.add_frame(name, {"time": now - ago, "analysis": {
            "text": [{"text": t, "confidence": 0.9, "position": "left", "area": 0.01} for t in texts],
            "objects": [{"label": o, "confidence": 0.8, "position": "ahead", "area": 0.2} for o in objects]}})
    return db


# --- choosing the frames ------------------------------------------------------------

def test_keywords_drop_question_words_in_three_languages():
    assert keywords("What did the pharmacy sign say?") == ["pharmacy"]
    assert keywords("Qu'est-ce qui est écrit sur la porte du café ?") == ["café"]
    assert keywords("ماذا كتب على باب الصيدلية؟") == ["باب", "الصيدلية"]


def test_live_frame_comes_first_then_search_hits_then_recent(db):
    evidence = gather_evidence(db, FakeStream(scene(2)), "where was the café?")
    assert [e["why"].split(":")[0] for e in evidence] == ["live", "search", "recent"]
    assert evidence[1]["name"] == "f-cafe" and evidence[2]["name"] == "f-exit"


@pytest.mark.parametrize("question", ["What is in front of me?", "Qu'y a-t-il devant moi ?", "ماذا يوجد أمامي؟"])
def test_question_about_now_sends_only_the_live_frame(db, question):
    evidence = gather_evidence(db, FakeStream(scene(2)), question)
    assert [e["why"] for e in evidence] == ["live"]


@pytest.mark.parametrize("question", ["What did the door I just passed say?",
                                      "Qu'est-ce qui était écrit sur la porte ?",
                                      "ماذا كان مكتوبًا على الباب الذي مررت به؟"])
def test_question_about_the_past_also_sends_recent_frames(db, question):
    evidence = gather_evidence(db, FakeStream(scene(2)), question)
    assert "recent" in [e["why"] for e in evidence]


def test_old_live_frame_is_not_used(db):
    # Phone stopped 30 s ago: the "live" frame is stale and must not be described as "now".
    evidence = gather_evidence(db, FakeStream(scene(2), age=30), "what is in front of me?")
    assert all(e["why"] != "live" for e in evidence)


def test_camera_off_falls_back_to_the_last_frames_seen(db, monkeypatch):
    monkeypatch.setattr(config, "ASK_RECENT_SECONDS", 5)   # both frames are older than this
    evidence = gather_evidence(db, None, "what is in front of me?")
    assert [e["name"] for e in evidence] == ["f-exit"]      # about now: only the very last frame
    assert evidence[0]["label"] == "seen 20 seconds ago" and evidence[0]["why"] == "latest"
    assert len(gather_evidence(db, None, "what did I just see?")) == 2


def test_number_of_images_is_capped(db, monkeypatch):
    monkeypatch.setattr(config, "ASK_MAX_IMAGES", 1)
    assert len(gather_evidence(db, FakeStream(scene(2)), "café exit")) == 1


def test_gemini_receives_text_objects_and_images(db):
    llm = FakeLLM()
    answer_question(db, "what did the sign say?", "en", stream=None, llm=llm)
    texts = " ".join(p["text"] for p in llm.parts if "text" in p)
    assert '"EXIT" (left, 90% sure)' in texts and "door (ahead)" in texts
    assert any("inline_data" in p for p in llm.parts)


# --- rules enforced in code -------------------------------------------------------------

@pytest.mark.parametrize("lang, unsafe", [
    ("en", "The path is clear, it is safe to walk."),
    ("fr", "Vous pouvez avancer, c'est sans danger."),
    ("ar", "الطريق آمن، يمكنك المشي."),
])
def test_never_says_something_is_safe(lang, unsafe):
    out = enforce_rules(unsafe, lang, confident=True)
    assert out == assistant.SAFETY_LINE[lang]


def test_negated_safety_sentence_is_allowed():
    text = "I can't tell if it's safe. There is a chair ahead."
    assert enforce_rules(text, "en", confident=True) == text


def test_unsure_answer_starts_with_not_sure_in_each_language():
    assert enforce_rules("There may be a sign.", "en", False).startswith("I'm not sure.")
    assert enforce_rules("Il y a peut-être un panneau.", "fr", False).startswith("Je ne suis pas sûr.")
    assert enforce_rules("ربما توجد لافتة.", "ar", False).startswith("لست متأكدًا.")


def test_already_unsure_answer_is_not_doubled():
    text = "I'm not sure, but there may be a sign on your left."
    assert enforce_rules(text, "en", False) == text


def test_answer_from_old_frames_says_how_long_ago():
    # Seen with the faster model: "There is a laptop directly ahead of you" about a frame
    # from 8 minutes ago. The user must know it may not be there now.
    assert assistant.mention_age("A laptop is ahead.", "en", 480) == "From what I saw 8 minutes ago: A laptop is ahead."
    assert assistant.mention_age("Un portable devant vous.", "fr", 40).startswith("D'après ce que j'ai vu il y a 40 secondes")
    assert assistant.mention_age("حاسوب أمامك.", "ar", 300).startswith("حسب ما رأيته قبل 5 دقائق")
    assert assistant.mention_age("حاسوب أمامك.", "ar", 40).startswith("حسب ما رأيته قبل 40 ثانية")


def test_age_not_added_for_live_view_or_when_already_said():
    assert assistant.mention_age("A laptop is ahead.", "en", 1) == "A laptop is ahead."
    assert assistant.mention_age("5 minutes ago there was a laptop.", "en", 300) == "5 minutes ago there was a laptop."


# --- the whole question ---------------------------------------------------------------

def test_answer_is_returned_and_stored(db):
    r = answer_question(db, "what did the sign say?", "en", llm=FakeLLM("The sign on your left says EXIT."))
    # The newest frame is 20 s old, so the answer says when it was seen.
    assert r["answer"] == "From what I saw 20 seconds ago: The sign on your left says EXIT." and r["confident"]
    history = db.recent_questions()
    assert history[0]["question"] == "what did the sign say?" and history[0]["frames"]


def test_nothing_seen_yet_means_not_sure(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FRAMES_DIR", tmp_path)
    empty = MediaDB(tmp_path / "empty.db")
    r = answer_question(empty, "what is in front of me?", "fr", llm=FakeLLM())
    assert r["answer"] == assistant.NOTHING_SEEN["fr"] and not r["confident"]


def test_network_failure_gives_honest_answer(db):
    r = answer_question(db, "what did the sign say?", "ar", llm=FakeLLM(fail=True))
    assert r["answer"] == assistant.UNAVAILABLE["ar"] and not r["confident"] and r["error"]


def fake_post(statuses):
    """Replaces httpx.post: answers with the given HTTP statuses in turn, recording the models asked."""
    asked = []

    def post(url, json, timeout, headers):
        asked.append(url.split("/models/")[1].split(":")[0])
        status = statuses[len(asked) - 1]
        body = {"candidates": [{"content": {"parts": [{"text": '{"answer": "A chair ahead.", "confident": true}'}]}}]}
        return httpx.Response(status, json=body if status == 200 else {"error": {"message": "busy"}},
                              request=httpx.Request("POST", url))
    return post, asked


def test_gemini_falls_back_to_next_model_when_overloaded(monkeypatch):
    post, asked = fake_post([503, 429, 200])
    monkeypatch.setattr(assistant.httpx, "post", post)
    client = assistant.GeminiClient(api_key="test", models=["m1", "m2", "m3"])
    assert client.generate("system", [{"text": "q"}])["answer"] == "A chair ahead."
    assert asked == ["m1", "m2", "m3"] and client.model == "m3"


def test_gemini_does_not_retry_a_wrong_key(monkeypatch):
    post, asked = fake_post([403, 200])
    monkeypatch.setattr(assistant.httpx, "post", post)
    with pytest.raises(httpx.HTTPStatusError):
        assistant.GeminiClient(api_key="bad", models=["m1", "m2"]).generate("system", [{"text": "q"}])
    assert asked == ["m1"]


def test_missing_api_key_is_reported(db):
    llm = FakeLLM()
    llm.available = lambda: False
    r = answer_question(db, "what did the sign say?", "en", llm=llm)
    assert "GEMINI_API_KEY" in r["error"]
