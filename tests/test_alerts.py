import numpy as np

from server.app import alerts, config
from server.app.alerts import WarningWatcher, messages

FRAME = np.zeros((10, 10, 3), np.uint8)


def detector(objects):
    """A fake YOLO that always 'sees' the given objects."""
    return lambda frame: objects


CHAIR_CLOSE_AHEAD = [{"label": "chair", "position": "ahead", "area": 0.4}]


def test_close_obstacle_ahead_warns_after_two_checks():
    w = WarningWatcher(stream=None, detector=detector(CHAIR_CLOSE_AHEAD))
    assert w.check(FRAME, now=100) == []            # seen once: could be a glitch
    new = w.check(FRAME, now=101)                   # seen twice in a row: warn
    assert [x["messages"]["en"] for x in new] == ["Careful: chair close ahead."]


def test_same_warning_is_not_repeated_during_cooldown():
    w = WarningWatcher(stream=None, detector=detector(CHAIR_CLOSE_AHEAD))
    w.check(FRAME, now=100)
    assert w.check(FRAME, now=101)
    assert w.check(FRAME, now=105) == []                                   # 4 s later: quiet
    assert w.check(FRAME, now=101 + config.WARN_COOLDOWN_SECONDS + 1)      # after the cooldown: again


def test_far_or_side_objects_and_harmless_objects_do_not_warn():
    objects = [{"label": "chair", "position": "ahead", "area": 0.05},     # small = far away
               {"label": "car", "position": "left", "area": 0.5},         # not in front
               {"label": "laptop", "position": "ahead", "area": 0.5}]     # not an obstacle to walk into
    w = WarningWatcher(stream=None, detector=detector(objects))
    assert w.check(FRAME, now=100) == [] and w.check(FRAME, now=101) == []


class FakeEmbedder:
    """Fake CLIP: the image 'is' whatever prompt group we choose."""

    def __init__(self, group):
        self.group = group

    def available(self):
        return True

    def text(self, prompt):
        for i, (group, prompts) in enumerate(alerts.DOOR_PROMPTS.items()):
            if prompt in prompts:
                v = np.zeros(3, np.float32)
                v[i] = 1.0
                return v

    def image(self, frame):
        v = np.zeros(3, np.float32)
        v[list(alerts.DOOR_PROMPTS).index(self.group)] = 1.0
        return v


def test_closed_door_warns_in_three_languages():
    w = WarningWatcher(stream=None, embedder=FakeEmbedder("closed_door"), detector=detector([]))
    w.check(FRAME, now=100)
    new = w.check(FRAME, now=101)
    assert new[0]["kind"] == "door"
    assert new[0]["messages"] == {"en": "Careful: closed door ahead.",
                                  "fr": "Attention : porte fermée devant vous.",
                                  "ar": "انتبه: باب مغلق أمامك."}


def test_open_door_or_wall_does_not_warn():
    for group in ("open_door", "other"):
        w = WarningWatcher(stream=None, embedder=FakeEmbedder(group), detector=detector([]))
        assert w.door_probability(FRAME) < config.WARN_DOOR_MIN_PROBABILITY
        assert w.check(FRAME, now=100) == [] and w.check(FRAME, now=101) == []


def test_warnings_never_say_safe_or_clear():
    for kind, label in (("door", None), ("obstacle", "person"), ("obstacle", "bicycle")):
        for text in messages(kind, label).values():
            assert "safe" not in text.lower() and "clear" not in text.lower()


def test_phone_gets_only_new_warnings():
    w = WarningWatcher(stream=None, detector=detector(CHAIR_CLOSE_AHEAD))
    w.check(FRAME, now=100)
    first = w.check(FRAME, now=101)[0]["id"]
    assert w.recent(after_id=first) == []
    assert len(w.recent(after_id=0)) == 1
