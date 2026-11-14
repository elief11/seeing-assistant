import cv2
import numpy as np

from server.app import frame_selector
from server.app.frame_selector import FrameSelector


def checkerboard():
    """A synthetic sharp image: black and white squares with hard edges."""
    tile = np.kron([[0, 255] * 8, [255, 0] * 8] * 4, np.ones((40, 40)))
    gray = tile.astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def scene(seed):
    """A synthetic textured "scene": random shapes, different for each seed."""
    rng = np.random.default_rng(seed)
    img = np.full((720, 1280, 3), 120, np.uint8)
    for _ in range(40):
        x, y = rng.integers(0, 1280), rng.integers(0, 720)
        colour = tuple(int(c) for c in rng.integers(0, 256, 3))
        cv2.rectangle(img, (x, y), (x + rng.integers(40, 300), y + rng.integers(40, 300)), colour, -1)
    return img


GREY_WALL = np.full((720, 1280, 3), 128, np.uint8)


# --- 1. Sharp -------------------------------------------------------------------

def test_blur_lowers_sharpness():
    sharp = checkerboard()
    blurry = cv2.GaussianBlur(sharp, (31, 31), 0)  # simulate a shaky camera
    assert frame_selector.sharpness(sharp) > 10 * frame_selector.sharpness(blurry)


def test_low_resolution_frame_is_not_called_blurry():
    # When Wi-Fi is weak the phone sends 360x640 instead of 720x1280. Enlarging it
    # before measuring blurred it, so every frame looked blurry. Small frames must
    # score at least as well as the full-size frame of the same scene.
    full = scene(1)
    small = cv2.resize(full, (full.shape[1] // 2, full.shape[0] // 2), interpolation=cv2.INTER_AREA)
    assert frame_selector.sharpness(small) >= frame_selector.sharpness(full)


def test_plain_image_has_zero_sharpness():
    assert frame_selector.sharpness(GREY_WALL) == 0


# --- 2. Informative -------------------------------------------------------------

def test_blank_wall_is_not_informative():
    info = frame_selector.informativeness(GREY_WALL)
    assert info["contrast"] == 0 and info["edge_density"] == 0


def test_textured_scene_is_informative():
    info = frame_selector.informativeness(scene(1))
    assert info["contrast"] > 20 and info["edge_density"] > 0.01


# --- 3. New ---------------------------------------------------------------------

def test_same_image_has_same_fingerprint():
    assert frame_selector.hamming(frame_selector.dhash(scene(1)), frame_selector.dhash(scene(1))) == 0


def test_small_brightness_change_keeps_fingerprint_close():
    a = scene(1)
    brighter = cv2.convertScaleAbs(a, alpha=1.0, beta=15)  # lights got a bit brighter
    assert frame_selector.hamming(frame_selector.dhash(a), frame_selector.dhash(brighter)) < 10


def test_different_scenes_have_different_fingerprints():
    assert frame_selector.hamming(frame_selector.dhash(scene(1)), frame_selector.dhash(scene(2))) >= 10


# --- Decision -------------------------------------------------------------------

def test_selector_decisions():
    selector = FrameSelector()
    assert selector.evaluate(scene(1))["reason"] == "kept"                     # first good frame
    assert selector.evaluate(scene(1))["reason"] == "same as last saved"       # standing still
    assert selector.evaluate(cv2.GaussianBlur(scene(2), (41, 41), 0))["reason"] == "blurry"
    assert selector.evaluate(np.zeros((720, 1280, 3), np.uint8))["reason"] == "too dark"
    assert selector.evaluate(GREY_WALL)["reason"] in ("blurry", "nothing to see")
    assert selector.evaluate(scene(2))["reason"] == "kept"                     # new scene
