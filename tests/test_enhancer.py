import cv2
import numpy as np

from server.app import enhancer, frame_selector
from tests.test_frame_selector import scene
from tests.test_recorder import make_recorder


def dark(img, factor=0.2):
    """Simulate a dark room: every pixel at 20 % of its brightness."""
    return (img.astype(np.float32) * factor).astype(np.uint8)


def noisy(img, sigma=6, seed=0):
    """Simulate camera sensor grain, which is strong in dark rooms."""
    noise = np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def test_dark_frame_gets_brighter_and_more_contrasted():
    before = dark(scene(1))
    after, steps = enhancer.fix_lighting(before)
    assert steps == ["denoised", "brightened"]
    assert enhancer.brightness(after) > 2 * enhancer.brightness(before)
    assert frame_selector.informativeness(after)["contrast"] > frame_selector.informativeness(before)["contrast"]


def test_normal_frame_is_not_touched():
    frame = scene(1)  # average brightness ~130
    after, steps = enhancer.fix_lighting(frame)
    assert steps == [] and after is frame


def test_black_frame_is_not_touched():
    black = np.zeros((720, 1280, 3), np.uint8)  # lens covered: nothing to recover
    assert enhancer.fix_lighting(black)[1] == []


def test_sharpen_raises_sharpness():
    soft = cv2.GaussianBlur(scene(1), (5, 5), 0)
    assert frame_selector.sharpness(enhancer.sharpen(soft)) > frame_selector.sharpness(soft)


def test_dark_frame_is_rescued_only_with_enhancement(tmp_path):
    frame = dark(scene(1))
    without = make_recorder(tmp_path / "off", enhance=False)
    with_enh = make_recorder(tmp_path / "on", enhance=True)
    (tmp_path / "off").mkdir()
    (tmp_path / "on").mkdir()
    assert without.process(frame, 1_700_000_000.0)["keep"] is False
    result = with_enh.process(frame, 1_700_000_000.0)
    assert result["keep"] is True and "brightened" in result["enhanced"]


def test_dark_and_blurry_frame_stays_rejected(tmp_path):
    # Enhancement must not let a shaky frame cheat the blur check.
    shaky_dark = dark(cv2.GaussianBlur(scene(1), (9, 9), 0), 0.3)
    result = make_recorder(tmp_path, enhance=True).process(shaky_dark, 1_700_000_000.0)
    assert result["reason"] == "blurry"


def test_denoise_removes_grain_but_keeps_edges():
    clean = scene(1)
    grainy = noisy(clean)
    denoised = enhancer.denoise(grainy)
    # Grain: the denoised image is closer to the clean one than the grainy image was.
    assert np.abs(denoised.astype(int) - clean).mean() < np.abs(grainy.astype(int) - clean).mean()
    # Edges: unlike a plain blur, the bilateral filter keeps most of the sharpness.
    plain_blur = cv2.GaussianBlur(grainy, (9, 9), 0)
    assert frame_selector.sharpness(denoised) > 2 * frame_selector.sharpness(plain_blur)


def test_sharp_dark_grainy_frame_is_still_rescued(tmp_path):
    result = make_recorder(tmp_path, enhance=True).process(noisy(dark(scene(1), 0.3)), 1_700_000_000.0)
    assert result["keep"] is True


def test_enhanced_frame_keeps_its_original_and_cleanup_removes_both(tmp_path):
    rec = make_recorder(tmp_path, enhance=True)
    rec.process(dark(scene(1)), 1_700_000_000.0)
    assert len(list(tmp_path.glob("*.orig.jpg"))) == 1
    assert rec.recent()[0]["original_url"].endswith(".orig.jpg")
    rec.cleanup(now=1_700_000_000.0 + 31 * 60)
    assert not list(tmp_path.iterdir())
