import cv2
import numpy as np

from server.app import frame_selector


def checkerboard():
    """A synthetic sharp image: black and white squares with hard edges."""
    tile = np.kron([[0, 255] * 8, [255, 0] * 8] * 4, np.ones((40, 40)))
    gray = tile.astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def test_blur_lowers_sharpness():
    sharp = checkerboard()
    blurry = cv2.GaussianBlur(sharp, (31, 31), 0)  # simulate a shaky camera
    assert frame_selector.sharpness(sharp) > 10 * frame_selector.sharpness(blurry)


def test_plain_image_has_zero_sharpness():
    grey_wall = np.full((720, 1280, 3), 128, np.uint8)  # no edges at all
    assert frame_selector.sharpness(grey_wall) == 0
