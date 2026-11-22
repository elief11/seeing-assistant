"""Draw the app icon (an eye with sound waves) in the sizes phones ask for.

Run from the project folder:  python scripts/make_icons.py
"""
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "mobile" / "icons"
YELLOW = (0, 212, 255)   # OpenCV colours are BGR: this is #ffd400, the camera button's colour
BLACK = (17, 17, 17)


def draw(size):
    s = size / 512  # everything is designed on a 512 px canvas, then scaled
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = YELLOW
    centre = (int(210 * s), int(256 * s))
    # Eye: an almond shape (two arcs), the iris and the pupil.
    cv2.ellipse(img, centre, (int(150 * s), int(95 * s)), 0, 0, 360, BLACK, -1, cv2.LINE_AA)
    cv2.ellipse(img, centre, (int(130 * s), int(78 * s)), 0, 0, 360, YELLOW, -1, cv2.LINE_AA)
    cv2.circle(img, centre, int(58 * s), BLACK, -1, cv2.LINE_AA)
    cv2.circle(img, (int(228 * s), int(238 * s)), int(16 * s), YELLOW, -1, cv2.LINE_AA)  # light reflection
    # Sound waves on the right: the assistant speaks.
    for r in (60, 100, 140):
        cv2.ellipse(img, (int(330 * s), int(256 * s)), (int(r * s), int(r * s)), 0, -40, 40, BLACK,
                    max(2, int(18 * s)), cv2.LINE_AA)
    return img


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for size in (192, 512):
        cv2.imwrite(str(OUT / f"icon-{size}.png"), draw(size))
    print("Icons written to", OUT)
