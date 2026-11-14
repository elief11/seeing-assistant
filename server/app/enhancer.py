"""Improves poor frames before analysis (Step 4, bonus).

Two problems, two fixes, applied at different moments on purpose:

  1. Dark frames  -> fix_lighting()  BEFORE the frame selector decides.
     A dark photo has weak edges and low contrast, so without this fix the
     selector would wrongly throw it away as "blurry" or "nothing to see".
     Method: contrast stretch + denoise (bilateral) + gamma + CLAHE.

  2. Soft frames  -> sharpen()       AFTER the selector decided to keep the frame.
     Sharpening raises the sharpness score, so doing it before the decision
     would let blurry frames cheat the blur check. Done after, it only helps
     OCR read the text more clearly.
     Method: unsharp mask.

Motion blur from strong shaking can't really be undone; those frames stay rejected.
"""
import math

import cv2
import numpy as np

from . import config

# A frame darker than this (mean grey level) is too dark to contain anything: don't try.
NOTHING_THERE_LEVEL = 10


def brightness(frame):
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())


def denoise(frame):
    """Bilateral filter: smooths the camera's grain but keeps real edges.

    It averages each pixel only with neighbours of a similar colour, so flat
    areas (where the grain lives) get smoothed, while the border between a door
    and a wall stays sharp. Without this, brightening a dark frame also
    amplifies the grain, and the grain looks like "sharp detail" to the blur check.

    It runs AFTER the contrast stretch: in a dark frame a real edge is only a small
    brightness difference, so the filter couldn't tell it from grain. Once stretched,
    real edges are big differences and the grain is still a small one.
    """
    return cv2.bilateralFilter(frame, 9, 40, 9)


def stretch_contrast(frame, low_pct=1, high_pct=99):
    """Linear contrast stretch: map the darkest 1 % .. brightest 1 % to 0 .. 255.

    A dark photo uses only a narrow band of grey levels (e.g. 0-50 out of 0-255).
    Stretching spreads that band over the full range again. Percentiles instead of
    min/max, so one bright lamp pixel doesn't stop the stretch.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray, (low_pct, high_pct))
    if high - low < 1:
        return frame  # a single flat colour: nothing to stretch
    scale = 255 / (high - low)
    return cv2.convertScaleAbs(frame, alpha=scale, beta=-low * scale)


def gamma_correct(frame, gamma):
    """out = 255 * (in / 255) ** gamma. gamma < 1 brightens the dark parts most."""
    table = np.array([255 * (i / 255) ** gamma for i in range(256)]).clip(0, 255).astype(np.uint8)
    return cv2.LUT(frame, table)  # LUT = look-up table: 256 values computed once, applied to every pixel


def clahe(frame, clip_limit=2.0, tiles=8):
    """Contrast Limited Adaptive Histogram Equalization on the lightness only.

    The image is cut into 8x8 tiles and the contrast is stretched inside each tile,
    so a dark corner gets brighter without burning the already bright window.
    "Contrast limited" (clip_limit) stops it from amplifying noise too much.
    Working on L of the LAB colour space changes lightness without changing colours.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def fix_lighting(frame):
    """Brighten a dark frame. Returns (frame, list of steps applied).

    1. contrast stretch : use the full 0-255 range again (global)
    2. denoise          : remove grain before it is amplified more (edge-preserving)
    3. gamma correction : if it is still dark, lift the shadows (global)
    4. CLAHE            : bring out details in each region (local)
    """
    level = brightness(frame)
    if level >= config.DARK_LEVEL or level < NOTHING_THERE_LEVEL:
        return frame, []
    out = denoise(stretch_contrast(frame))
    level = brightness(out)
    if level < 100:
        # Choose gamma so the average grey level moves to about the middle (128).
        gamma = min(max(math.log(0.5) / math.log(level / 255), 0.3), 1.0)
        out = gamma_correct(out, gamma)
    return clahe(out), ["denoised", "brightened"]


def sharpen(frame, amount=None):
    """Unsharp mask: original + amount * (original - blurred copy).

    (original - blurred) contains only the fine details (edges). Adding a bit
    more of it back makes the edges stand out, e.g. the letters on a sign.
    """
    amount = config.SHARPEN_AMOUNT if amount is None else amount
    blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=2)
    return cv2.addWeighted(frame, 1 + amount, blurred, -amount, 0)
