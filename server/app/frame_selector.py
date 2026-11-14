"""Decides which frames are worth keeping (Step 3).

A good frame is:
  1. sharp        -> not blurred by movement          (sharpness)
  2. informative  -> not black, not a blank wall      (informativeness)
  3. new          -> different from the last kept one (dhash + hamming)

The phone sends 15 frames per second; keeping all of them would fill the
database with blurry copies of the same scene. FrameSelector.evaluate() returns
every score (shown on the dashboard) and the final keep / reject decision.
"""
import cv2
import numpy as np

from . import config

# All measurements are done on a copy resized to this width, so the scores
# don't depend on the camera resolution, and the maths is faster.
WORK_WIDTH = 640


def _small_gray(frame):
    """Shrink to WORK_WIDTH (never enlarge) and convert to grey (colour doesn't matter here).

    Never enlarge: when Wi-Fi is weak the phone lowers its resolution (e.g. 360 px
    wide), and enlarging that to 640 px would blur it and make every frame "blurry".
    """
    h, w = frame.shape[:2]
    if w > WORK_WIDTH:
        frame = cv2.resize(frame, (WORK_WIDTH, int(h * WORK_WIDTH / w)))
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


# --- 1. Sharp -----------------------------------------------------------------

def sharpness(frame):
    """How sharp the frame is: the variance of the Laplacian.

    The Laplacian highlights edges (places where brightness changes suddenly).
    A sharp image has many strong edges -> large spread of values -> high variance.
    A blurry image has soft edges     -> values close to 0       -> low variance.
    """
    gray = _small_gray(frame)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# --- 2. Informative -------------------------------------------------------------

def informativeness(frame):
    """Cheap measures of "is there anything to see?".

    brightness   : mean grey level, 0 (black) .. 255 (white)
    contrast     : standard deviation of grey levels (0 = one flat colour)
    edge_density : fraction of pixels that are edges (Canny edge detector)

    Step 5 adds the stronger signals: "contains text" (OCR) and "contains objects".
    """
    gray = _small_gray(frame)
    edges = cv2.Canny(gray, 100, 200)
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "edge_density": float(np.count_nonzero(edges) / edges.size),
    }


# --- 3. New ---------------------------------------------------------------------

def dhash(frame, size=8):
    """64-bit fingerprint of the image (difference hash).

    Shrink to 9x8 grey pixels, then for each pixel ask "is it brighter than its
    right neighbour?" -> 8 x 8 = 64 yes/no answers = 64 bits. Similar images give
    almost the same bits, even if brightness or size changes slightly.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return sum(1 << i for i, bit in enumerate(bits) if bit)


def hamming(a, b):
    """Number of bits that differ between two fingerprints (0 = same image)."""
    return (a ^ b).bit_count()


# --- Decision -------------------------------------------------------------------

class FrameSelector:
    """Remembers the last kept frame and judges each new frame against the cutoffs."""

    def __init__(self):
        self.last_kept_hash = None

    def evaluate(self, frame):
        info = informativeness(frame)
        sharp = sharpness(frame)
        fingerprint = dhash(frame)
        novelty = 64 if self.last_kept_hash is None else hamming(fingerprint, self.last_kept_hash)

        # Checked from cheapest to explain to most specific; the first failure is the reason.
        if info["brightness"] < config.BRIGHTNESS_MIN:
            reason = "too dark"
        elif info["brightness"] > config.BRIGHTNESS_MAX:
            reason = "too bright"
        elif sharp < config.SHARPNESS_MIN:
            reason = "blurry"
        elif info["contrast"] < config.CONTRAST_MIN or info["edge_density"] < config.EDGE_DENSITY_MIN:
            reason = "nothing to see"
        elif novelty < config.NOVELTY_MIN_BITS:
            reason = "same as last saved"
        else:
            reason = "kept"

        keep = reason == "kept"
        if keep:
            self.last_kept_hash = fingerprint
        return {
            "keep": keep,
            "reason": reason,
            "sharpness": round(sharp, 1),
            "novelty_bits": novelty,
            "brightness": round(info["brightness"], 1),
            "contrast": round(info["contrast"], 1),
            "edge_density": round(info["edge_density"], 4),
            "dhash": f"{fingerprint:016x}",
        }
