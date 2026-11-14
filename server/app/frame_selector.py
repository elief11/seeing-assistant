"""Decides which frames are worth keeping (Step 3).

A good frame is:
  1. sharp        -> not blurred by movement          (sharpness, this file)
  2. new          -> different from the last kept one (coming next)
  3. informative  -> contains something useful        (coming next)
"""
import cv2

# All measurements are done on a copy resized to this width, so the scores
# don't depend on the camera resolution, and the maths is faster.
WORK_WIDTH = 640


def _small_gray(frame):
    """Resize to WORK_WIDTH and convert to grey (colour doesn't matter for sharpness)."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (WORK_WIDTH, int(h * WORK_WIDTH / w)))
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def sharpness(frame):
    """How sharp the frame is: the variance of the Laplacian.

    The Laplacian highlights edges (places where brightness changes suddenly).
    A sharp image has many strong edges -> large spread of values -> high variance.
    A blurry image has soft edges     -> values close to 0       -> low variance.
    """
    gray = _small_gray(frame)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
