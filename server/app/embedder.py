"""Turns images and sentences into "meaning" vectors (Step 6, search by meaning).

CLIP-style models have two parts trained together on hundreds of millions of
(image, caption) pairs: an image encoder and a text encoder. Both output a vector
of 512 numbers, and the training makes an image and a sentence that describe the
same thing point in the same direction. So to find "a pharmacy", we encode the
sentence and look for stored image vectors pointing the same way (cosine similarity),
even if no text was read and no object was detected in those frames.

Model: MobileCLIP2-S0 (Apple, 2025), the smallest CLIP in OpenCLIP: ~300 MB, an image
encoded in tens of milliseconds on a laptop CPU. Its text encoder understands English;
in Step 7 the assistant turns French or Arabic questions into an English search query.
"""
import threading

import cv2
import numpy as np

from . import config


class Embedder:
    MODEL = "MobileCLIP2-S0"
    PRETRAINED = "dfndr2b"   # the training run these weights come from (OpenCLIP's name for it)
    # Stored with every vector. Vectors made with the old, wrong image preparation are
    # recognised by their different label and recomputed (they gave 12 % search precision).
    MODEL_ID = "MobileCLIP2-S0/official-preprocessing"

    def __init__(self, weights_path=None):
        self.weights_path = weights_path or config.BASE_DIR / "models" / "clip" / "MobileCLIP2-S0.safetensors"
        self._model = None
        self._lock = threading.Lock()  # used by the web server (queries) and the analysis thread (images)

    def available(self):
        """True once the model file is fully downloaded."""
        return self.weights_path.exists() and self.weights_path.stat().st_size == config.CLIP_WEIGHTS_SIZE

    def download_percent(self):
        """How much of the model file is downloaded (shown on the dashboard)."""
        size = self.weights_path.stat().st_size if self.weights_path.exists() else 0
        return round(100 * size / config.CLIP_WEIGHTS_SIZE)

    def _load(self):
        if self._model is not None:
            return
        import open_clip  # imported here: only load PyTorch models when they are needed
        import torch
        from PIL import Image  # noqa: F401  (needed by the preprocessing transforms)

        # Loading the weights from a file, OpenCLIP doesn't know how this model's images must be
        # prepared and falls back to OpenAI CLIP's normalisation. MobileCLIP2 was trained WITHOUT
        # normalisation (mean 0, std 1): with the wrong one every image looked strange to it and all
        # similarities were ~0.1 ("a laptop" scored the same as "a pharmacy"). So use the official settings.
        official = open_clip.get_pretrained_cfg(self.MODEL, self.PRETRAINED)
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.MODEL, pretrained=str(self.weights_path),
            image_mean=official["mean"], image_std=official["std"],
            image_interpolation=official["interpolation"], image_resize_mode=official["resize_mode"])
        model.eval()
        self._torch = torch
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self.MODEL)
        self._model = model

    def image(self, bgr_image):
        """512-number vector of an OpenCV image, normalised to length 1."""
        from PIL import Image

        with self._lock:
            self._load()
            rgb = Image.fromarray(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB))
            with self._torch.no_grad():
                v = self._model.encode_image(self._preprocess(rgb).unsqueeze(0))[0]
        return _normalise(v.numpy())

    def text(self, sentence):
        """512-number vector of a sentence, normalised to length 1."""
        with self._lock:
            self._load()
            with self._torch.no_grad():
                v = self._model.encode_text(self._tokenizer([sentence]))[0]
        return _normalise(v.numpy())


def _normalise(v):
    v = np.asarray(v, np.float32)
    return v / (np.linalg.norm(v) + 1e-8)
