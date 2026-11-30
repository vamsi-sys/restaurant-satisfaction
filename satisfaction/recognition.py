"""Face recognition: turn a face into a 128-number fingerprint (embedding).

Uses OpenCV's built-in SFace model. The face is first straightened using the
five landmarks from the detector (`alignCrop`), then the network produces the
fingerprint. Two photos of the same person give fingerprints with a high
cosine similarity; different people give a low one.
"""

import cv2
import numpy as np

from .identity import unit


class FaceEmbedder:
    def __init__(self, model_file):
        self._model = cv2.FaceRecognizerSF.create(str(model_file), "")

    def embed(self, frame, row):
        """Fingerprint of the face described by the YuNet `row`, or None if it fails."""
        try:
            aligned = self._model.alignCrop(frame, np.asarray(row, dtype=np.float32))
            vec = self._model.feature(aligned).flatten().astype(np.float32)
        except cv2.error:
            return None
        if not np.all(np.isfinite(vec)):
            return None
        return unit(vec)
