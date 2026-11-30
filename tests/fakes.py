"""Stand-ins for the three neural networks, so the logic can be tested without model files.

The "world" is a plain grey picture with coloured squares: a RED square is
customer A (happy) and a BLUE square is customer B (angry). The fakes read the
colour of the square, which lets the tests check re-recognition and verdicts
deterministically.
"""

import cv2
import numpy as np

from satisfaction.detection import Detection
from satisfaction.identity import unit

RED, BLUE = (0, 0, 255), (255, 0, 0)          # BGR
SIZE = 80


def make_frame(people):
    """people: list of (colour, x, y). Returns a 640x360 BGR frame."""
    frame = np.full((360, 640, 3), 90, np.uint8)
    for colour, x, y in people:
        cv2.rectangle(frame, (x, y), (x + SIZE, y + SIZE), colour, -1)
    return frame


def _yunet_row(x, y, w, h, score=0.9):
    """A YuNet-style row with believable landmarks (eyes above nose above mouth, face front-on)."""
    return np.array([x, y, w, h,
                     x + 0.3 * w, y + 0.35 * h, x + 0.7 * w, y + 0.35 * h,
                     x + 0.5 * w, y + 0.55 * h,
                     x + 0.35 * w, y + 0.75 * h, x + 0.65 * w, y + 0.75 * h, score], np.float32)


class FakeDetector:
    def detect(self, frame):
        found = []
        for colour in (RED, BLUE):
            mask = cv2.inRange(frame, np.array(colour, np.uint8), np.array(colour, np.uint8))
            ys, xs = np.nonzero(mask)
            if len(xs):
                x, y, w, h = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
                found.append(Detection((float(x), float(y), float(x + w), float(y + h)), 0.9, _yunet_row(x, y, w, h)))
        return found


def _colour_at(frame, row):
    cx, cy = int(row[0] + row[2] / 2), int(row[1] + row[3] / 2)
    return tuple(int(v) for v in frame[cy, cx])


class FakeEmbedder:
    def __init__(self):
        self._rng = np.random.default_rng(0)

    def embed(self, frame, row):
        base = np.zeros(16, np.float32)
        base[0 if _colour_at(frame, row) == RED else 1] = 1.0
        return unit(base + 0.05 * self._rng.standard_normal(16).astype(np.float32))


class FakeEmotion:
    def predict(self, crop):
        centre = tuple(int(v) for v in crop[crop.shape[0] // 2, crop.shape[1] // 2])
        if centre == RED:
            return {"happy": 90.0, "neutral": 10.0}
        return {"angry": 80.0, "neutral": 20.0}
