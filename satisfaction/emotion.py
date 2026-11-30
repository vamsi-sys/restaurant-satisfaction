"""Facial-expression reading with the FER+ model (run through OpenCV).

FER+ looks at a small grey-scale face crop and returns a score for eight
expressions. We keep the percentages and let verdict.py decide what they mean.
"""

import cv2
import numpy as np

# Order of FER+'s output neurons.
LABELS = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear", "contempt"]

# How each expression counts towards the three satisfaction groups.
CLASS_OF = {
    "happy": "Satisfied",
    "neutral": "Neutral",
    "surprise": "Neutral",
    "sad": "Dissatisfied",
    "angry": "Dissatisfied",
    "disgust": "Dissatisfied",
    "fear": "Dissatisfied",
}


def crop_face(frame, box, margin=0.15):
    """Cut a face (plus a little margin) out of the frame. Returns None if it is too small."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    pad = margin * max(x2 - x1, y2 - y1)
    cx1, cy1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
    cx2, cy2 = int(min(w, x2 + pad)), int(min(h, y2 + pad))
    if cx2 - cx1 < 16 or cy2 - cy1 < 16:
        return None
    return frame[cy1:cy2, cx1:cx2]


class EmotionClassifier:
    def __init__(self, model_file):
        self._net = cv2.dnn.readNetFromONNX(str(model_file))

    def predict(self, crop):
        """Return {expression: percent} for a BGR face crop."""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blob = cv2.resize(gray, (64, 64)).astype(np.float32).reshape(1, 1, 64, 64)
        self._net.setInput(blob)
        scores = self._net.forward().flatten()
        probs = np.exp(scores - scores.max())           # softmax -> probabilities
        probs = 100.0 * probs / probs.sum()
        result = {name: float(p) for name, p in zip(LABELS, probs)}
        result["neutral"] += result.pop("contempt")     # 'contempt' is rare; fold it into neutral
        return result
