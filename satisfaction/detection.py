"""Face detection.

We use YuNet (through OpenCV). It is fast enough to run on *every* frame, which
is what stops faces from being missed between samples. Besides the box it also
returns five landmarks (eyes, nose, mouth corners); we reuse those later to
line up faces for recognition and to throw away obvious false alarms.

YuNet returns one row of 15 numbers per face:
    [x, y, w, h,  right_eye(x,y), left_eye(x,y), nose(x,y),
     right_mouth(x,y), left_mouth(x,y),  score]
("right eye" means the person's right eye, which is on the left of the image.)
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import center, iou, overlap_min

# Which columns of a YuNet row are x-coordinates / y-coordinates.
_X_COLS = [0, 4, 6, 8, 10, 12]
_Y_COLS = [1, 5, 7, 9, 11, 13]


@dataclass
class Detection:
    """One detected face, in full-frame pixel coordinates."""
    box: tuple          # (x1, y1, x2, y2)
    score: float        # detector confidence, 0..1
    row: np.ndarray     # the full 15-number YuNet row (landmarks included)


def plausible_landmarks(row):
    """Cheap sanity check: eyes must be above the nose, and the nose above the mouth.

    Reflections, pillars and patterns that fool the detector rarely get this right.
    """
    eyes_y = (row[5] + row[7]) / 2.0
    mouth_y = (row[11] + row[13]) / 2.0
    return eyes_y < row[9] < mouth_y


def yaw_ratio(row):
    """How far the nose sits from the middle of the eyes, relative to eye spacing.

    About 0 for a face looking straight at the camera, larger as the head turns.
    """
    eye_dist = math.hypot(row[4] - row[6], row[5] - row[7])
    if eye_dist < 1e-3:
        return 9.0
    mid_x = (row[4] + row[6]) / 2.0
    return abs(row[8] - mid_x) / eye_dist


def _tile_layout(width, height, n):
    """Overlapping n x n tiles (x, y, w, h). Overlap means a face on a seam is still whole in one tile."""
    tw, th = int(width / n * 1.3), int(height / n * 1.3)
    xs = [int(round(i * (width - tw) / (n - 1))) for i in range(n)]
    ys = [int(round(i * (height - th) / (n - 1))) for i in range(n)]
    return [(x, y, tw, th) for y in ys for x in xs]


class FaceDetector:
    """Finds faces in a frame. Optionally also scans zoomed-in tiles for small, distant faces."""

    def __init__(self, model_file, cfg):
        self.cfg = cfg
        # Let YuNet hand back slightly weaker candidates; we apply our own,
        # stricter checks in _finalise().
        self._yunet = cv2.FaceDetectorYN.create(
            str(model_file), "", (320, 320), max(0.3, cfg.det_threshold - 0.1), 0.3, 5000)

    def detect(self, frame):
        """Return a list of Detection objects for this frame."""
        h, w = frame.shape[:2]
        rows = self._run(frame, 0, 0)
        if self.cfg.tiles > 1:
            for x, y, tw, th in _tile_layout(w, h, self.cfg.tiles):
                rows += self._run(frame[y:y + th, x:x + tw], x, y)
        return self._finalise(rows, w, h)

    def _run(self, img, offset_x, offset_y):
        """Run YuNet on `img` and convert results back to full-frame coordinates."""
        scale = self.cfg.det_scale
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        self._yunet.setInputSize((img.shape[1], img.shape[0]))
        _, faces = self._yunet.detect(img)
        if faces is None:
            return []
        out = []
        for face in faces:
            row = face.astype(np.float32).copy()
            row[_X_COLS] = row[_X_COLS] / scale + offset_x
            row[_Y_COLS] = row[_Y_COLS] / scale + offset_y
            row[2] /= scale
            row[3] /= scale
            out.append(row)
        return out

    def _finalise(self, rows, width, height):
        """Filter weak/odd detections and merge duplicates (same face found twice)."""
        cfg = self.cfg
        candidates = []
        for row in rows:
            x1, y1 = max(0.0, float(row[0])), max(0.0, float(row[1]))
            x2, y2 = min(width - 1.0, float(row[0] + row[2])), min(height - 1.0, float(row[1] + row[3]))
            bw, bh, score = x2 - x1, y2 - y1, float(row[14])
            if score < cfg.det_threshold or bw < cfg.min_face_px or bh < cfg.min_face_px:
                continue
            if bw > 0.6 * width or bh > 0.6 * height or not (0.5 <= bw / bh <= 1.6):
                continue
            if not plausible_landmarks(row):
                continue
            candidates.append(Detection((x1, y1, x2, y2), score, row))

        candidates.sort(key=lambda d: -d.score)       # strongest first, so it wins duplicates
        kept = []
        for det in candidates:
            if all(iou(det.box, k.box) < 0.3 and overlap_min(det.box, k.box) < 0.6 for k in kept):
                kept.append(det)
        return kept


class PersonGate:
    """Optional extra filter: keep a face only if it sits on a detected *person* (YOLOv8).

    Needs `pip install ultralytics`. It removes boxes on empty background, at
    the cost of an extra dependency and some speed.
    """

    def __init__(self, conf=0.35, every=4):
        from ultralytics import YOLO          # imported lazily: only needed when the gate is enabled
        self._model = YOLO("yolov8n.pt")
        self._conf, self._every = conf, every
        self._boxes, self._count = [], 0

    def filter(self, frame, detections):
        if self._count % self._every == 0:    # people move slowly, so refresh only every few frames
            result = self._model.predict(frame, classes=[0], conf=self._conf, imgsz=640, verbose=False)[0]
            self._boxes = [tuple(map(float, b)) for b in result.boxes.xyxy.cpu().numpy().tolist()]
        self._count += 1
        return [d for d in detections if self._on_person(d.box)]

    def _on_person(self, face_box):
        cx, cy = center(face_box)
        for x1, y1, x2, y2 in self._boxes:
            w, h = x2 - x1, y2 - y1
            # A head belongs in the top ~70% of a person's box.
            if x1 - 0.08 * w <= cx <= x2 + 0.08 * w and y1 - 0.08 * h <= cy <= y1 + 0.7 * h:
                return True
        return False
