import random

import numpy as np

from satisfaction.config import Config
from satisfaction.detection import Detection
from satisfaction.tracking import FaceTracker

DT = 0.04   # 25 fps


def det(x=100, y=100, size=80):
    return Detection((x, y, x + size, y + size), 0.9, np.zeros(15, np.float32))


def test_face_needs_repeated_detections_to_be_confirmed():
    tracker = FaceTracker(Config())
    for i in range(5):
        tracker.update([det()], i * DT)
    assert tracker.detected_now(4 * DT) == []          # only 5 hits so far (needs 6)
    tracker.update([det()], 5 * DT)
    assert len(tracker.detected_now(5 * DT)) == 1


def test_one_frame_ghost_never_appears():
    tracker = FaceTracker(Config())
    tracker.update([det(500, 200)], 0.0)
    for i in range(1, 30):
        tracker.update([], i * DT)
    assert tracker.tracks == {}


def test_flickering_detector_still_means_one_person():
    random.seed(3)
    tracker = FaceTracker(Config())
    keys = set()
    for i in range(300):
        found = [det(100 + random.randint(-4, 4), 100 + random.randint(-4, 4))] if random.random() > 0.3 else []
        tracker.update(found, i * DT)
        keys.update(tracker.tracks)
    assert len(keys) == 1


def test_short_gap_keeps_the_track_long_gap_drops_it():
    cfg = Config()
    tracker = FaceTracker(cfg)
    for i in range(20):
        tracker.update([det()], i * DT)
    tracker.update([], 2.0)                      # about 1.2 s later, still remembered
    assert len(tracker.tracks) == 1
    tracker.update([], 6.0)                      # well beyond max_age_s
    assert tracker.tracks == {}


def test_two_neighbouring_faces_stay_separate():
    tracker = FaceTracker(Config())
    for i in range(30):
        tracker.update([det(100, 100), det(260, 100)], i * DT)
    assert len(tracker.tracks) == 2
