"""Short-term tracking: linking a face in this frame to the same face in the last one.

This is deliberately separate from *recognition*. Tracking answers "is this the
same box as a moment ago?" using position only. Recognition (identity.py)
answers "which person is this?" using the face itself and works across minutes.

Three habits keep the counts honest:
  * a new face must be seen in several recent frames before it is "confirmed"
    (single-frame false alarms never appear or get counted);
  * a lost face is remembered for a few seconds, so turning a head or lifting
    a glass does not create a second person;
  * unconfirmed one-off detections are forgotten almost immediately.
"""

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .geometry import center, iou


@dataclass
class Track:
    key: int                         # internal number, only used by the tracker
    box: tuple                       # smoothed (x1, y1, x2, y2)
    row: np.ndarray                  # latest YuNet row (landmarks for alignment)
    score: float
    born: float                      # video time of first detection
    seen: float                      # video time of latest detection
    recent: deque                    # did we find this face in each of the last N frames?
    confirmed: bool = False
    identity: object = None          # identity.Identity once we know who it is
    embeds: list = field(default_factory=list)   # fingerprints gathered before deciding who it is
    last_embed_t: float = -1e9
    last_emotion_t: float = -1e9
    last_check_t: float = -1e9
    drift_strikes: int = 0


class FaceTracker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tracks = {}
        self._next_key = 1

    def update(self, detections, t):
        """Match this frame's detections to existing tracks, then create/confirm/expire tracks."""
        cfg = self.cfg
        boxes = [d.box for d in detections]

        # Rank every (track, detection) pair by how close they are, then pair greedily.
        pairs = []
        for key, track in self.tracks.items():
            size = max(track.box[2] - track.box[0], track.box[3] - track.box[1], 1.0)
            tcx, tcy = center(track.box)
            for i, box in enumerate(boxes):
                cx, cy = center(box)
                dist = math.hypot(cx - tcx, cy - tcy) / size       # distance in "face widths"
                if dist < 0.8 or iou(track.box, box) > 0.2:
                    pairs.append((dist, key, i))
        pairs.sort()

        used_tracks, used_dets = set(), set()
        for _, key, i in pairs:
            if key in used_tracks or i in used_dets:
                continue
            used_tracks.add(key)
            used_dets.add(i)
            track, det = self.tracks[key], detections[i]
            track.box = tuple(0.4 * old + 0.6 * new for old, new in zip(track.box, det.box))  # light smoothing
            track.row, track.score, track.seen = det.row, det.score, t
            track.recent.append(True)

        for key, track in self.tracks.items():
            if key not in used_tracks:
                track.recent.append(False)

        for i, det in enumerate(detections):                      # anything unmatched is a new face
            if i not in used_dets:
                self.tracks[self._next_key] = Track(
                    key=self._next_key, box=det.box, row=det.row, score=det.score,
                    born=t, seen=t, recent=deque([True], maxlen=cfg.confirm_window))
                self._next_key += 1

        for track in self.tracks.values():
            if not track.confirmed and sum(track.recent) >= cfg.confirm_hits:
                track.confirmed = True

        # Forget faces that have been gone too long (unconfirmed ones go quickly).
        self.tracks = {
            k: tr for k, tr in self.tracks.items()
            if t - tr.seen <= (cfg.max_age_s if tr.confirmed else 0.6)
        }

    def detected_now(self, t):
        """Confirmed tracks that were actually detected in the current frame."""
        return [tr for tr in self.tracks.values() if tr.confirmed and tr.seen == t]

    def on_screen(self, t):
        """Confirmed tracks that should still be drawn (detected just now or a moment ago)."""
        return [tr for tr in self.tracks.values() if tr.confirmed and t - tr.seen <= self.cfg.coast_s]
