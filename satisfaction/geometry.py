"""Tiny box-geometry helpers shared by the detector and the tracker.

Boxes are always (x1, y1, x2, y2) in pixels.
"""


def iou(a, b):
    """Intersection-over-union of two boxes (0 = no overlap, 1 = identical)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def overlap_min(a, b):
    """Overlap area divided by the *smaller* box.

    Catches the case where a small box sits inside a bigger one (IoU alone
    would call that a poor match).
    """
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / smaller if smaller > 0 else 0.0


def center(box):
    """Centre point (cx, cy) of a box."""
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
