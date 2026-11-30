"""All tunable settings live here, in one place.

Nothing else in the code base hard-codes a threshold, so tuning the system
means editing a value here or passing the matching command-line flag.
All durations are in *video* seconds (frame number / fps), not wall-clock
time, so results are identical whether a file is processed fast or slowly.
"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    # ---- face detection -------------------------------------------------
    det_threshold: float = 0.70    # YuNet confidence needed to accept a face
    min_face_px: int = 28          # ignore faces narrower than this (too tiny to read)
    det_scale: float = 1.0         # >1 upsamples frames before detection (finds smaller faces, slower)
    tiles: int = 1                 # 2 = also scan a 2x2 grid of zoomed-in tiles (finds far-away faces)
    use_person_gate: bool = False  # optional YOLO check: a face must sit on a detected person

    # ---- short-term tracking (frame to frame) ---------------------------
    confirm_hits: int = 6          # a face must be found in this many...
    confirm_window: int = 10       # ...of the last N frames before it counts
    max_age_s: float = 3.0         # keep a lost face this long so a head-turn doesn't create a new person
    coast_s: float = 0.4           # keep drawing a box this long after the last detection

    # ---- face recognition (who is this?) --------------------------------
    match_threshold: float = 0.363   # cosine similarity needed to call two faces the same person (OpenCV's recommended value)
    min_embed_face_px: int = 48      # faces narrower than this are too small to recognise reliably
    max_yaw_ratio: float = 0.45      # skip strongly turned heads when computing a face "fingerprint"
    embed_interval_s: float = 0.4    # seconds between fingerprint samples for a new face
    embed_samples: int = 3           # fingerprints averaged before deciding who a new face is
    identity_wait_s: float = 3.0     # give up waiting for a good fingerprint after this long
    max_embeddings: int = 8          # fingerprints remembered per person
    refine_interval_s: float = 2.0   # how often a known person's fingerprints are checked/extended
    drift_threshold: float = 0.20    # if a tracked face stops resembling its person, re-identify it

    # ---- expression + verdict -------------------------------------------
    emotion_interval_s: float = 0.3  # seconds between expression readings per person
    votes: int = 5                   # readings averaged to smooth out flicker
    sat_share: float = 0.35          # share of "happy" needed to call someone Satisfied
    dis_share: float = 0.55          # share of negative emotion needed to call someone Dissatisfied
    lock_after: int = 3              # consecutive clear readings that lock a verdict for good (0 = never lock)
    two_color: bool = False          # treat Neutral as Satisfied (only green / red boxes)

    # ---- output ---------------------------------------------------------
    log_interval_s: float = 2.0      # one timeline snapshot every N video seconds
    save_faces: bool = False         # save one face photo per person (privacy-sensitive, off by default)
    output_width: int = 0            # >0 shrinks the saved video to this width (smaller files)
    show: bool = False               # open a live preview window


# Quick "speed vs. recall" switches. The default (balanced) is Config() itself.
PRESETS = {
    "fast": dict(det_threshold=0.75),
    "balanced": dict(),
    "max-recall": dict(det_threshold=0.55, min_face_px=20, tiles=2, confirm_hits=4, confirm_window=8),
}


def apply_preset(cfg, name):
    """Return a copy of `cfg` with the named preset applied."""
    return replace(cfg, **PRESETS[name])
