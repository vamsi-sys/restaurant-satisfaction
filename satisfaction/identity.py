"""Who is who: the identity gallery.

Every distinct customer gets an `Identity`. An identity remembers a handful of
face "fingerprints" (embeddings: 128 numbers that describe a face). When a face
shows up we compare its fingerprint with everyone we already know:

  * close enough to someone  -> same person, reuse their ID (even if they left
                                the camera for ten minutes and came back)
  * nobody close             -> new person, new ID

The satisfaction verdict is stored on the identity too, so a locked verdict
survives the person leaving and returning.
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Identity:
    id: int
    first_seen: float                       # video seconds
    last_seen: float
    embeddings: list = field(default_factory=list)     # unit-length fingerprints
    visible_s: float = 0.0                  # total seconds this person was on screen
    frames: int = 0
    # expression history + verdict (managed by verdict.Judge)
    emotions: deque = field(default_factory=lambda: deque(maxlen=5))
    locked: str = None                      # "Satisfied" / "Dissatisfied" once decided for good
    locked_raw: str = None
    candidate: str = None
    streak: int = 0
    # best face photo so far (only kept when save_faces is on)
    thumb: np.ndarray = None
    thumb_quality: float = 0.0

    @property
    def recognisable(self):
        """False for 'anonymous' people whose face was never clear enough to fingerprint."""
        return len(self.embeddings) > 0


def unit(vec):
    """Scale a vector to length 1 so a dot product equals cosine similarity."""
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class IdentityGallery:
    def __init__(self, cfg):
        self.cfg = cfg
        self.people = {}            # id -> Identity
        self._next_id = 1

    def __len__(self):
        return len(self.people)

    def similarity(self, person, emb):
        """Best cosine similarity between `emb` and any fingerprint of `person` (-1 if none)."""
        if not person.embeddings:
            return -1.0
        return max(float(e @ emb) for e in person.embeddings)

    def match(self, emb, exclude=()):
        """Find the known person who best matches `emb`.

        `exclude` holds IDs that are currently on screen in *another* box: one
        person cannot be in two places at once, so those are not candidates.
        Returns (Identity, score), or (None, best_score) if nobody is close enough.
        """
        best, best_score = None, -1.0
        for person in self.people.values():
            if person.id in exclude:
                continue
            score = self.similarity(person, emb)
            if score > best_score:
                best, best_score = person, score
        if best is not None and best_score >= self.cfg.match_threshold:
            return best, best_score
        return None, best_score

    def create(self, emb, t):
        """Register a new person. `emb` may be None for someone we could not fingerprint."""
        person = Identity(id=self._next_id, first_seen=t, last_seen=t,
                          emotions=deque(maxlen=self.cfg.votes))
        if emb is not None:
            person.embeddings.append(emb)
        self.people[person.id] = person
        self._next_id += 1
        return person

    def add_embedding(self, person, emb):
        """Add another fingerprint to `person` if it is useful and trustworthy.

        Useful  = noticeably different from what we already have (new angle or lighting).
        Trusted = still clearly the same person (guards against slowly "drifting" into someone else).
        Returns True if it was added.
        """
        if len(person.embeddings) >= self.cfg.max_embeddings:
            return False
        if person.embeddings:
            centroid = unit(np.mean(person.embeddings, axis=0))
            if float(centroid @ emb) < self.cfg.match_threshold:
                return False
            if self.similarity(person, emb) > 0.9:
                return False
        person.embeddings.append(emb)
        return True
