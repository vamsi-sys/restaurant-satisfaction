"""Turning expression readings into a satisfaction verdict.

Three possible verdicts: Satisfied, Neutral, Dissatisfied (plus "Unknown" while
we have too little data). One noisy frame must not decide anything, so:

  1. readings are averaged over the last few samples, and
  2. once a person looks clearly Satisfied or Dissatisfied several times in a
     row, the verdict is LOCKED for good and no longer re-analysed.

This file is pure logic (no OpenCV), which keeps it easy to unit-test.
"""

from .emotion import CLASS_OF


class Judge:
    def __init__(self, cfg):
        self.cfg = cfg

    def update(self, person, emotions):
        """Record a new expression reading for `person` and lock the verdict if it is clear."""
        if person.locked is not None:
            return
        person.emotions.append(emotions)
        if self.cfg.lock_after <= 0 or len(person.emotions) < 2:
            return
        raw, status = self._evaluate(person)
        if status in ("Satisfied", "Dissatisfied"):
            if person.candidate == status:
                person.streak += 1
            else:
                person.candidate, person.streak = status, 1
            if person.streak >= self.cfg.lock_after:
                person.locked, person.locked_raw = status, raw
        else:                                   # Neutral breaks the streak
            person.candidate, person.streak = None, 0

    def status(self, person):
        """Return (dominant expression, verdict) for `person` right now."""
        if person.locked is not None:
            return person.locked_raw, person.locked
        if len(person.emotions) < 2:
            return "-", "Unknown"
        raw, status = self._evaluate(person)
        if self.cfg.two_color and status == "Neutral":
            status = "Satisfied"
        return raw, status

    def _evaluate(self, person):
        """Average the recent readings and group them into the three verdicts."""
        totals = {}
        for reading in person.emotions:
            for name, pct in reading.items():
                totals[name] = totals.get(name, 0.0) + pct
        raw = max(totals, key=totals.get)
        groups = {"Satisfied": 0.0, "Neutral": 0.0, "Dissatisfied": 0.0}
        for name, pct in totals.items():
            groups[CLASS_OF.get(name, "Neutral")] += pct
        total = sum(groups.values()) or 1.0
        if groups["Dissatisfied"] / total >= self.cfg.dis_share:
            return raw, "Dissatisfied"
        if groups["Satisfied"] / total >= self.cfg.sat_share:
            return raw, "Satisfied"
        return raw, "Neutral"
