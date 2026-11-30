"""Everything written to disk besides the video.

For each processed video, in its own output folder:

  timeline.csv    one snapshot every few seconds: who was on screen and their verdict
  identities.csv  one row per distinct person: first/last seen, time on screen, final verdict
  summary.json    headline numbers
  faces/          one photo per person (only with --save-faces)
"""

import csv
import json
from datetime import timedelta
from pathlib import Path

import cv2


class RunReport:
    def __init__(self, out_dir, camera_id, start_dt, save_faces):
        self.out_dir, self.camera_id = Path(out_dir), camera_id
        self.start_dt, self.save_faces = start_dt, save_faces
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._file = open(self.out_dir / "timeline.csv", "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._file)
        self._csv.writerow(["timestamp", "video_time_s", "camera_id", "identity_id",
                            "people_now", "raw_emotion", "satisfaction_status"])

    def log_snapshot(self, t, rows, people_now):
        """`rows` is a list of (identity_id, raw_emotion, status) for the people on screen."""
        stamp = (self.start_dt + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S")
        for identity_id, raw, status in rows:
            self._csv.writerow([stamp, f"{t:.2f}", self.camera_id, identity_id, people_now, raw, status])
        self._file.flush()

    def finish(self, gallery, judge, extra):
        """Write identities.csv, summary.json and (optionally) face photos. Returns the summary dict."""
        self._file.close()
        tally = {"Satisfied": 0, "Neutral": 0, "Dissatisfied": 0, "Unknown": 0}
        faces_dir = self.out_dir / "faces"
        if self.save_faces:
            faces_dir.mkdir(exist_ok=True)

        with open(self.out_dir / "identities.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["identity_id", "first_seen_s", "last_seen_s", "seconds_visible",
                             "frames_visible", "final_status", "locked", "raw_emotion",
                             "recognisable", "face_image"])
            for person in gallery.people.values():
                raw, status = judge.status(person)
                tally[status] += 1
                image_name = ""
                if self.save_faces and person.thumb is not None:
                    image_name = f"faces/ID_{person.id:03d}.jpg"
                    cv2.imwrite(str(self.out_dir / image_name), person.thumb)
                writer.writerow([person.id, f"{person.first_seen:.2f}", f"{person.last_seen:.2f}",
                                 f"{person.visible_s:.1f}", person.frames, status,
                                 person.locked is not None, raw, person.recognisable, image_name])

        summary = {"camera_id": self.camera_id, "unique_customers": len(gallery),
                   "satisfied": tally["Satisfied"], "neutral": tally["Neutral"],
                   "dissatisfied": tally["Dissatisfied"], "undecided": tally["Unknown"], **extra}
        (self.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
