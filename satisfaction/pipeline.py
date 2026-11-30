"""The orchestrator: detect -> track -> recognise -> read expression -> judge -> draw -> log.

`Pipeline.process_frame()` handles ONE frame and knows nothing about files, so
it can be unit-tested with fake models. `run_video()` wraps it with the I/O
(reading, writing, progress, reports).

How one frame flows through:

  1. FaceDetector      finds every face (every frame, so none slip through between samples)
  2. FaceTracker       links boxes to the previous frame; only faces seen repeatedly are "confirmed"
  3. identity step     a new face collects a few fingerprints, then is matched against the gallery:
                       known person -> reuse their ID, otherwise -> new ID
  4. expression step   each unlocked person is read every ~0.3 s; the Judge may lock the verdict
  5. overlay + report  coloured boxes, summary panel, CSV snapshots
"""

import time
from dataclasses import dataclass
from datetime import datetime

import cv2
import numpy as np

from .detection import PersonGate, yaw_ratio
from .emotion import crop_face
from .identity import IdentityGallery, unit
from .overlay import draw_faces, draw_summary
from .report import RunReport
from .tracking import FaceTracker
from .verdict import Judge
from .video import VideoSink


@dataclass
class FrameResult:
    """What process_frame() found in one frame (used for drawing and logging)."""
    faces: list      # (identity_id or None, box, status)
    rows: list       # (identity_id, raw_emotion, status), only for faces whose identity is known
    counts: dict     # people now + per-verdict counts


class Pipeline:
    def __init__(self, cfg, detector, embedder, emotion, camera_id="CAM_01"):
        self.cfg, self.camera_id = cfg, camera_id
        self.detector, self.embedder, self.emotion = detector, embedder, emotion
        self.gate = PersonGate() if cfg.use_person_gate else None
        self.tracker = FaceTracker(cfg)
        self.gallery = IdentityGallery(cfg)
        self.judge = Judge(cfg)
        self._prev_t = None

    # ------------------------------------------------------------ one frame
    def process_frame(self, frame, t):
        cfg = self.cfg
        detections = self.detector.detect(frame)
        if self.gate is not None:
            detections = self.gate.filter(frame, detections)
        self.tracker.update(detections, t)

        dt = 0.0 if self._prev_t is None else max(0.0, t - self._prev_t)
        self._prev_t = t

        for track in self.tracker.detected_now(t):
            if track.identity is None:
                self._identify(track, frame, t)
            else:
                self._maintain_identity(track, frame, t)
            self._read_expression(track, frame, t)

        faces, rows = [], []
        counts = {"total": 0, "Satisfied": 0, "Neutral": 0, "Dissatisfied": 0}
        for track in self.tracker.on_screen(t):
            person = track.identity
            if person is None:
                faces.append((None, track.box, "Unknown"))
            else:
                raw, status = self.judge.status(person)
                faces.append((person.id, track.box, status))
                rows.append((person.id, raw, status))
                person.last_seen = t
                person.visible_s += dt
                person.frames += 1
                if cfg.save_faces and track.seen == t:
                    self._update_thumbnail(person, track, frame)
            counts["total"] += 1
            status = faces[-1][2]
            if status in counts:
                counts[status] += 1
        return FrameResult(faces, rows, counts)

    # ----------------------------------------------------- recognition steps
    def _good_for_fingerprint(self, track):
        """Is this face big enough and facing the camera enough to recognise reliably?"""
        width = track.box[2] - track.box[0]
        return (width >= self.cfg.min_embed_face_px
                and yaw_ratio(track.row) <= self.cfg.max_yaw_ratio
                and track.score >= 0.75)

    def _identify(self, track, frame, t):
        """A new face: gather a few fingerprints, then decide who it is."""
        cfg = self.cfg
        if t - track.last_embed_t >= cfg.embed_interval_s and self._good_for_fingerprint(track):
            vec = self.embedder.embed(frame, track.row)
            track.last_embed_t = t
            if vec is not None:
                track.embeds.append(vec)

        enough = len(track.embeds) >= cfg.embed_samples
        out_of_patience = t - track.born >= cfg.identity_wait_s
        if not (enough or out_of_patience):
            return

        if track.embeds:
            average = unit(np.mean(track.embeds, axis=0))
            elsewhere = {o.identity.id for o in self.tracker.tracks.values()
                         if o is not track and o.identity is not None and t - o.seen < 1.0}
            person, _ = self.gallery.match(average, exclude=elsewhere)
            track.identity = person or self.gallery.create(average, t)
        else:
            # Never got a clear face (too small / turned away). Still count them, as an
            # "anonymous" person who cannot be re-recognised later.
            track.identity = self.gallery.create(None, t)
        track.embeds.clear()

    def _maintain_identity(self, track, frame, t):
        """Occasionally re-check a known face: enrich its fingerprints, or detect a mix-up."""
        cfg = self.cfg
        if t - track.last_check_t < cfg.refine_interval_s or not self._good_for_fingerprint(track):
            return
        track.last_check_t = t
        vec = self.embedder.embed(frame, track.row)
        if vec is None:
            return

        person = track.identity
        if person.recognisable and self.gallery.similarity(person, vec) < cfg.drift_threshold:
            # This box no longer looks like "its" person (someone swapped seats, say).
            # Two strikes in a row before we act, to avoid reacting to one bad frame.
            track.drift_strikes += 1
            if track.drift_strikes >= 2:
                track.identity, track.embeds, track.born, track.drift_strikes = None, [], t, 0
        else:
            track.drift_strikes = 0
            self.gallery.add_embedding(person, vec)

    # ---------------------------------------------------------- expression
    def _read_expression(self, track, frame, t):
        person = track.identity
        if person is None or person.locked is not None:
            return                                           # unknown yet, or verdict already final
        if t - track.last_emotion_t < self.cfg.emotion_interval_s:
            return
        crop = crop_face(frame, track.box)
        if crop is None:
            return
        track.last_emotion_t = t
        self.judge.update(person, self.emotion.predict(crop))

    def _update_thumbnail(self, person, track, frame):
        """Keep the largest, most front-facing photo of each person."""
        width = track.box[2] - track.box[0]
        quality = width * max(0.1, 1.0 - yaw_ratio(track.row))
        if quality > person.thumb_quality:
            crop = crop_face(frame, track.box, margin=0.25)
            if crop is not None:
                person.thumb, person.thumb_quality = crop.copy(), quality


# ====================================================================== run a video
def run_video(pipeline, source, out_dir, start_dt=None, progress_every_s=5.0):
    """Process one VideoSource from start to finish. Returns the summary dict."""
    cfg = pipeline.cfg
    start_dt = start_dt or datetime.now()
    sink = VideoSink(f"{out_dir}/annotated.mp4", source.fps, cfg.output_width)
    report = RunReport(out_dir, pipeline.camera_id, start_dt, cfg.save_faces)

    wall_start = last_print = time.time()
    next_log_t, frames_done, last_t = 0.0, 0, 0.0
    try:
        for frame, t in source.frames():
            result = pipeline.process_frame(frame, t)
            draw_faces(frame, result.faces)
            draw_summary(frame, pipeline.camera_id, result.counts, len(pipeline.gallery))
            sink.write(frame)

            if t >= next_log_t:
                report.log_snapshot(t, result.rows, result.counts["total"])
                next_log_t = t + cfg.log_interval_s
            if cfg.show and _show(frame, source):
                break

            frames_done, last_t = frames_done + 1, t
            if time.time() - last_print >= progress_every_s:
                last_print = time.time()
                _print_progress(frames_done, source.total_frames, wall_start, result.counts, len(pipeline.gallery))
    finally:
        sink.close()                      # always finish the video file, even after Ctrl+C
        source.close()
        if cfg.show:
            cv2.destroyAllWindows()

    elapsed = time.time() - wall_start
    summary = report.finish(pipeline.gallery, pipeline.judge, {
        "video": source.name, "frames": frames_done, "video_seconds": round(last_t, 1),
        "processing_seconds": round(elapsed, 1)})
    print(f"Done: {frames_done} frames in {elapsed:.0f}s  |  "
          f"{summary['unique_customers']} unique customers  |  "
          f"{summary['satisfied']} satisfied, {summary['neutral']} neutral, "
          f"{summary['dissatisfied']} dissatisfied, {summary['undecided']} undecided")
    return summary


def _show(frame, source):
    """Preview window. Returns True when the user presses Q or ESC."""
    view = frame
    if frame.shape[1] > 1280:
        view = cv2.resize(frame, None, fx=1280 / frame.shape[1], fy=1280 / frame.shape[1])
    cv2.imshow("Customer satisfaction (Q to stop)", view)
    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
        source.stop()
        return True
    return False


def _print_progress(done, total, wall_start, counts, unique):
    elapsed = max(time.time() - wall_start, 1e-6)
    fps = done / elapsed
    if total:
        eta = (total - done) / fps if fps else 0
        print(f"[{100.0 * done / total:5.1f}%] frame {done}/{total} | {fps:5.1f} fps | "
              f"ETA {int(eta // 60)}m{int(eta % 60):02d}s | on screen {counts['total']} | unique {unique}")
    else:
        print(f"frame {done} | {fps:5.1f} fps | on screen {counts['total']} | unique {unique}")
