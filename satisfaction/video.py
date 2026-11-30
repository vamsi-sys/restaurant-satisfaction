"""Video input and output.

Two kinds of input, one interface (`frames()` yields `(frame, seconds)`):

  * FILES are read one frame after another, as fast as the computer can go.
    Nothing is held in memory, so a 3-hour recording works as well as 3 minutes.
    The timestamp comes from the frame number, so it is exact.
  * LIVE sources (webcam index or rtsp:// URL) are read by a background thread
    that keeps only the newest frame. If processing is slower than the camera,
    old frames are dropped instead of piling up (no growing delay).
"""

import threading
import time
from pathlib import Path

import cv2


class VideoSource:
    def __init__(self, source, start_s=0.0, end_s=None):
        text = str(source).strip()
        self.name = text
        self.is_live = text.isdigit() or "://" in text
        if not self.is_live and not Path(text).is_file():
            raise FileNotFoundError(f"Video file not found: {Path(text).resolve()}")

        self.cap = cv2.VideoCapture(int(text) if text.isdigit() else text)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {text}")

        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1.0 < fps < 240.0 else 25.0   # some streams report 0 or nonsense
        self.start_s, self.end_s = start_s, end_s

        self.total_frames = 0                                    # 0 = unknown (live streams)
        if not self.is_live:
            total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            first = int(start_s * self.fps)
            last = min(total, int(end_s * self.fps)) if end_s else total
            self.total_frames = max(0, last - first)

        self._stop = threading.Event()
        self._latest, self._lock = None, threading.Lock()
        if self.is_live:
            threading.Thread(target=self._reader, daemon=True).start()

    def stop(self):
        """Ask the frame loop to finish (used by the Q key)."""
        self._stop.set()

    def close(self):
        self._stop.set()
        time.sleep(0.05)
        self.cap.release()

    def frames(self):
        """Yield (frame, seconds_since_start_of_video)."""
        yield from (self._live_frames() if self.is_live else self._file_frames())

    # ------------------------------------------------------------------ files
    def _file_frames(self):
        index = int(self.start_s * self.fps)
        if index > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        failures = 0
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                failures += 1                    # long CCTV files sometimes contain a damaged frame: tolerate a few
                if failures >= 10:
                    break
                index += 1
                continue
            failures = 0
            t = index / self.fps
            index += 1
            if self.end_s is not None and t > self.end_s:
                break
            yield frame, t

    # ------------------------------------------------------------------- live
    def _reader(self):
        failures = 0
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if ok and frame is not None:
                failures = 0
                with self._lock:
                    self._latest = frame
            else:
                failures += 1
                time.sleep(0.05)
                if failures > 100:               # ~5 seconds of nothing: the stream is gone
                    self._stop.set()

    def _live_frames(self):
        t0 = time.time()
        while not self._stop.is_set():
            with self._lock:
                frame, self._latest = self._latest, None
            if frame is None:
                time.sleep(0.002)
                continue
            yield frame, time.time() - t0


class VideoSink:
    """Writes the annotated video. The file is opened on the first frame, once its size is known."""

    def __init__(self, path, fps, output_width=0):
        self.path, self.fps, self.output_width = Path(path), fps, output_width
        self._writer = None

    def write(self, frame):
        if self.output_width and frame.shape[1] > self.output_width:
            scale = self.output_width / frame.shape[1]
            frame = cv2.resize(frame, (self.output_width, int(frame.shape[0] * scale) // 2 * 2))
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            h, w = frame.shape[:2]
            self._writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        self._writer.write(frame)

    def close(self):
        if self._writer is not None:
            self._writer.release()
