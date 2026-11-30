import csv
import json

import cv2

from satisfaction.config import Config
from satisfaction.pipeline import Pipeline, run_video
from satisfaction.video import VideoSource
from tests.fakes import BLUE, RED, FakeDetector, FakeEmbedder, FakeEmotion, make_frame

FPS = 25


def scenario():
    """Frames of a short 'restaurant': A (red) and B (blue) sit; A leaves for 8 s; A returns in a new seat."""
    frames = []
    frames += [make_frame([(RED, 100, 100), (BLUE, 300, 120)])] * 100       # 4 s: both present
    frames += [make_frame([(BLUE, 300, 120)])] * 200                        # 8 s: only B (longer than max_age)
    frames += [make_frame([(RED, 450, 150), (BLUE, 300, 120)])] * 100       # 4 s: A is back, elsewhere
    return frames


def make_pipeline(cfg=None):
    return Pipeline(cfg or Config(), FakeDetector(), FakeEmbedder(), FakeEmotion())


def test_person_who_leaves_and_returns_keeps_one_id():
    pipe = make_pipeline()
    last = None
    for i, frame in enumerate(scenario()):
        last = pipe.process_frame(frame, i / FPS)
    assert len(pipe.gallery) == 2                     # not 3: A was recognised on return
    ids_on_screen = sorted(face_id for face_id, _, _ in last.faces)
    assert ids_on_screen == [1, 2]


def test_verdicts_are_locked_per_person():
    pipe = make_pipeline()
    for i, frame in enumerate(scenario()):
        pipe.process_frame(frame, i / FPS)
    verdicts = {p.id: p.locked for p in pipe.gallery.people.values()}
    assert sorted(verdicts.values()) == ["Dissatisfied", "Satisfied"]


def test_empty_video_counts_nobody():
    pipe = make_pipeline()
    for i in range(100):
        result = pipe.process_frame(make_frame([]), i / FPS)
    assert len(pipe.gallery) == 0 and result.counts["total"] == 0


def test_run_video_writes_all_outputs(tmp_path):
    video = tmp_path / "in.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 360))
    for frame in scenario():
        writer.write(frame)
    writer.release()

    out = tmp_path / "out"
    summary = run_video(make_pipeline(), VideoSource(str(video)), out)

    for name in ("annotated.mp4", "timeline.csv", "identities.csv", "summary.json"):
        assert (out / name).is_file(), name
    assert summary["unique_customers"] == 2
    assert json.loads((out / "summary.json").read_text())["frames"] == 400
    with open(out / "identities.csv", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 2
