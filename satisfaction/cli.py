"""

Examples
    python -m satisfaction --sources lunch_rush.mp4
    python -m satisfaction --sources cam1.mp4 cam2.mp4 --preset max-recall --save-faces
    python -m satisfaction --sources 0 --show                       (webcam)
    python -m satisfaction --sources rtsp://user:pass@10.0.0.5/s1   (CCTV stream)

Several sources are processed one after another, each into its own output
folder. For several *live* cameras at once, start one process per camera.
"""

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from . import __version__
from .config import PRESETS, Config, apply_preset
from .models import model_path
from .pipeline import Pipeline, run_video
from .video import VideoSource


def build_parser():
    p = argparse.ArgumentParser(
        prog="python -m satisfaction",
        description="Recognise restaurant customers and estimate their satisfaction from video.")
    p.add_argument("--sources", nargs="+", required=True,
                   help="video files, webcam indices (0, 1, ...) or rtsp:// URLs")
    p.add_argument("--output-dir", default="outputs", help="where results are written (default: outputs)")
    p.add_argument("--preset", choices=sorted(PRESETS), default="balanced",
                   help="fast = quickest, max-recall = hunts for small/far faces (slower)")
    p.add_argument("--start", type=float, default=0.0, help="start at this many seconds into each file")
    p.add_argument("--end", type=float, default=None, help="stop at this many seconds into each file")
    p.add_argument("--start-time", default=None,
                   help='clock time of the first frame, "YYYY-MM-DD HH:MM:SS" (default: now)')
    p.add_argument("--show", action="store_true", help="open a live preview window (Q to stop)")
    p.add_argument("--save-faces", action="store_true", help="save one face photo per person (privacy-sensitive)")
    p.add_argument("--two-color", action="store_true", help="count Neutral as Satisfied (green/red only)")
    p.add_argument("--person-gate", action="store_true", help="also require a detected person (needs ultralytics)")
    p.add_argument("--output-width", type=int, default=None, help="shrink the saved video to this width")
    # advanced tuning; leave unset to use the preset values
    p.add_argument("--det-threshold", type=float, default=None, help="face detector confidence")
    p.add_argument("--min-face", type=int, default=None, help="smallest face width in pixels")
    p.add_argument("--tiles", type=int, default=None, help="2 = also scan zoomed tiles for far-away faces")
    p.add_argument("--det-scale", type=float, default=None, help="upsample frames before detection")
    p.add_argument("--match-threshold", type=float, default=None, help="face similarity needed for 'same person'")
    p.add_argument("--lock-after", type=int, default=None, help="readings in a row that lock a verdict (0 = never)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def make_config(args):
    """Preset first, then explicit flags on top."""
    cfg = apply_preset(Config(), args.preset)
    overrides = {
        "det_threshold": args.det_threshold, "min_face_px": args.min_face, "tiles": args.tiles,
        "det_scale": args.det_scale, "match_threshold": args.match_threshold,
        "lock_after": args.lock_after, "output_width": args.output_width,
    }
    cfg = replace(cfg, **{k: v for k, v in overrides.items() if v is not None})
    return replace(cfg, show=args.show, save_faces=args.save_faces, two_color=args.two_color,
                   use_person_gate=args.person_gate)


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = make_config(args)
    start_dt = datetime.strptime(args.start_time, "%Y-%m-%d %H:%M:%S") if args.start_time else datetime.now()

    # Imported here so `--help` works even before OpenCV is installed.
    from .detection import FaceDetector
    from .emotion import EmotionClassifier
    from .recognition import FaceEmbedder

    print("Loading models ...")
    detector = FaceDetector(model_path("yunet"), cfg)
    embedder = FaceEmbedder(model_path("sface"))
    emotion = EmotionClassifier(model_path("ferplus"))

    for number, src in enumerate(args.sources, start=1):
        camera_id = f"CAM_{number:02d}"
        label = Path(src).stem if not src.isdigit() and "://" not in src else f"live{number}"
        out_dir = Path(args.output_dir) / f"{camera_id}_{label}"
        print(f"\n=== {camera_id}: {src}  ->  {out_dir} ===")
        source = VideoSource(src, args.start, args.end)
        pipeline = Pipeline(cfg, detector, embedder, emotion, camera_id)   # fresh gallery per video
        run_video(pipeline, source, out_dir, start_dt)
    return 0
