"""Finds (and if necessary downloads) the three ONNX model files.

    yunet   - face detector            (~0.2 MB)
    sface   - face recognition         (~37 MB)
    ferplus - facial-expression model  (~34 MB)

All three run through OpenCV alone, so there is no TensorFlow or PyTorch to
install. That matters on locked-down company PCs, where such packages are
sometimes blocked by security policy.

Run `python -m satisfaction.models` to fetch everything up front.
"""

import os
import urllib.request
from pathlib import Path

_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"

# key -> (file name, download URL, smallest believable size in bytes)
# The size check catches the tiny "Git LFS pointer" files GitHub sometimes returns.
MODELS = {
    "yunet": ("face_detection_yunet_2023mar.onnx",
              f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx", 100_000),
    "sface": ("face_recognition_sface_2021dec.onnx",
              f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx", 5_000_000),
    "ferplus": ("emotion-ferplus-8.onnx",
                "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/"
                "emotion_ferplus/model/emotion-ferplus-8.onnx", 5_000_000),
}

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "models"


def _search_dirs():
    """Folders checked for an existing model file, most specific first."""
    dirs = []
    if os.environ.get("SATISFACTION_MODELS_DIR"):
        dirs.append(Path(os.environ["SATISFACTION_MODELS_DIR"]))
    dirs += [DEFAULT_DIR, Path.home() / ".restaurant_models", Path.home() / ".deepface" / "weights"]
    return dirs


def _valid(path, min_bytes):
    return path.is_file() and path.stat().st_size >= min_bytes


def model_path(key):
    """Return the path of model `key`, downloading it into ./models if missing."""
    name, url, min_bytes = MODELS[key]
    for folder in _search_dirs():
        if _valid(folder / name, min_bytes):
            return folder / name

    target = Path(os.environ.get("SATISFACTION_MODELS_DIR", DEFAULT_DIR)) / name
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name} (one-off) ...")
        urllib.request.urlretrieve(url, str(target))
    except Exception as exc:
        print(f"Download failed: {exc}")
    if _valid(target, min_bytes):
        return target
    raise RuntimeError(
        f"Model '{name}' is missing.\nDownload it in a browser from:\n  {url}\n"
        f"and save it as:\n  {target}"
    )


if __name__ == "__main__":
    for model_key in MODELS:
        print(f"{model_key:8s} -> {model_path(model_key)}")
