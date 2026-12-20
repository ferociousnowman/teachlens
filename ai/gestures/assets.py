"""Where MediaPipe model files live, and how to download them."""
from __future__ import annotations

import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"

_BASE = "https://storage.googleapis.com/mediapipe-models"
MODEL_FILES: dict[str, tuple[str, str]] = {
    "hand": ("hand_landmarker.task", f"{_BASE}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"),
    "pose": ("pose_landmarker_full.task", f"{_BASE}/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"),
    "gesture": ("gesture_recognizer.task", f"{_BASE}/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task"),
    "holistic": ("holistic_landmarker.task", f"{_BASE}/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task"),
}


def model_path(key: str) -> Path:
    name, _ = MODEL_FILES[key]
    path = MODELS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python -m ai.gestures download-models")
    return path


def download_models(keys: list[str] | None = None, force: bool = False) -> list[Path]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    done = []
    for key in keys or list(MODEL_FILES):
        name, url = MODEL_FILES[key]
        path = MODELS_DIR / name
        if path.exists() and not force:
            print(f"have {name}")
        else:
            tmp = path.with_suffix(".part")
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(path)
        done.append(path)
    return done
