from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

IMAGES = ROOT / "tests" / "fixtures" / "images"
IMAGE_URLS = {
    "thumbs_up": "https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/thumbs_up.jpg",
    "thumbs_down": "https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/thumbs_down.jpg",
    "pointing_up": "https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/pointing_up.jpg",
    "victory": "https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/victory.jpg",
}
MODELS = ROOT / "models"


def _image(name: str) -> Path:
    path = IMAGES / f"{name}.jpg"
    if not path.exists():
        IMAGES.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(IMAGE_URLS[name], path)
        except OSError as exc:
            pytest.skip(f"cannot download sample image {name}: {exc}")
    return path


@pytest.fixture(scope="session")
def sample_images() -> dict[str, Path]:
    if not (MODELS / "hand_landmarker.task").exists():
        pytest.skip("MediaPipe models missing: run python -m ai.gestures download-models")
    return {name: _image(name) for name in IMAGE_URLS}


def letterbox(img: np.ndarray, size: int = 640) -> np.ndarray:
    h, w = img.shape[:2]
    s = size / max(h, w)
    resized = cv2.resize(img, (int(w * s), int(h * s)))
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    y0, x0 = (size - resized.shape[0]) // 2, (size - resized.shape[1]) // 2
    canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
    return canvas


@pytest.fixture(scope="session")
def gesture_video(sample_images, tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("video") / "gestures.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 640))
    for name in ("thumbs_up", "pointing_up", "victory", "thumbs_down"):
        frame = letterbox(cv2.imread(str(sample_images[name])))
        for _ in range(30):
            writer.write(frame)
    writer.release()
    return path


@pytest.fixture(autouse=True)
def aws_backends_by_default(monkeypatch):
    monkeypatch.setenv("TEACHLENS_STORAGE", "s3")
    monkeypatch.setenv("TEACHLENS_DB", "dynamodb")
    monkeypatch.setenv("TEACHLENS_TRANSCRIBER", "aws")
    monkeypatch.setenv("TEACHLENS_LOG_GROUP", "")
    monkeypatch.setenv("TEACHLENS_TUTOR_MODE", "extractive")
