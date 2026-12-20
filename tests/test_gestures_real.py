"""Real MediaPipe inference on sample photos and a video built from them."""
from __future__ import annotations

import json

import cv2
import pytest

from ai.gestures.__main__ import main as gestures_cli
from ai.gestures.extract import LandmarkExtractor, load_landmarks
from ai.gestures.features import hand_features
from ai.gestures.rules import classify

EXPECTED = {"thumbs_up": ("thumbs_up", 1), "thumbs_down": ("thumbs_down", 1),
            "pointing_up": ("point", 1), "victory": ("two", 2)}


@pytest.mark.parametrize("strategy", ["full", "auto"])
@pytest.mark.parametrize("name", list(EXPECTED))
def test_photo_labels(sample_images, name, strategy):
    img = cv2.imread(str(sample_images[name]))
    h, w = img.shape[:2]
    with LandmarkExtractor(strategy=strategy, video_mode=False) as ex:
        frame = ex.process(img, 0.0)
    assert len(frame["hands"]) == 1, "each sample photo shows one hand"
    hand = frame["hands"][0]
    fl = classify(hand_features(hand["world"], hand["pts"], w, h))
    label, count = EXPECTED[name]
    assert fl.label == label
    assert fl.finger_count == count
    assert fl.score >= 0.8


def test_crop_hand_maps_back_to_full_frame(sample_images):
    """The crop method's landmarks must land where the full-frame method puts them."""
    img = cv2.imread(str(sample_images["pointing_up"]))
    with LandmarkExtractor(strategy="crop", video_mode=False) as ex:
        crop = ex.process(img, 0.0)["hands"][0]
    with LandmarkExtractor(strategy="full", video_mode=False) as ex:
        full = ex.process(img, 0.0)["hands"][0]
    assert crop["source"] == "crop" and full["source"] == "full"
    assert crop["side"] == full["side"]
    for a, b in zip(crop["pts"], full["pts"]):
        assert abs(a[0] - b[0]) < 0.03 and abs(a[1] - b[1]) < 0.03


@pytest.mark.parametrize("strategy", ["full", "auto"])
def test_video_pipeline(gesture_video, tmp_path, strategy):
    out = tmp_path / strategy
    assert gestures_cli(["run", str(gesture_video), "-o", str(out), "--strategy", strategy, "--fps", "15"]) == 0
    lm = load_landmarks(out / "landmarks.json.gz")
    assert lm["video"]["fps"] == pytest.approx(30.0)
    assert len(lm["frames"]) == 60  # 4 s at 15 fps

    doc = json.loads((out / "gestures.json").read_text(encoding="utf-8"))
    hand_events = [e for e in doc["events"] if e["label"] not in ("raised_hand", "emphasis")]
    labels = [e["label"] for e in hand_events]
    assert labels == ["thumbs_up", "point", "two", "thumbs_down"]
    for e, start in zip(hand_events, [0.0, 1.0, 2.0, 3.0]):
        assert abs(e["start"] - start) <= 0.35, e
        assert abs(e["end"] - (start + 1.0)) <= 0.35, e
        assert 0.8 <= e["score"] <= 1.0
    point = hand_events[1]
    assert point["pointing"]["direction"][1] < -0.8, "the finger points up the screen"
