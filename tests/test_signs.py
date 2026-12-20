"""Sign pipeline on synthetic landmark sequences: features, fair evaluation, detection."""
from __future__ import annotations

import joblib
import pytest
import numpy as np

from ai.signs.features import PER_FRAME, T_DEFAULT, sequence_features
from ai.signs.infer import detect_signs
from ai.signs.train import leave_one_signer_out, make_model

from synth import SHAPES, hand_obs

FPS = 30
# each sign: a hand shape and a wrist motion (dx, dy per second, in frame units)
SIGNS = {"question": ("point", (0.10, 0.0)), "important": ("open_palm", (0.0, -0.10)),
         "stop": ("fist", (0.0, 0.10))}


def clip_frames(sign, signer: int, rng, t0=0.0, seconds=1.5, side="right"):
    frames = []
    n = int(seconds * FPS)
    for i in range(n):
        t = i / FPS
        if sign == "unknown":
            shape = list(SHAPES)[rng.integers(len(SHAPES))] if i % 10 == 0 or not frames else shape  # noqa: F821
            pos = (0.5 + 0.05 * np.sin(rng.uniform(0, 6) + t * 3), 0.5 + 0.05 * np.cos(t * 2))
        else:
            shape, (dx, dy) = SIGNS[sign]
            if side == "left":  # left-handers mirror the movement too
                dx = -dx
            pos = (0.5 + dx * t, 0.5 + dy * t)
        scale = 1.6 + 0.15 * signer          # each signer's hand looks a bit different in size
        obs = hand_obs(SHAPES[shape], side=side, centre=pos, scale=scale)
        noise = rng.normal(0, 0.002, (21, 3))
        obs["world"] = (np.array(obs["world"]) + noise).tolist()
        frames.append({"t": round(t0 + t, 4), "hands": [obs]})
    return frames


def dataset(rng):
    X, y, groups = [], [], []
    for signer in range(1, 5):
        for sign in list(SIGNS) + ["unknown"]:
            for _ in range(8):
                side = "left" if signer == 4 else "right"   # signer 4 is left-handed
                v = sequence_features(clip_frames(sign, signer, rng, side=side), 1000, 1000)
                X.append(v); y.append(sign); groups.append(str(signer))
    return np.array(X), np.array(y), np.array(groups)


def test_feature_length_and_mirroring():
    rng = np.random.default_rng(0)
    right = sequence_features(clip_frames("question", 1, rng, side="right"), 1000, 1000)
    left = sequence_features(clip_frames("question", 1, rng, side="left"), 1000, 1000)
    assert right.shape == (T_DEFAULT * PER_FRAME,)
    assert left.shape == right.shape


def test_leave_one_signer_out_on_separable_signs():
    rng = np.random.default_rng(1)
    X, y, groups = dataset(rng)
    rep = leave_one_signer_out(X, y, groups)
    assert [f["held_out_signer"] for f in rep["folds"]] == ["1", "2", "3", "4"]
    assert rep["known_sign_accuracy"] >= 0.9
    assert sum(map(sum, rep["confusion_matrix"]["counts"])) == len(y)


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    X, y, _ = dataset(np.random.default_rng(2))
    model = make_model().fit(X, y)
    bundle = {"pipeline": model, "classes": list(model.classes_), "T": T_DEFAULT, "threshold": 0.6,
              "window_s": 1.5, "feature_version": 1}
    path = tmp_path_factory.mktemp("model") / "signs.joblib"
    joblib.dump(bundle, path)
    return path


def lecture(*parts, signer=2, seed=3):
    rng, frames, t = np.random.default_rng(seed), [], 0.0
    for sign, seconds in parts:
        frames += clip_frames(sign, signer, rng, t0=t, seconds=seconds)
        t += seconds
    return {"video": {"width": 1000, "height": 1000}, "frames": frames}


def test_detect_signs_in_a_lecture(model_path):
    doc = detect_signs(lecture(("unknown", 4.0), ("important", 1.5), ("unknown", 4.0)), model_path)
    important = [e for e in doc["events"] if e["label"] == "important"]
    assert len(important) == 1
    assert 3.0 <= important[0]["start"] <= 4.5 and 5.0 <= important[0]["end"] <= 6.5
    assert set(doc["vocabulary"]) == {"important", "question", "stop"}


def test_back_to_back_signs_both_found(model_path):
    doc = detect_signs(lecture(("unknown", 3.0), ("important", 1.5), ("stop", 1.5), ("unknown", 3.0)), model_path)
    # signs at 3.0-4.5 and 4.5-6.0; random 'unknown' motion elsewhere can still cause the odd false
    # alarm (the leave-one-signer-out report measures that rate), so only look near the signs
    found = [(e["label"], e["start"], e["end"]) for e in doc["events"] if e["start"] < 6.0 and e["end"] > 3.0]
    assert [f[0] for f in found] == ["important", "stop"], found
    (_, s1, e1), (_, s2, e2) = found
    assert e1 <= s2                       # no overlap
    assert 2.25 <= s1 <= 3.5 and 5.5 <= e2 <= 7.0


def test_recorded_clip_keeps_real_duration(tmp_path):
    from ai.gestures.video import probe
    from ai.signs.record import next_rep, write_clip
    frames = [np.full((120, 160, 3), i * 10, np.uint8) for i in range(16)]
    stamps = [i / 15 for i in range(16)]          # camera delivered 15 fps, though it may claim 30
    fps = write_clip(tmp_path / "signer2_stop_01.mp4", frames, stamps, fallback_fps=30.0)
    meta = probe(tmp_path / "signer2_stop_01.mp4")
    assert abs(fps - 15) < 0.01 and abs(meta.fps - 15) < 0.1 and abs(meta.duration - 16 / 15) < 0.1
    assert next_rep(tmp_path, "2", "stop") == 2 and next_rep(tmp_path, "1", "stop") == 1
