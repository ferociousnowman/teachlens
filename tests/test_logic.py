"""Logic tests on synthetic data: rules, smoothing, beats, evaluation."""
from __future__ import annotations

import numpy as np
import pytest

from ai.gestures.evaluate import evaluate
from ai.gestures.features import hand_features
from ai.gestures.rules import classify
from ai.gestures.temporal import beat_segments, segments, smooth_labels

from synth import SHAPES, hand_obs


@pytest.mark.parametrize("shape", list(SHAPES))
def test_synthetic_shapes(shape):
    h = hand_obs(SHAPES[shape])
    fl = classify(hand_features(h["world"], h["pts"], 1000, 1000))
    assert fl.label == shape, fl.scores


def test_thumbs_down_is_thumbs_up_upside_down():
    h = hand_obs(SHAPES["thumbs_up"], flip_vertical=True)
    assert classify(hand_features(h["world"], h["pts"], 1000, 1000)).label == "thumbs_down"


def test_smoothing_removes_one_frame_flicker():
    times = [i / 15 for i in range(15)]
    labels = ["point"] * 7 + ["two"] + ["point"] * 7
    assert set(smooth_labels(times, labels, 0.5)) == {"point"}


def test_segments_drop_short_and_bridge_gaps():
    dt = 1 / 15
    times = [i * dt for i in range(30)]
    labels = ["point"] * 10 + [None] * 2 + ["point"] * 10 + ["fist"] * 2 + [None] * 6
    segs = segments(times, labels, dt, min_duration=0.3, max_gap=0.25)
    assert [s.label for s in segs] == ["point"]  # 2-frame gap bridged, 2-frame fist dropped
    assert segs[0].start == 0 and segs[0].end == pytest.approx(22 * dt)


@pytest.mark.parametrize("hz", [1.5, 2.5])
def test_beats_found_in_fast_strokes_only(hz):
    t = np.arange(0, 6, 1 / 15)
    track = np.zeros((len(t), 2))
    fast = (t >= 2) & (t < 3.5)
    track[fast, 1] = 0.6 * np.sin(2 * np.pi * hz * t[fast])      # beat strokes
    track[~fast, 1] = 0.05 * np.sin(2 * np.pi * 0.3 * t[~fast])   # slow drift
    segs = beat_segments(t, track)
    assert len(segs) == 1
    start, end, score = segs[0]
    assert 1.7 <= start <= 2.5 and 3.0 <= end <= 3.8 and 0 < score <= 1


def test_no_beats_from_jitter_or_jumps():
    t = np.arange(0, 4, 1 / 15)
    rng = np.random.default_rng(0)
    jitter = np.zeros((len(t), 2))
    spikes = rng.choice(len(t), 12, replace=False)
    jitter[spikes] = rng.normal(0, 0.6, (12, 2))  # one-frame pose glitches
    assert beat_segments(t, jitter) == []
    jumps = np.zeros((len(t), 2))
    for k, cut in enumerate((1.0, 2.0, 3.0)):     # camera cuts: the wrist steps once each time
        jumps[t >= cut] += (0.8, -0.5)
    assert beat_segments(t, jumps) == []


def test_evaluate_matches_by_overlap():
    gold = [{"start": 1, "end": 2, "label": "point"}, {"start": 5, "end": 6, "label": "point"},
            {"start": 8, "end": 9, "label": "thumbs_up"}]
    pred = [{"start": 1.1, "end": 2.1, "label": "point"}, {"start": 3, "end": 4, "label": "point"},
            {"start": 8, "end": 9, "label": "thumbs_up"}, {"start": 10, "end": 11, "label": "fist"}]
    rep = evaluate(pred, gold)
    assert rep["per_label"]["point"] == {"labelled": 2, "detected": 2, "tp": 1, "fp": 1, "fn": 1,
                                         "precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert rep["per_label"]["thumbs_up"]["precision"] == 1.0
    assert rep["unscored_detected_labels"] == ["fist"]


def test_labels_csv_accepts_video_player_times(tmp_path):
    from ai.gestures.evaluate import load_labels
    p = tmp_path / "labels.csv"
    p.write_text("start,end,label,hand\n# comment row\n0:20.5,0:21.5,point,right\n\n83,84.2,two,\n", encoding="utf-8")
    assert load_labels(p) == [{"start": 20.5, "end": 21.5, "label": "point", "hand": "right"},
                              {"start": 83.0, "end": 84.2, "label": "two"}]
    p.write_text("start,end,label\n1,2,thumbsup\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown label 'thumbsup'"):
        load_labels(p)
