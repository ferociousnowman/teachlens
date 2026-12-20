"""Find signs in a lecture's landmarks.json.gz with a sliding window -> signs.json"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from ai.gestures.schemas import SignsFile

from .dataset import UNKNOWN
from .features import sequence_features

SCORE_MEANING = ("Highest classifier probability (logistic regression or MLP predict_proba) of the "
                 "windows that won the event's time slices. Windows below the threshold, or whose "
                 "best class is 'unknown', produce no event. Start/end are accurate to about half "
                 "a window.")


def _vote(candidates: list, hop_s: float, min_len_s: float) -> list:
    """Each hop-sized time slice takes the label of the most confident window that fully covers
    it; runs of one label become events. Unlike merging then suppressing, two different signs
    back to back both survive, and an over-long chain of windows cannot swallow a neighbour."""
    if not candidates:
        return []
    t0 = min(c[0] for c in candidates)
    n = int(round((max(c[1] for c in candidates) - t0) / hop_s))
    slices = []
    for k in range(n):
        a, b = t0 + k * hop_s, t0 + (k + 1) * hop_s
        cover = [c for c in candidates if c[0] <= a + 1e-6 and c[1] >= b - 1e-6]
        slices.append(max(cover, key=lambda c: c[3]) if cover else None)
    events, k = [], 0
    while k < n:
        if slices[k] is None:
            k += 1
            continue
        j = k
        while j + 1 < n and slices[j + 1] is not None and slices[j + 1][2] == slices[k][2]:
            j += 1
        run = slices[k:j + 1]
        start, end = t0 + k * hop_s, t0 + (j + 1) * hop_s
        if end - start >= min_len_s - 1e-6:
            sides = [c[4] for c in run]
            events.append([start, end, slices[k][2], max(c[3] for c in run), max(set(sides), key=sides.count)])
        k = j + 1
    return events


def detect_signs(lm: dict, model_path: str | Path, hop_s: float = 0.25, min_hand_fraction: float = 0.6) -> dict:
    bundle = joblib.load(model_path)
    pipe, T, threshold, window = bundle["pipeline"], bundle["T"], bundle["threshold"], bundle["window_s"]
    frames = lm["frames"]
    width, height = lm["video"]["width"], lm["video"]["height"]
    times = np.array([f["t"] for f in frames], dtype=float)
    candidates = []
    n_windows = int(np.floor((times[-1] - times[0] - window) / hop_s + 1e-6)) + 1 if len(times) else 0
    for k in range(max(n_windows, 0)):
        start = float(times[0]) + k * hop_s
        lo, hi = np.searchsorted(times, start), np.searchsorted(times, start + window, side="right")
        win = frames[lo:hi]
        if not win or sum(1 for f in win if f["hands"]) / len(win) < min_hand_fraction:
            continue
        v = sequence_features(win, width, height, T)
        if v is None:
            continue
        proba = pipe.predict_proba(v[None, :])[0]
        b = int(proba.argmax())
        label = str(pipe.classes_[b])
        if label != UNKNOWN and proba[b] >= threshold:
            sides = [h["side"] for f in win for h in f["hands"]]
            candidates.append([start, start + window, label, float(proba[b]), max(set(sides), key=sides.count)])
    events = [{"id": f"s{i:04d}", "start": round(c[0], 3), "end": round(c[1], 3), "label": c[2],
               "score": round(c[3], 3), "hand": c[4], "source": "detected"}
              for i, c in enumerate(_vote(candidates, hop_s, min_len_s=0.5 * window), 1)]
    doc = {
        "schema_version": 1,
        "model": str(model_path),
        "vocabulary": [c for c in bundle["classes"] if c != UNKNOWN],
        "threshold": threshold,
        "score_meaning": SCORE_MEANING,
        "events": events,
    }
    SignsFile.model_validate(doc)
    return doc
