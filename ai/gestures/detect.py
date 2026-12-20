"""landmarks.json.gz -> gestures.json"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .features import hand_features
from .rules import DEFAULT_MIN_SCORE, classify
from .schemas import GesturesFile
from .temporal import beat_segments, is_resting, raised_score, segments, smooth_labels, wrist_track

SCORE_MEANING = {
    "hand_shape": ("Mean over the event's frames of the finger-pattern match: the geometric mean of how well "
                   "each finger agrees with the pattern (extension score for 'extended', 1 minus it for 'curled'), "
                   "times a direction factor for thumbs up/down. 0..1, not a calibrated probability."),
    "raised_hand": "Mean over frames of sigmoid((wrist height above shoulders in shoulder widths - 0.9) / 0.15).",
    "emphasis": "Mean peak wrist speed / (2 x speed threshold), capped at 1. A strength measure, not a probability.",
}


@dataclass
class DetectParams:
    min_score: float = DEFAULT_MIN_SCORE   # below this a frame's hand shape is 'unknown'
    smooth_window_s: float = 0.5
    min_duration_s: float = 0.3
    max_gap_s: float = 0.25
    skip_resting: bool = True              # ignore hands hanging below the waist line
    raised_min_duration_s: float = 0.5
    beat_speed: float = 1.8                # shoulder widths per second
    beat_min_peaks: int = 3


def detect_gestures(lm: dict, params: Optional[DetectParams] = None) -> dict:
    p = params or DetectParams()
    video = lm["video"]
    width, height = video["width"], video["height"]
    frames = lm["frames"]
    times = [f["t"] for f in frames]
    frame_dt = 1.0 / lm["sample_fps"] if lm.get("sample_fps") else (np.median(np.diff(times)) if len(times) > 1 else 0.1)

    stats = Counter()
    events: list[dict] = []
    for side in ("left", "right"):
        labels, raw = [], []
        for fr in frames:
            hand = next((h for h in fr["hands"] if h["side"] == side), None)
            if hand is None:
                labels.append(None); raw.append(None)
                continue
            feat = hand_features(hand["world"], hand["pts"], width, height)
            if p.skip_resting and fr.get("pose") and is_resting(fr["pose"], feat.wrist_xy, width, height):
                labels.append(None); raw.append(None); stats["resting_hand_frames"] += 1
                continue
            fl = classify(feat, p.min_score)
            labels.append(fl.label); raw.append((fl, feat))
            stats[f"frames_{fl.label}"] += 1

        smoothed = smooth_labels(times, labels, p.smooth_window_s)
        for seg in segments(times, smoothed, frame_dt, p.min_duration_s, p.max_gap_s):
            hits = [raw[i] for i in seg.frames if raw[i] is not None and raw[i][0].label == seg.label]
            if not hits:
                continue
            ev = {
                "start": round(seg.start, 3), "end": round(seg.end, 3), "label": seg.label, "hand": side,
                "score": round(float(np.mean([fl.score for fl, _ in hits])), 3),
                "finger_count": Counter(fl.finger_count for fl, _ in hits).most_common(1)[0][0],
            }
            if seg.label == "point":
                tips = np.array([f.fingertip for _, f in hits])
                dirs = np.array([f.direction for _, f in hits]).mean(axis=0)
                dirs = dirs / (np.linalg.norm(dirs) or 1.0)
                ev["pointing"] = {"fingertip": [round(float(v), 4) for v in np.median(tips, axis=0)],
                                  "direction": [round(float(v), 4) for v in dirs]}
            events.append(ev)

        # raised hand, from pose
        r_scores = [raised_score(fr["pose"], side, width, height) if fr.get("pose") else None for fr in frames]
        r_labels = [None if s is None else ("raised_hand" if s >= 0.5 else "down") for s in r_scores]
        for seg in segments(times, smooth_labels(times, r_labels, p.smooth_window_s), frame_dt,
                            p.raised_min_duration_s, p.max_gap_s, drop=("unknown", "down")):
            vals = [r_scores[i] for i in seg.frames if r_scores[i] is not None]
            events.append({"start": round(seg.start, 3), "end": round(seg.end, 3), "label": "raised_hand",
                           "hand": side, "score": round(float(np.mean(vals)), 3)})

        # emphasis (beat gestures), from pose
        track = wrist_track(frames, side, width, height)
        for start, end, score in beat_segments(times, track, p.beat_speed, p.beat_min_peaks):
            events.append({"start": round(max(0.0, start), 3), "end": round(end, 3), "label": "emphasis",
                           "hand": side, "score": round(score, 3)})

    events.sort(key=lambda e: (e["start"], e["label"]))
    for i, ev in enumerate(events, 1):
        ev["id"] = f"g{i:04d}"
        ev["source"] = "detected"
    label_counts = Counter(e["label"] for e in events)
    doc = {
        "schema_version": 1,
        "video": video,
        "params": {**asdict(p), "sample_fps": lm.get("sample_fps"), "strategy": lm.get("strategy")},
        "score_meaning": SCORE_MEANING,
        "stats": {
            "frames": len(frames),
            "frames_with_pose": sum(1 for f in frames if f.get("pose")),
            "frames_with_hands": sum(1 for f in frames if f["hands"]),
            "events_by_label": dict(sorted(label_counts.items())),
            **dict(sorted(stats.items())),
        },
        "events": events,
    }
    GesturesFile.model_validate(doc)
    return doc


def write_json(doc: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
