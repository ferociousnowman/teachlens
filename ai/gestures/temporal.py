"""Turn per-frame labels into time segments, and find pose-level gestures.

Hand-shape labels are smoothed with a sliding majority vote, then cut into segments;
segments shorter than `min_duration` are dropped and short gaps are bridged.
Pose-level gestures come from the pose landmarks:
- raised_hand: wrist well above the shoulder line.
- emphasis:    repeated fast wrist strokes (beat gestures), measured relative to the
               shoulders so walking across the room does not count.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .features import sigmoid


@dataclass
class Segment:
    label: str
    start: float
    end: float
    frames: list[int] = field(default_factory=list)


def smooth_labels(times: Sequence[float], labels: Sequence[Optional[str]], window_s: float = 0.5) -> list[Optional[str]]:
    """Majority vote in a centred window. None = no hand in that frame."""
    t = np.asarray(times, dtype=float)
    out: list[Optional[str]] = []
    for i, ti in enumerate(t):
        if labels[i] is None:
            out.append(None)
            continue
        lo, hi = np.searchsorted(t, ti - window_s / 2), np.searchsorted(t, ti + window_s / 2, side="right")
        votes = Counter(lab for lab in labels[lo:hi] if lab is not None)
        top, n = votes.most_common(1)[0]
        out.append(top if n * 2 > sum(votes.values()) else "unknown")
    return out


def segments(times: Sequence[float], labels: Sequence[Optional[str]], frame_dt: float,
             min_duration: float = 0.3, max_gap: float = 0.25, drop=("unknown",)) -> list[Segment]:
    """Runs of equal labels; gaps (None or 'unknown') up to max_gap inside a run are bridged."""
    runs: list[Segment] = []
    for i, (t, lab) in enumerate(zip(times, labels)):
        if lab is None or lab in drop:
            continue
        if runs and runs[-1].label == lab and t - runs[-1].end <= max_gap + 1e-6:
            runs[-1].end = t + frame_dt
            runs[-1].frames.append(i)
        else:
            runs.append(Segment(lab, t, t + frame_dt, [i]))
    return [r for r in runs if r.end - r.start >= min_duration - 1e-6]


# ---------------------------------------------------------------------- pose helpers

L_SH, R_SH, L_WR, R_WR = 11, 12, 15, 16


def pose_px(pose, idx: int, width: int, height: int) -> Optional[np.ndarray]:
    if pose is None:
        return None
    x, y, _, vis = pose[idx]
    if vis < 0.5 or not (0 <= x <= 1 and 0 <= y <= 1):
        return None
    return np.array([x * width, y * height])


def shoulder_frame(pose, width: int, height: int) -> Optional[tuple[np.ndarray, float]]:
    """(shoulder midpoint in px, shoulder width in px) or None."""
    ls, rs = pose_px(pose, L_SH, width, height), pose_px(pose, R_SH, width, height)
    if ls is None or rs is None:
        return None
    sw = float(np.linalg.norm(ls - rs))
    return ((ls + rs) / 2, sw) if sw > 1 else None


def is_resting(pose, wrist_xy, width: int, height: int, below: float = 1.3) -> bool:
    """True when the wrist hangs below the waist line (shoulders + 1.3 shoulder widths)."""
    sf = shoulder_frame(pose, width, height)
    if sf is None:
        return False
    mid, sw = sf
    return wrist_xy[1] * height > mid[1] + below * sw


def raised_score(pose, side: str, width: int, height: int) -> Optional[float]:
    """0..1: how clearly the wrist is above the shoulders. None if not measurable."""
    sf = shoulder_frame(pose, width, height)
    wrist = pose_px(pose, L_WR if side == "left" else R_WR, width, height)
    if sf is None or wrist is None:
        return None
    mid, sw = sf
    rise = (mid[1] - wrist[1]) / sw       # shoulder widths above the shoulder line
    return sigmoid((rise - 0.9) / 0.15)


def wrist_track(frames: list[dict], side: str, width: int, height: int) -> np.ndarray:
    """Wrist position relative to the shoulder midpoint, in shoulder widths; NaN when missing."""
    out = np.full((len(frames), 2), np.nan)
    for i, fr in enumerate(frames):
        pose = fr.get("pose")
        sf = shoulder_frame(pose, width, height) if pose else None
        w = pose_px(pose, L_WR if side == "left" else R_WR, width, height) if pose else None
        if sf is not None and w is not None:
            out[i] = (w - sf[0]) / sf[1]
    return out


def _median3(track: np.ndarray) -> np.ndarray:
    """Remove one-frame spikes (pose jitter) but keep real strokes and steps."""
    out = track.copy()
    for i in range(1, len(track) - 1):
        win = track[i - 1:i + 2]
        if not np.isnan(win).any():
            out[i] = np.median(win, axis=0)
    return out


def beat_segments(times: Sequence[float], track: np.ndarray, speed_thresh: float = 1.8,
                  min_peaks: int = 3, max_peak_gap: float = 1.0, min_reversals: int = 2
                  ) -> list[tuple[float, float, float]]:
    """(start, end, score) for bursts of fast back-and-forth wrist strokes (beats).

    Speed is in shoulder widths per second. A burst needs min_peaks fast strokes, no more than
    max_peak_gap apart, that change direction at least min_reversals times: one fast move, a camera
    cut or pose jitter is not a beat. score = mean peak speed / (2 x threshold), capped at 1: a
    strength measure, not a probability."""
    t = np.asarray(times, dtype=float)
    if len(t) < 3:
        return []
    track = _median3(np.asarray(track, dtype=float))
    dt = np.diff(t)
    vel = np.full((len(t), 2), np.nan)
    vel[1:] = np.diff(track, axis=0) / np.where(dt > 0, dt, np.nan)[:, None]
    speed = np.linalg.norm(vel, axis=1)
    peaks = [i for i in range(1, len(t) - 1)
             if np.isfinite(speed[i]) and speed[i] > speed_thresh
             and speed[i] >= np.nan_to_num(speed[i - 1]) and speed[i] >= np.nan_to_num(speed[i + 1])]
    out, group = [], []
    for i in peaks + [None]:
        if i is not None and (not group or t[i] - t[group[-1]] <= max_peak_gap):
            group.append(i)
            continue
        reversals = sum(float(np.dot(vel[a], vel[b])) < 0 for a, b in zip(group, group[1:]))
        if len(group) >= min_peaks and reversals >= min_reversals:
            mean_peak = float(np.mean(speed[group]))
            out.append((float(t[group[0]] - 0.2), float(t[group[-1]] + 0.2), min(1.0, mean_peak / (2 * speed_thresh))))
        group = [i] if i is not None else []
    return out
