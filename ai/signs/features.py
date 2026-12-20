"""A fixed-length feature vector for a short sequence of hand landmarks.

Per frame:
- primary hand shape: 21 world landmarks relative to the wrist, divided by palm length (63)
- second hand shape, the same way, zeros when absent (63) and a presence flag (1)
- second wrist position relative to the primary wrist, in primary palm lengths on screen (2)
- primary wrist path since the first frame, in palm lengths on screen (2)
The primary hand is the one seen most. Left-handed signing is mirrored so the primary
hand always looks like a right hand. The sequence is resampled to T evenly spaced steps.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

T_DEFAULT = 16
PER_FRAME = 63 + 63 + 1 + 2 + 2


def _shape(world: np.ndarray, flip: bool) -> np.ndarray:
    rel = world - world[0]
    palm = np.linalg.norm(rel[9]) or 1e-6
    rel = rel / palm
    if flip:
        rel[:, 0] = -rel[:, 0]
    return rel.reshape(-1)


def sequence_features(frames: list[dict], width: int, height: int, T: int = T_DEFAULT) -> Optional[np.ndarray]:
    """frames: [{"t": float, "hands": [{"side", "world", "pts"}, ...]}, ...] (landmarks.json frames)."""
    counts = {"left": 0, "right": 0}
    for fr in frames:
        for h in fr["hands"]:
            counts[h["side"]] += 1
    if max(counts.values()) < 3:
        return None
    primary = max(counts, key=counts.get)
    flip = primary == "left"
    sx = -1.0 if flip else 1.0

    times, rows = [], []
    origin = None
    for fr in frames:
        hands = {h["side"]: h for h in fr["hands"]}
        p = hands.get(primary)
        if p is None:
            continue
        pw = np.asarray(p["world"], dtype=float)
        ppx = np.asarray(p["pts"], dtype=float)[:, :2] * [width, height]
        palm_px = float(np.linalg.norm(ppx[9] - ppx[0])) or 1.0
        if origin is None:
            origin = ppx[0].copy()
        s = hands.get("left" if primary == "right" else "right")
        if s is not None:
            sw = np.asarray(s["world"], dtype=float)
            spx = np.asarray(s["pts"], dtype=float)[:, :2] * [width, height]
            sec = _shape(sw, flip)
            present = 1.0
            rel = (spx[0] - ppx[0]) / palm_px * [sx, 1.0]
        else:
            sec, present, rel = np.zeros(63), 0.0, np.zeros(2)
        traj = (ppx[0] - origin) / palm_px * [sx, 1.0]
        rows.append(np.concatenate([_shape(pw, flip), sec, [present], rel, traj]))
        times.append(fr["t"])

    rows = np.asarray(rows)
    times = np.asarray(times, dtype=float)
    if len(times) == 1 or times[-1] - times[0] <= 0:
        grid_idx = np.zeros(T, dtype=int)
        return rows[grid_idx].reshape(-1)
    grid = np.linspace(times[0], times[-1], T)
    out = np.empty((T, rows.shape[1]))
    for d in range(rows.shape[1]):
        out[:, d] = np.interp(grid, times, rows[:, d])
    return out.reshape(-1)
