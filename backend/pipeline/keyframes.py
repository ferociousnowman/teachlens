from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

from backend.app.contracts import FramesFile

DEFAULTS = dict(interval_s=5.0, sample_fps=2.0, scene_threshold=0.12, min_scene_gap_s=2.0,
                dup_cell_diff=12.0, dup_changed_frac=0.005, max_width=1280, gesture_gap_s=0.75)


def frame_id(t: float) -> str:
    return f"f{int(round(t * 1000)):07d}"


def dhash(frame: np.ndarray, size: int = 16) -> int:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def changed_fraction(a: np.ndarray, b: np.ndarray, cell_diff: float) -> float:
    return float(np.mean(np.abs(a - b) >= cell_diff))


def _thumb(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def _save(frame: np.ndarray, t: float, reason: str, out_dir: Path, max_width: int,
          s3_prefix: Optional[str], h: int) -> dict:
    h0, w0 = frame.shape[:2]
    if w0 > max_width:
        frame = cv2.resize(frame, (max_width, round(h0 * max_width / w0)), interpolation=cv2.INTER_AREA)
    fid = frame_id(t)
    rel = f"frames/{fid}.jpg"
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / rel), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return {"frame_id": fid, "t": round(t, 3), "s3_key": f"{s3_prefix}{rel}" if s3_prefix else None,
            "file": rel, "reason": reason, "width": frame.shape[1], "height": frame.shape[0], "hash": f"{h:064x}"}


def extract_keyframes(video: str | Path, out_dir: str | Path, s3_prefix: Optional[str] = None, **params) -> dict:
    p = {**DEFAULTS, **params}
    out_dir = Path(out_dir)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / p["sample_fps"]))

    kept: list[dict] = []
    last_kept: Optional[np.ndarray] = None
    prev_thumb = None
    next_interval = 0.0
    last_scene = -1e9
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step:
            idx += 1
            continue
        ok, frame = cap.retrieve()
        t = idx / fps
        idx += 1
        if not ok:
            continue
        thumb = _thumb(frame)
        reason = None
        if last_kept is None:
            reason = "first"
        elif t + 1e-6 >= next_interval:
            reason = "interval"
        if prev_thumb is not None:
            diff = float(np.mean(np.abs(thumb - prev_thumb))) / 255.0
            if diff > p["scene_threshold"] and t - last_scene >= p["min_scene_gap_s"]:
                reason, last_scene = "scene_change", t
        prev_thumb = thumb
        if reason is None:
            continue
        while next_interval <= t + 1e-6:
            next_interval += p["interval_s"]
        if last_kept is not None and changed_fraction(thumb, last_kept, p["dup_cell_diff"]) < p["dup_changed_frac"]:
            continue
        last_kept = thumb
        kept.append(_save(frame, t, reason, out_dir, p["max_width"], s3_prefix, dhash(frame)))
    cap.release()

    doc = {"schema_version": 1, "params": {**p, "video_fps": fps}, "frames": kept}
    FramesFile.model_validate(doc)
    return doc


def gesture_times(gestures: dict, labels: Iterable[str] = ("point",), limit: int = 60) -> list[float]:
    events = [e for e in gestures.get("events", []) if e["label"] in set(labels)]
    events.sort(key=lambda e: -e.get("score", 0))
    return sorted((e["start"] + e["end"]) / 2 for e in events[:limit])


def add_frames_at(video: str | Path, frames_doc: dict, out_dir: str | Path, times: list[float],
                  reason: str = "gesture", s3_prefix: Optional[str] = None) -> tuple[dict, int]:
    p = {**DEFAULTS, **frames_doc.get("params", {})}
    out_dir = Path(out_dir)
    frames = list(frames_doc["frames"])
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    added = 0
    for t in times:
        if any(abs(f["t"] - t) < p["gesture_gap_s"] for f in frames):
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, frame = cap.read()
        if not ok:
            continue
        frames.append(_save(frame, t, reason, out_dir, p["max_width"], s3_prefix, dhash(frame)))
        added += 1
    cap.release()
    frames.sort(key=lambda f: f["t"])
    doc = {**frames_doc, "frames": frames}
    FramesFile.model_validate(doc)
    return doc, added
