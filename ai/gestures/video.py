"""Read a video at a chosen sample rate, with timestamps on the video's own clock.

Timestamps are frame_index / fps, which is exact for constant-frame-rate video.
Member 2's ingest step converts every upload to constant frame rate, so use that file.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np


@dataclass
class VideoMeta:
    path: str
    fps: float
    width: int
    height: int
    frame_count: int
    duration: float

    def as_dict(self) -> dict:
        return asdict(self)


def probe(path: str | Path) -> VideoMeta:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not (0 < fps <= 240):
        print(f"warning: {path} reports fps={fps}; assuming 30", file=sys.stderr)
        fps = 30.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return VideoMeta(str(path), fps, width, height, count, round(count / fps, 3) if count > 0 else 0.0)


def iter_frames(path: str | Path, sample_fps: float, start: float = 0.0,
                end: Optional[float] = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (t, frame_bgr) about `sample_fps` times a second. sample_fps <= 0 means every frame."""
    meta = probe(path)
    cap = cv2.VideoCapture(str(path))
    step = 1.0 / sample_fps if sample_fps > 0 else 0.0
    next_t = start
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = index / meta.fps
            index += 1
            if t + 1e-6 < next_t:
                continue
            if end is not None and t > end:
                break
            yield round(t, 4), frame
            next_t = max(next_t + step, t + 1e-6) if step else t
    finally:
        cap.release()
