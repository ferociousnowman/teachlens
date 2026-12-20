"""Record sign clips from a webcam, named for training.

For each sign: press SPACE to start a set of repetitions, S to skip the sign, Q to quit.
Each repetition shows a short countdown, records `seconds` of video, then pauses briefly.
The preview is mirrored like a mirror; the saved clips are not mirrored, like the lecture camera.
Files: <out>/signer<ID>_<sign>_<NN>.mp4, numbering continues after existing clips.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

import cv2

from ai.gestures.drawing import put_text

HINTS = {
    "unknown": "NOT a sign: scratch your head, wave, point, rest your hands, gesture like a teacher",
}


def next_rep(out: Path, signer: str, sign: str) -> int:
    pat = re.compile(rf"^signer{re.escape(signer)}_{re.escape(sign)}_(\d+)\.mp4$", re.I)
    reps = [int(m.group(1)) for p in out.glob("*.mp4") if (m := pat.match(p.name))]
    return max(reps, default=0) + 1


def _show(cap, lines, color=(255, 255, 255), wait_ms=1):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("camera stopped")
    view = cv2.flip(frame, 1)
    for i, line in enumerate(lines):
        put_text(view, line, (20, 40 + 34 * i), color, 0.8)
    cv2.imshow("TeachLens sign recorder", view)
    return frame, cv2.waitKey(wait_ms) & 0xFF


def write_clip(path: Path, frames: list, stamps: list[float], fallback_fps: float = 30.0) -> float:
    """Write frames at the rate they really arrived. Webcams often claim 30 fps but deliver 15 in
    dim light; stamping the file with the claimed rate would halve every clip's duration."""
    fps = (len(frames) - 1) / (stamps[-1] - stamps[0]) if len(frames) > 1 and stamps[-1] > stamps[0] else fallback_fps
    fps = fps if 5 <= fps <= 60 else 30.0
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    return fps


def record(signer: str, signs: list[str], reps: int, seconds: float, out_dir: str | Path,
           camera: int = 0, countdown: float = 1.5, rest: float = 0.7) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera {camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    fallback_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    saved: list[Path] = []
    try:
        for sign in signs:
            hint = HINTS.get(sign, "")
            while True:
                _, key = _show(cap, [f"Signer {signer}  next: {sign.upper()}  x{reps}", hint,
                                     "SPACE start   S skip   Q quit"])
                if key == ord("q"):
                    return saved
                if key in (ord("s"), ord(" ")):
                    break
            if key == ord("s"):
                continue
            first = next_rep(out, signer, sign)
            for r in range(first, first + reps):
                end = time.monotonic() + countdown
                while time.monotonic() < end:
                    _, key = _show(cap, [f"{sign.upper()}  {r - first + 1}/{reps}",
                                         f"get ready... {end - time.monotonic():.1f}"], (0, 220, 255))
                    if key == ord("q"):
                        return saved
                path = out / f"signer{signer}_{sign}_{r:02d}.mp4"
                frames, stamps = [], []
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    frame, _ = _show(cap, [f"REC {sign.upper()}  {r - first + 1}/{reps}"], (0, 0, 255))
                    frames.append(frame)
                    stamps.append(time.monotonic())
                write_clip(path, frames, stamps, fallback_fps)
                saved.append(path)
                end = time.monotonic() + rest
                while time.monotonic() < end:
                    _show(cap, ["saved", f"{path.name}"], (0, 220, 0))
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return saved
