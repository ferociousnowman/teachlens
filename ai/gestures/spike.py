"""Tonight's distance test: are hands detectable at lecture distance, and with which method?

For every sampled frame, the pose model says which wrists are in view. For each visible
wrist, we check whether each method found a hand there:
  full      HandLandmarker on the whole frame
  crop      pose finds the wrist, HandLandmarker runs on an enlarged crop around it
  holistic  HolisticLandmarker (pose and hands in one model)
The detection rate is hands found / wrists visible. An annotated video lets you check by eye.
"""
from __future__ import annotations

import json
import time
from collections import namedtuple
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .drawing import draw_box, draw_hand, draw_pose, put_text
from .extract import LandmarkExtractor, hand_crop_box
from .video import iter_frames, probe

_LM = namedtuple("_LM", "x y z visibility")
COLORS = {"full": (0, 220, 0), "crop": (255, 220, 0), "holistic": (255, 0, 255)}
METHODS = ("full", "crop", "holistic")


def _near(hand: dict, wrist_px: np.ndarray, radius: float, w: int, h: int) -> bool:
    x, y = hand["pts"][0][0] * w, hand["pts"][0][1] * h
    return float(np.hypot(x - wrist_px[0], y - wrist_px[1])) <= radius


def run_spike(video: str | Path, sample_fps: float = 10.0, out_video: Optional[str | Path] = None,
              out_json: Optional[str | Path] = None, max_seconds: Optional[float] = None,
              methods=METHODS) -> dict:
    meta = probe(video)
    w, h = meta.width, meta.height
    extractors = {m: LandmarkExtractor(strategy=m, video_mode=True) for m in methods}
    # the crop extractor also gives the reference pose; make sure one exists
    reference = extractors.get("crop") or LandmarkExtractor(strategy="crop", video_mode=True)
    writer = None
    if out_video:
        Path(out_video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), sample_fps, (w, h))

    visible = 0
    hits = {m: 0 for m in methods}
    secs = {m: 0.0 for m in methods}
    palm_px: list[float] = []
    frames = pose_frames = 0
    try:
        for t, frame in iter_frames(video, sample_fps, end=max_seconds):
            frames += 1
            outs = {}
            for m, ex in extractors.items():
                t0 = time.perf_counter()
                outs[m] = ex.process(frame, t)
                secs[m] += time.perf_counter() - t0
            ref = outs["crop"] if "crop" in outs else reference.process(frame, t)
            pose = ref["pose"]
            canvas = frame.copy() if writer else None
            if pose:
                pose_frames += 1
                lms = [_LM(*p) for p in pose]
                if canvas is not None:
                    draw_pose(canvas, pose)
                for side in ("left", "right"):
                    box = hand_crop_box(lms, side, w, h)
                    if box is None:
                        continue
                    visible += 1
                    x0, y0, size = box
                    wrist = np.array([pose[15 if side == "left" else 16][0] * w, pose[15 if side == "left" else 16][1] * h])
                    radius = max(0.35 * size, 15.0)
                    for m in methods:
                        if any(_near(hd, wrist, radius, w, h) for hd in outs[m]["hands"]):
                            hits[m] += 1
                    if canvas is not None:
                        draw_box(canvas, (x0, y0, x0 + size, y0 + size))
            for m in methods:
                for hd in outs[m]["hands"]:
                    p = np.array(hd["pts"])[:, :2] * [w, h]
                    palm_px.append(float(np.linalg.norm(p[9] - p[0])))
                    if canvas is not None:
                        draw_hand(canvas, hd["pts"], COLORS[m], 1 if m != "crop" else 2)
            if canvas is not None:
                y = 30
                for m in methods:
                    put_text(canvas, f"{m}: {len(outs[m]['hands'])} hand(s)", (15, y), COLORS[m]); y += 28
                put_text(canvas, f"t={t:.1f}s", (15, y))
                writer.write(canvas)
    finally:
        for ex in extractors.values():
            ex.close()
        if reference not in extractors.values():
            reference.close()
        if writer:
            writer.release()

    rates = {m: (hits[m] / visible if visible else None) for m in methods}
    summary = {
        "video": meta.as_dict(),
        "sample_fps": sample_fps,
        "frames_checked": frames,
        "frames_with_pose": pose_frames,
        "wrists_visible": visible,
        "detection_rate": {m: (None if r is None else round(r, 3)) for m, r in rates.items()},
        "ms_per_frame": {m: round(1000 * secs[m] / max(frames, 1), 1) for m in methods},
        "palm_length_px_median": round(float(np.median(palm_px)), 1) if palm_px else None,
        "annotated_video": str(out_video) if out_video else None,
    }
    summary["recommendation"] = recommend(summary)
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def recommend(s: dict) -> str:
    if not s["frames_with_pose"]:
        return ("No person found by the pose model. For a lecture shot, frame the instructor waist-up. "
                "For a close-up webcam clip, use strategy 'full'.")
    rates = {m: r for m, r in s["detection_rate"].items() if r is not None}
    best = max(rates, key=rates.get)
    r = rates[best]
    if r >= 0.8:
        return f"Hands are detectable at this distance. Use strategy '{best}' ({r:.0%} of visible wrists)."
    if r >= 0.5:
        return (f"Marginal: best is '{best}' at {r:.0%}. Move the camera closer or zoom in, then re-run "
                f"and compare the median palm length (now {s['palm_length_px_median']} px).")
    return (f"Too far: best is '{best}' at {r:.0%}. Move the camera much closer or zoom in. "
            "Pose-only gestures (raised hand, emphasis) still work at this distance.")


def print_summary(s: dict) -> None:
    print(f"frames checked: {s['frames_checked']}  with pose: {s['frames_with_pose']}  visible wrists: {s['wrists_visible']}")
    for m, r in s["detection_rate"].items():
        rate = "n/a" if r is None else f"{r:.0%}"
        print(f"  {m:9s} detection {rate:>5s}   {s['ms_per_frame'][m]:6.1f} ms/frame")
    print(f"median palm length: {s['palm_length_px_median']} px")
    print(f"=> {s['recommendation']}")
    if s.get("annotated_video"):
        print(f"annotated video: {s['annotated_video']}")
