"""Pose and hand landmarks from video frames.

Strategies:
- crop:     PoseLandmarker finds the wrists; a square crop around each wrist is enlarged
            and HandLandmarker runs on it. Works when hands are small in a wide lecture shot.
- full:     HandLandmarker on the whole frame. Best for close-up webcam clips.
- holistic: HolisticLandmarker (pose and both hands in one model).
- auto:     crop where the pose shows a wrist in frame, full frame when it finds nothing.

Sides are the person's own left and right, as MediaPipe's pose and hand models both
report them for a normal (non-mirrored) camera. Pass mirrored=True for selfie-mirrored video.
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from .assets import model_path
from .schemas import LandmarksFile
from .video import iter_frames, probe

STRATEGIES = ("auto", "crop", "full", "holistic")

# PoseLandmarker indices (person-centric)
NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 0, 11, 12, 13, 14, 15, 16
L_PINKY, R_PINKY, L_INDEX, R_INDEX = 17, 18, 19, 20
POSE_HAND = {
    "left": dict(wrist=L_WRIST, elbow=L_ELBOW, index=L_INDEX, pinky=L_PINKY),
    "right": dict(wrist=R_WRIST, elbow=R_ELBOW, index=R_INDEX, pinky=R_PINKY),
}


def _r(v: float, nd: int = 4) -> float:
    return round(float(v), nd)


def _swap(side: str) -> str:
    return "right" if side == "left" else "left"


def in_frame(lm, margin: float = 0.0) -> bool:
    return -margin <= lm.x <= 1 + margin and -margin <= lm.y <= 1 + margin


def wrist_visible(pose, side: str, min_vis: float = 0.5) -> bool:
    lm = pose[POSE_HAND[side]["wrist"]]
    return lm.visibility >= min_vis and in_frame(lm)


def hand_crop_box(pose, side: str, width: int, height: int, min_vis: float = 0.5,
                  scale: float = 1.7) -> Optional[tuple[int, int, int]]:
    """Square crop (x0, y0, size) in pixels around one hand, from pose landmarks, or None."""
    if not wrist_visible(pose, side, min_vis):
        return None
    idx = POSE_HAND[side]
    px = lambda lm: np.array([lm.x * width, lm.y * height])  # noqa: E731
    wrist = px(pose[idx["wrist"]])
    shoulder_w = float(np.linalg.norm(px(pose[L_SHOULDER]) - px(pose[R_SHOULDER])))
    elbow_lm = pose[idx["elbow"]]
    forearm = float(np.linalg.norm(wrist - px(elbow_lm))) if elbow_lm.visibility >= 0.3 else 0.55 * shoulder_w
    forearm = max(forearm, 0.3 * shoulder_w, 24.0)
    knuck = [pose[idx["index"]], pose[idx["pinky"]]]
    if all(k.visibility >= 0.3 for k in knuck):
        center = wrist + 0.5 * (np.mean([px(k) for k in knuck], axis=0) - wrist)
    else:
        center = wrist
    size = int(round(max(scale * forearm, 48.0)))
    x0 = int(round(center[0] - size / 2))
    y0 = int(round(center[1] - size / 2))
    return x0, y0, size


def crop_square(rgb: np.ndarray, x0: int, y0: int, size: int, out: int) -> np.ndarray:
    """Crop a square that may run past the image edge (padded with black), resized to out x out."""
    h, w = rgb.shape[:2]
    canvas = np.zeros((size, size, 3), dtype=rgb.dtype)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + size, w), min(y0 + size, h)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    return cv2.resize(canvas, (out, out), interpolation=cv2.INTER_LINEAR)


class LandmarkExtractor:
    """Turns frames into {"t", "pose", "hands"} dicts matching schemas.FrameObs."""

    def __init__(self, strategy: str = "auto", mirrored: bool = False, video_mode: bool = True,
                 num_hands: int = 2, crop_px: int = 256, min_wrist_visibility: float = 0.5,
                 min_palm_frac: float = 0.08):
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}")
        self.strategy = strategy
        self.mirrored = mirrored
        self.video_mode = video_mode
        self.crop_px = crop_px
        self.min_vis = min_wrist_visibility
        # A real hand's palm (wrist to middle knuckle) measured 0.17-0.75 of the crop side in tests;
        # tiny phantom hands the model finds inside a badly placed crop measured 0.04-0.16.
        self.min_palm_frac = min_palm_frac
        self._last_ts = -1
        mode = vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE
        opt = lambda key: BaseOptions(model_asset_path=str(model_path(key)))  # noqa: E731
        self._pose = self._hand_full = self._hand_crop = self._holistic = None
        if strategy in ("crop", "auto"):
            self._pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=opt("pose"), running_mode=mode, num_poses=1))
            # Crops change position every frame, so the crop detector runs in IMAGE mode.
            self._hand_crop = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=opt("hand"), running_mode=vision.RunningMode.IMAGE, num_hands=1,
                min_hand_detection_confidence=0.4, min_hand_presence_confidence=0.4))
        if strategy in ("full", "auto"):
            self._hand_full = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=opt("hand"), running_mode=mode, num_hands=num_hands))
        if strategy == "holistic":
            self._holistic = vision.HolisticLandmarker.create_from_options(vision.HolisticLandmarkerOptions(
                base_options=opt("holistic"), running_mode=mode))

    # ------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        for task in (self._pose, self._hand_full, self._hand_crop, self._holistic):
            if task is not None:
                task.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ helpers
    def _detect(self, task, image, ts):
        return task.detect_for_video(image, ts) if self.video_mode else task.detect(image)

    def _side(self, side: str) -> str:
        return _swap(side) if self.mirrored else side

    @staticmethod
    def _hand_dict(side, score, source, lms, world, map_fn=None) -> dict:
        pts = []
        for lm in lms:
            x, y, z = (lm.x, lm.y, lm.z) if map_fn is None else map_fn(lm)
            pts.append([_r(x), _r(y), _r(z)])
        return {
            "side": side,
            "score": None if score is None else _r(score, 3),
            "source": source,
            "pts": pts,
            "world": [[_r(w.x, 5), _r(w.y, 5), _r(w.z, 5)] for w in world],
        }

    # ------------------------------------------------------------------ main entry
    def process(self, frame_bgr: np.ndarray, t: float) -> dict:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts = int(round(t * 1000))
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        out = {"t": round(float(t), 4), "pose": None, "hands": []}

        if self._holistic is not None:
            return self._process_holistic(image, ts, out)

        pose = None
        if self._pose is not None:
            pr = self._detect(self._pose, image, ts)
            if pr.pose_landmarks:
                pose = pr.pose_landmarks[0]
                out["pose"] = [[_r(p.x), _r(p.y), _r(p.z), _r(p.visibility, 3)] for p in pose]

        hands: list[dict] = []
        if pose is not None and self._hand_crop is not None:
            hands = self._crop_hands(rgb, pose)
        if self._hand_full is not None and (self.strategy == "full" or not hands):
            for hand in self._full_hands(image, ts):
                if all(np.hypot(hand["pts"][0][0] - h["pts"][0][0], hand["pts"][0][1] - h["pts"][0][1]) > 0.05
                       for h in hands):
                    hands.append(hand)
        out["hands"] = self._one_per_side(hands)
        return out

    def _full_hands(self, image, ts) -> list[dict]:
        res = self._detect(self._hand_full, image, ts)
        hands = []
        for lms, world, handed in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness):
            side = self._side(handed[0].category_name.lower())
            hands.append(self._hand_dict(side, handed[0].score, "full", lms, world))
        return hands

    def _crop_hands(self, rgb: np.ndarray, pose) -> list[dict]:
        h, w = rgb.shape[:2]
        hands = []
        for side in ("left", "right"):
            box = hand_crop_box(pose, side, w, h, self.min_vis)
            if box is None:
                continue
            x0, y0, size = box
            crop = crop_square(rgb, x0, y0, size, self.crop_px)
            res = self._hand_crop.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
            if not res.hand_landmarks:
                continue
            lms, world, handed = res.hand_landmarks[0], res.hand_world_landmarks[0], res.handedness[0]
            # The crop must contain this side's hand: its wrist has to sit near the pose wrist.
            pw = pose[POSE_HAND[side]["wrist"]]
            cx, cy = (pw.x * w - x0) / size, (pw.y * h - y0) / size
            if np.hypot(lms[0].x - cx, lms[0].y - cy) > 0.3:
                continue
            if np.hypot(lms[9].x - lms[0].x, lms[9].y - lms[0].y) < self.min_palm_frac:
                continue  # far too small for this arm: a phantom hand inside the crop
            mapper = lambda lm, x0=x0, y0=y0, size=size: ((x0 + lm.x * size) / w, (y0 + lm.y * size) / h, lm.z * size / w)  # noqa: E731
            hand = self._hand_dict(self._side(side), handed[0].score, "crop", lms, world, mapper)
            hand["_model_side"] = self._side(handed[0].category_name.lower())
            hands.append(hand)
        # When one wrist is hidden behind the other hand, both crops can find the same hand.
        if len(hands) == 2:
            a, b = hands
            if np.hypot(a["pts"][0][0] - b["pts"][0][0], a["pts"][0][1] - b["pts"][0][1]) < 0.04:
                agree = [h for h in hands if h["_model_side"] == h["side"]]
                hands = [agree[0]] if len(agree) == 1 else [max(hands, key=lambda h: h["score"] or 0)]
        for hand in hands:
            hand.pop("_model_side", None)
        return hands

    def _process_holistic(self, image, ts, out: dict) -> dict:
        r = self._detect(self._holistic, image, ts)
        if r.pose_landmarks:
            out["pose"] = [[_r(p.x), _r(p.y), _r(p.z), _r(getattr(p, "visibility", 1.0) or 0.0, 3)]
                           for p in r.pose_landmarks]
        for side, lms, world in (("left", r.left_hand_landmarks, r.left_hand_world_landmarks),
                                 ("right", r.right_hand_landmarks, r.right_hand_world_landmarks)):
            if lms and world:
                out["hands"].append(self._hand_dict(self._side(side), None, "holistic", lms, world))
        return out

    @staticmethod
    def _one_per_side(hands: list[dict]) -> list[dict]:
        best: dict[str, dict] = {}
        for hand in hands:
            cur = best.get(hand["side"])
            if cur is None or (hand["score"] or 0) > (cur["score"] or 0):
                best[hand["side"]] = hand
        return [best[s] for s in ("left", "right") if s in best]


# ---------------------------------------------------------------------- files

def extract_video(video: str | Path, out_path: str | Path, sample_fps: float = 15.0,
                  strategy: str = "auto", mirrored: bool = False, quiet: bool = False) -> dict:
    meta = probe(video)
    frames = []
    started = time.time()
    expected = max(1, int(meta.duration * sample_fps)) if meta.duration else None
    with LandmarkExtractor(strategy=strategy, mirrored=mirrored, video_mode=True) as ex:
        for i, (t, frame) in enumerate(iter_frames(video, sample_fps)):
            frames.append(ex.process(frame, t))
            if not quiet and i and i % 150 == 0:
                rate = i / (time.time() - started)
                eta = f", about {(expected - i) / rate:.0f}s left" if expected else ""
                print(f"  {i} frames at {rate:.1f} frames/s{eta}", file=sys.stderr)
    doc = {
        "schema_version": 1,
        "video": meta.as_dict(),
        "sample_fps": sample_fps,
        "mirrored": mirrored,
        "strategy": strategy,
        "frames": frames,
    }
    LandmarksFile.model_validate(doc)
    write_landmarks(doc, out_path)
    if not quiet:
        with_hands = sum(1 for f in frames if f["hands"])
        print(f"wrote {out_path}: {len(frames)} frames, {with_hands} with hands, "
              f"{time.time() - started:.1f}s", file=sys.stderr)
    return doc


def write_landmarks(doc: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(doc, f, separators=(",", ":"))


def load_landmarks(path: str | Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)
