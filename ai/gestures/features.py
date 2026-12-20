"""Hand geometry: finger extension, thumb direction, pinch, pointing direction.

Finger shape uses MediaPipe's world landmarks (metres, hand-centred), so it does not
depend on how far the hand is from the camera. Directions on screen (thumb up or down,
where the index finger points) use image landmarks converted to pixels, because
"up" is defined by the image.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WRIST = 0
THUMB = (1, 2, 3, 4)  # CMC, MCP, IP, TIP
FINGERS = {
    "index": (5, 6, 7, 8),     # MCP, PIP, DIP, TIP
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")


def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at b in degrees; 180 means a straight line."""
    v1, v2 = a - b, c - b
    cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


@dataclass
class HandFeatures:
    ext: dict[str, float]        # 0..1, how extended each finger looks
    curl_deg: dict[str, float]   # total bend of each finger, degrees
    palm: float                  # wrist to middle knuckle, metres
    thumb_up: float              # cosine between thumb direction and screen up (-1..1)
    pinch: float                 # 0..1
    fingertip: tuple[float, float]   # index tip, normalised image coordinates
    direction: tuple[float, float]   # unit vector, index knuckle to tip, pixels
    wrist_xy: tuple[float, float]    # normalised image coordinates


def finger_extension(world: np.ndarray, palm: float) -> tuple[dict[str, float], dict[str, float]]:
    ext, curl = {}, {}
    wrist = world[WRIST]
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        bend = ((180 - joint_angle(world[mcp], world[pip], world[dip]))
                + (180 - joint_angle(world[pip], world[dip], world[tip]))
                + 0.5 * (180 - joint_angle(wrist, world[mcp], world[pip])))
        # Cue 1: joint angles. Straight is about 10-30 degrees, a fist about 200.
        by_angle = sigmoid((80.0 - bend) / 15.0)
        # Cue 2: reach. A straight finger's tip is well beyond its middle joint.
        reach = np.linalg.norm(world[tip] - wrist) / (np.linalg.norm(world[pip] - wrist) + 1e-9)
        by_reach = sigmoid((reach - 1.12) / 0.06)
        ext[name] = 0.5 * by_angle + 0.5 * by_reach
        curl[name] = bend
    # Thumb: distance of the tip from the palm centre, plus straightness.
    # Calibrated on sample photos: extended thumbs sat at 1.05-1.15 palm lengths with
    # 10 degrees of bend; thumbs tucked over the fingers at 0.70 with 46-65 degrees.
    cmc, mcp, ip, tip = THUMB
    t_bend = (180 - joint_angle(world[cmc], world[mcp], world[ip])) + (180 - joint_angle(world[mcp], world[ip], world[tip]))
    palm_centre = world[[0, 5, 9, 13, 17]].mean(axis=0)
    away = np.linalg.norm(world[tip] - palm_centre) / palm
    ext["thumb"] = 0.6 * sigmoid((away - 0.88) / 0.05) + 0.4 * sigmoid((35.0 - t_bend) / 10.0)
    curl["thumb"] = t_bend
    return ext, curl


def hand_features(world, pts, width: int, height: int) -> HandFeatures:
    world = np.asarray(world, dtype=float)
    pts = np.asarray(pts, dtype=float)
    palm = float(np.linalg.norm(world[9] - world[WRIST])) or 1e-6
    ext, curl = finger_extension(world, palm)

    px = pts[:, :2] * np.array([width, height], dtype=float)
    thumb_vec = px[4] - px[2]
    thumb_up = float(-thumb_vec[1] / (np.linalg.norm(thumb_vec) + 1e-9))

    tip_gap = np.linalg.norm(world[4] - world[8]) / palm
    index_reach = np.linalg.norm(world[8] - world[WRIST]) / palm
    pinch = sigmoid((0.28 - tip_gap) / 0.05) * sigmoid((index_reach - 1.0) / 0.1)

    point_vec = px[8] - px[5]
    norm = float(np.linalg.norm(point_vec)) or 1.0
    return HandFeatures(
        ext=ext, curl_deg=curl, palm=palm, thumb_up=thumb_up, pinch=float(pinch),
        fingertip=(float(pts[8, 0]), float(pts[8, 1])),
        direction=(float(point_vec[0] / norm), float(point_vec[1] / norm)),
        wrist_xy=(float(pts[0, 0]), float(pts[0, 1])),
    )
