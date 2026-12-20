"""Synthetic hands and lectures with known answers, for logic tests."""
from __future__ import annotations

import numpy as np

MCP = {"index": (-0.025, -0.085), "middle": (0.0, -0.09), "ring": (0.022, -0.085), "pinky": (0.042, -0.075)}
SEG = (0.04, 0.025, 0.022)


def _finger(mcp_xy, extended: bool) -> list[np.ndarray]:
    base = np.array([mcp_xy[0], mcp_xy[1], 0.0])
    pts = [base]
    up, toward = np.array([0, -1.0, 0]), np.array([0, 0, 1.0])
    angles = (0, 0, 0) if extended else (80, 180, 240)  # cumulative bend in degrees
    for length, ang in zip(SEG, angles):
        a = np.radians(ang)
        d = np.cos(a) * up + np.sin(a) * toward
        pts.append(pts[-1] + length * d)
    return pts


def hand_world(ext: dict[str, bool]) -> np.ndarray:
    w = np.zeros((21, 3))
    w[1] = (-0.02, -0.02, 0)
    w[2] = (-0.045, -0.04, 0)
    if ext.get("thumb"):
        d = np.array([-0.6, -0.8, 0.0])
        w[3], w[4] = w[2] + 0.035 * d, w[2] + 0.065 * d
    else:  # folded across the palm
        w[3], w[4] = (-0.03, -0.07, 0.02), (-0.005, -0.075, 0.03)
    for name, start in zip(("index", "middle", "ring", "pinky"), (5, 9, 13, 17)):
        w[start:start + 4] = _finger(MCP[name], ext.get(name, False))
    return w


def hand_obs(ext: dict[str, bool], side: str = "right", centre=(0.5, 0.5), scale: float = 2.0,
             flip_vertical: bool = False) -> dict:
    world = hand_world(ext)
    if side == "left":  # a left hand is the mirror image of a right hand
        world[:, 0] *= -1
    xy = world[:, :2] * scale * (-1 if flip_vertical else 1)
    pts = np.column_stack([centre[0] + xy[:, 0], centre[1] + xy[:, 1], world[:, 2]])
    return {"side": side, "score": 0.99, "source": "full", "pts": pts.round(5).tolist(), "world": world.round(5).tolist()}


SHAPES = {
    "point": {"index": True},
    "two": {"index": True, "middle": True},
    "three": {"index": True, "middle": True, "ring": True},
    "open_palm": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
    "fist": {},
    "thumbs_up": {"thumb": True},
}
