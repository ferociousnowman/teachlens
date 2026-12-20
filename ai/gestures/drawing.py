"""Draw landmarks on frames, for the distance test, the live view and debugging."""
from __future__ import annotations

import cv2
import numpy as np

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
              (18, 19), (19, 20), (0, 17)]
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]


def _px(pt, w, h):
    return int(round(pt[0] * w)), int(round(pt[1] * h))


def draw_hand(img: np.ndarray, pts, color=(0, 220, 0), thickness=2) -> None:
    h, w = img.shape[:2]
    for a, b in HAND_EDGES:
        cv2.line(img, _px(pts[a], w, h), _px(pts[b], w, h), color, thickness, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, _px(p, w, h), max(2, thickness + 1), color, -1, cv2.LINE_AA)


def draw_pose(img: np.ndarray, pose, color=(200, 120, 0), min_vis=0.5) -> None:
    h, w = img.shape[:2]
    for a, b in POSE_EDGES:
        if pose[a][3] >= min_vis and pose[b][3] >= min_vis:
            cv2.line(img, _px(pose[a], w, h), _px(pose[b], w, h), color, 2, cv2.LINE_AA)


def draw_box(img: np.ndarray, box_px, color=(0, 200, 255)) -> None:
    x0, y0, x1, y1 = (int(v) for v in box_px)
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)


def put_text(img: np.ndarray, text: str, org, color=(255, 255, 255), scale=0.6) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
