"""Live webcam view: landmarks, gesture label, score and finger count, in real time.

Use it to try gestures and see what the rules make of them. Press q to quit.
"""
from __future__ import annotations

import time
from collections import Counter, deque
from typing import Optional

import cv2

from .drawing import draw_hand, draw_pose, put_text
from .extract import LandmarkExtractor
from .features import hand_features
from .rules import DEFAULT_MIN_SCORE, classify
from .temporal import raised_score


def run_live(source: str | int = 0, strategy: str = "full", min_score: float = DEFAULT_MIN_SCORE,
             max_frames: Optional[int] = None, show: bool = True) -> list[dict]:
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video source {source!r}")
    history = {"left": deque(maxlen=7), "right": deque(maxlen=7)}
    log: list[dict] = []
    started = time.monotonic()
    n = 0
    with LandmarkExtractor(strategy=strategy, video_mode=True) as ex:
        while max_frames is None or n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            h, w = frame.shape[:2]
            out = ex.process(frame, time.monotonic() - started)
            canvas = frame.copy()
            lines = []
            if out["pose"]:
                draw_pose(canvas, out["pose"])
                for side in ("left", "right"):
                    s = raised_score(out["pose"], side, w, h)
                    if s is not None and s >= 0.5:
                        lines.append(f"{side}: raised hand ({s:.2f})")
            for hand in out["hands"]:
                feat = hand_features(hand["world"], hand["pts"], w, h)
                fl = classify(feat, min_score)
                history[hand["side"]].append(fl.label)
                steady = Counter(history[hand["side"]]).most_common(1)[0][0]
                draw_hand(canvas, hand["pts"])
                lines.append(f"{hand['side']}: {steady} ({fl.label} {fl.score:.2f}, fingers {fl.finger_count})")
                log.append({"frame": n, "side": hand["side"], "label": fl.label, "score": fl.score,
                            "fingers": fl.finger_count})
            if show:
                canvas = cv2.flip(canvas, 1)  # mirror the display only, so it feels like a mirror
                for i, line in enumerate(lines or ["no hands"]):
                    put_text(canvas, line, (15, 30 + 28 * i))
                put_text(canvas, "q to quit", (15, canvas.shape[0] - 15))
                cv2.imshow("TeachLens gestures", canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    cap.release()
    if show:
        cv2.destroyAllWindows()
    return log
