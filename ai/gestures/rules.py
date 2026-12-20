"""Per-frame static gesture rules.

Each gesture is a finger pattern. Its score is the geometric mean, over the fingers the
pattern cares about, of how well each finger agrees (ext for "extended", 1 - ext for
"curled"). Thumbs up and down also multiply in a direction factor. The score says how
well the hand matches the pattern; it is not a calibrated probability.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .features import FINGER_ORDER, HandFeatures, sigmoid

TEMPLATES: dict[str, dict[str, int]] = {
    "point": {"index": 1, "middle": 0, "ring": 0, "pinky": 0},
    "two": {"index": 1, "middle": 1, "ring": 0, "pinky": 0},
    "open_palm": {"thumb": 1, "index": 1, "middle": 1, "ring": 1, "pinky": 1},
    "fist": {"thumb": 0, "index": 0, "middle": 0, "ring": 0, "pinky": 0},
    "thumbs_up": {"thumb": 1, "index": 0, "middle": 0, "ring": 0, "pinky": 0},
    "thumbs_down": {"thumb": 1, "index": 0, "middle": 0, "ring": 0, "pinky": 0},
}
HAND_LABELS = ("point", "two", "three", "four", "open_palm", "fist", "thumbs_up", "thumbs_down", "pinch")
LABEL_COUNT = {"point": 1, "two": 2, "three": 3, "four": 4, "open_palm": 5, "fist": 0}

DEFAULT_MIN_SCORE = 0.6


@dataclass
class FrameLabel:
    label: str                   # a HAND_LABELS entry, or "unknown"
    score: float                 # best pattern score
    finger_count: int
    scores: dict[str, float] = field(default_factory=dict)


def _geo_mean(values) -> float:
    v = np.clip(np.asarray(values, dtype=float), 1e-6, 1.0)
    return float(np.exp(np.mean(np.log(v))))


def template_score(ext: dict[str, float], pattern: dict[str, int]) -> float:
    return _geo_mean([ext[f] if want else 1.0 - ext[f] for f, want in pattern.items()])


def classify(feat: HandFeatures, min_score: float = DEFAULT_MIN_SCORE) -> FrameLabel:
    ext = feat.ext
    scores = {name: template_score(ext, pat) for name, pat in TEMPLATES.items()}
    scores["thumbs_up"] *= sigmoid((feat.thumb_up - 0.5) / 0.1)
    scores["thumbs_down"] *= sigmoid((-feat.thumb_up - 0.5) / 0.1)

    extended = [f for f in FINGER_ORDER if ext[f] >= 0.5]
    count = len(extended)
    certainty = _geo_mean([max(ext[f], 1.0 - ext[f]) for f in FINGER_ORDER])
    if count == 3:
        scores["three"] = certainty
    if count == 4:
        scores["four"] = certainty
    scores["pinch"] = feat.pinch

    label, best = max(scores.items(), key=lambda kv: kv[1])
    if best < min_score:
        label = "unknown"
    return FrameLabel(label=label, score=round(best, 4), finger_count=count,
                      scores={k: round(v, 4) for k, v in scores.items()})


def count_for(label: str, finger_count: Optional[int]) -> Optional[int]:
    """Number shown by a counting gesture, or None when the gesture is not a count."""
    if label in LABEL_COUNT:
        return LABEL_COUNT[label]
    return None
