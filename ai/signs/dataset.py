"""Find recorded sign clips and turn each into a landmark sequence (cached).

Clip file names: signer<ID>_<sign>_<rep>.mp4, for example signer2_question_07.mp4.
Use the sign name "unknown" for clips of ordinary hand movement that is not a sign.
"""
from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ai.gestures.extract import LandmarkExtractor
from ai.gestures.video import iter_frames, probe

CLIP_RE = re.compile(r"^signer(?P<signer>[A-Za-z0-9]+)_(?P<sign>[A-Za-z0-9-]+)_(?P<rep>\d+)\.(mp4|avi|mov|mkv)$", re.I)
UNKNOWN = "unknown"


@dataclass
class Clip:
    path: Path
    signer: str
    sign: str
    rep: int


def find_clips(root: str | Path) -> list[Clip]:
    clips = []
    for path in sorted(Path(root).rglob("*")):
        m = CLIP_RE.match(path.name)
        if m:
            clips.append(Clip(path, m["signer"], m["sign"].lower(), int(m["rep"])))
    return clips


def clip_landmarks(clip: Clip, cache_dir: Optional[str | Path] = None, strategy: str = "full") -> dict:
    """{"video": meta, "frames": [...]} for every frame of the clip. Cached by file size and mtime."""
    stat = clip.path.stat()
    cache = None
    if cache_dir:
        cache = Path(cache_dir) / f"{clip.path.stem}.{stat.st_size}.{int(stat.st_mtime)}.{strategy}.json.gz"
        if cache.exists():
            with gzip.open(cache, "rt", encoding="utf-8") as f:
                return json.load(f)
    meta = probe(clip.path)
    with LandmarkExtractor(strategy=strategy, video_mode=True) as ex:
        frames = [ex.process(frame, t) for t, frame in iter_frames(clip.path, 0)]
    doc = {"video": meta.as_dict(), "frames": frames}
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(cache, "wt", encoding="utf-8") as f:
            json.dump(doc, f, separators=(",", ":"))
    return doc
