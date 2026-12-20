"""python -m ai.fusion --transcript T --gestures G [--signs S] [--visuals V] -o events.json"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .fuse import FuseParams, fuse


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ai.fusion", description=__doc__)
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--gestures", required=True)
    ap.add_argument("--signs")
    ap.add_argument("--visuals")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--window", type=float, default=FuseParams.window_s)
    a = ap.parse_args(argv)
    doc = fuse(_load(a.transcript), _load(a.gestures), _load(a.signs), _load(a.visuals), FuseParams(window_s=a.window))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {a.out}: {len(doc['events'])} events {dict(Counter(e['type'] for e in doc['events']))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
