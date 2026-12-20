"""python -m ai.gestures <command> ...

  download-models                 fetch MediaPipe model files into models/
  spike VIDEO                     tonight's distance test: which method finds hands, how often
  extract VIDEO -o DIR            pose + hand landmarks -> DIR/landmarks.json.gz
  detect LANDMARKS -o FILE        landmarks -> gestures.json
  run VIDEO -o DIR                extract + detect in one go
  live [--source 0]               webcam view of what the rules see
  evaluate GESTURES LABELS.csv    precision and recall against hand labels
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .extract import STRATEGIES


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ai.gestures", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("download-models")

    s = sub.add_parser("spike", help="distance test")
    s.add_argument("video")
    s.add_argument("--fps", type=float, default=10.0)
    s.add_argument("--max-seconds", type=float)
    s.add_argument("--out", help="annotated video path (default: next to the input, *_spike.mp4)")
    s.add_argument("--json", help="summary JSON path")
    s.add_argument("--methods", default="full,crop,holistic")

    for name in ("extract", "run"):
        e = sub.add_parser(name)
        e.add_argument("video")
        e.add_argument("-o", "--out-dir", required=True)
        e.add_argument("--fps", type=float, default=15.0)
        e.add_argument("--strategy", choices=STRATEGIES, default="auto")
        e.add_argument("--mirrored", action="store_true", help="video is selfie-mirrored")

    d = sub.add_parser("detect")
    d.add_argument("landmarks")
    d.add_argument("-o", "--out", required=True)
    d.add_argument("--min-score", type=float)
    d.add_argument("--keep-resting", action="store_true", help="also classify hands hanging below the waist")

    lv = sub.add_parser("live")
    lv.add_argument("--source", default="0", help="camera index or a video file")
    lv.add_argument("--strategy", choices=STRATEGIES, default="full")
    lv.add_argument("--max-frames", type=int)
    lv.add_argument("--no-window", action="store_true", help="print labels instead of opening a window")

    ev = sub.add_parser("evaluate")
    ev.add_argument("gestures")
    ev.add_argument("labels")
    ev.add_argument("--iou", type=float, default=0.5)
    ev.add_argument("--match-hand", action="store_true")
    ev.add_argument("--json")

    a = ap.parse_args(argv)

    if a.cmd == "download-models":
        from .assets import download_models
        download_models()
        return 0

    if a.cmd == "spike":
        from .spike import print_summary, run_spike
        out = a.out or str(Path(a.video).with_name(Path(a.video).stem + "_spike.mp4"))
        summary = run_spike(a.video, a.fps, out, a.json, a.max_seconds, tuple(a.methods.split(",")))
        print_summary(summary)
        return 0

    if a.cmd in ("extract", "run"):
        from .extract import extract_video
        out_dir = Path(a.out_dir)
        lm = extract_video(a.video, out_dir / "landmarks.json.gz", a.fps, a.strategy, a.mirrored)
        if a.cmd == "run":
            from .detect import detect_gestures, write_json
            doc = detect_gestures(lm)
            write_json(doc, out_dir / "gestures.json")
            _print_gestures(doc, out_dir / "gestures.json")
        return 0

    if a.cmd == "detect":
        from .detect import DetectParams, detect_gestures, write_json
        from .extract import load_landmarks
        p = DetectParams(skip_resting=not a.keep_resting)
        if a.min_score is not None:
            p.min_score = a.min_score
        doc = detect_gestures(load_landmarks(a.landmarks), p)
        write_json(doc, a.out)
        _print_gestures(doc, a.out)
        return 0

    if a.cmd == "live":
        from .live import run_live
        rows = run_live(a.source, a.strategy, max_frames=a.max_frames, show=not a.no_window)
        if a.no_window:
            from collections import Counter
            print(f"{len(rows)} frames:", dict(Counter(r["label"] for r in rows)))
        return 0

    if a.cmd == "evaluate":
        from .evaluate import evaluate_files, load_labels, print_report
        if not load_labels(a.labels):
            print(f"{a.labels} has no labels (only comments?). Label the recorded lecture first.", file=sys.stderr)
            return 2
        rep = evaluate_files(a.gestures, a.labels, a.iou, a.match_hand)
        print_report(rep)
        if a.json:
            Path(a.json).write_text(json.dumps(rep, indent=1), encoding="utf-8")
        return 0
    return 1


def _print_gestures(doc: dict, path) -> None:
    print(f"wrote {path}: {len(doc['events'])} events {doc['stats']['events_by_label']}")


if __name__ == "__main__":
    from .._quiet import quiet_native_logs
    quiet_native_logs()
    sys.exit(main())
