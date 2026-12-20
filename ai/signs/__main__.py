"""python -m ai.signs <command> ...

  record --signer ID --signs a,b,c,unknown     record clips from the webcam
  train DATA_DIR                               leave-one-signer-out test, then train on all clips
  infer LANDMARKS -o signs.json                find signs in a lecture's landmarks
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ai.gestures.assets import MODELS_DIR, REPO_ROOT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ai.signs", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("record")
    r.add_argument("--signer", required=True, help="your signer number, e.g. 1")
    r.add_argument("--signs", required=True, help="comma-separated, include 'unknown'")
    r.add_argument("--reps", type=int, default=20)
    r.add_argument("--seconds", type=float, default=2.0)
    r.add_argument("--out", default=str(REPO_ROOT / "data" / "signs"))
    r.add_argument("--camera", type=int, default=0)

    t = sub.add_parser("train")
    t.add_argument("data_dir")
    t.add_argument("--model-out", default=str(MODELS_DIR / "signs.joblib"))
    t.add_argument("--report-out", default=str(MODELS_DIR / "signs_report.json"))
    t.add_argument("--cache", default=str(REPO_ROOT / "data" / "cache" / "sign_landmarks"))
    t.add_argument("--classifier", choices=["logreg", "mlp"], default="logreg")
    t.add_argument("--threshold", type=float, default=0.6)

    i = sub.add_parser("infer")
    i.add_argument("landmarks")
    i.add_argument("-o", "--out", required=True)
    i.add_argument("--model", default=str(MODELS_DIR / "signs.joblib"))
    i.add_argument("--hop", type=float, default=0.25)

    a = ap.parse_args(argv)

    if a.cmd == "record":
        from .record import record
        saved = record(a.signer, [s.strip().lower() for s in a.signs.split(",") if s.strip()],
                       a.reps, a.seconds, a.out, a.camera)
        print(f"saved {len(saved)} clips to {a.out}")
        return 0

    if a.cmd == "train":
        from .dataset import find_clips
        from .train import print_report, train
        clips = find_clips(a.data_dir)
        if not clips:
            print(f"no clips named signer<ID>_<sign>_<NN>.mp4 under {a.data_dir}", file=sys.stderr)
            return 1
        rep = train(clips, a.model_out, a.report_out, a.cache, a.classifier, a.threshold)
        print_report(rep)
        print(f"model: {a.model_out}\nreport: {a.report_out}")
        return 0

    if a.cmd == "infer":
        from ai.gestures.extract import load_landmarks
        from .infer import detect_signs
        doc = detect_signs(load_landmarks(a.landmarks), a.model, a.hop)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(doc, indent=1), encoding="utf-8")
        print(f"wrote {a.out}: {len(doc['events'])} sign events")
        return 0
    return 1


if __name__ == "__main__":
    from .._quiet import quiet_native_logs
    quiet_native_logs()
    sys.exit(main())
