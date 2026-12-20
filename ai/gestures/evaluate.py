"""Score gestures.json against hand labels.

Labels CSV columns: start,end,label[,hand]  (seconds or m:ss; hand is left/right, optional;
rows starting with # are comments).
A detected event matches a labelled one when the labels agree and their time overlap
(intersection over union) is at least `iou`. Each event matches at most once.
Only labels that appear in the CSV are scored; others are listed as unscored.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import get_args

from .schemas import GestureLabel


def parse_time(text: str) -> float:
    """Seconds from '83.5', '1:23.5' or '0:01:23.5' (what a video player shows)."""
    secs = 0.0
    for part in text.strip().split(":"):
        secs = secs * 60 + float(part)
    return secs


def load_labels(path: str | Path) -> list[dict]:
    """CSV with columns start,end,label[,hand]. Times in seconds or m:ss. Rows whose first cell
    starts with '#', and blank rows, are skipped. Labels must be gesture labels from schemas.py."""
    valid = set(get_args(GestureLabel))
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for n, r in enumerate(csv.DictReader(f), start=2):
            first = (r.get("start") or "").strip()
            if not first or first.startswith("#"):
                continue
            label = (r.get("label") or "").strip()
            if label not in valid:
                raise ValueError(f"{path} line {n}: unknown label {label!r}; use one of {sorted(valid)}")
            row = {"start": parse_time(first), "end": parse_time(r["end"]), "label": label}
            if row["end"] <= row["start"]:
                raise ValueError(f"{path} line {n}: end must be after start")
            if (r.get("hand") or "").strip():
                row["hand"] = r["hand"].strip().lower()
            rows.append(row)
    return rows


def iou(a: dict, b: dict) -> float:
    inter = max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    union = max(a["end"], b["end"]) - min(a["start"], b["start"])
    return inter / union if union > 0 else 0.0


def evaluate(pred: list[dict], gold: list[dict], iou_thresh: float = 0.5, match_hand: bool = False) -> dict:
    scored = sorted({g["label"] for g in gold})
    per = {}
    tot_tp = tot_fp = tot_fn = 0
    for label in scored:
        P = [p for p in pred if p["label"] == label]
        G = [g for g in gold if g["label"] == label]
        pairs = []
        for i, p in enumerate(P):
            for j, g in enumerate(G):
                if match_hand and g.get("hand") and p.get("hand") and g["hand"] != p["hand"]:
                    continue
                v = iou(p, g)
                if v >= iou_thresh:
                    pairs.append((v, i, j))
        used_p, used_g = set(), set()
        for v, i, j in sorted(pairs, reverse=True):
            if i not in used_p and j not in used_g:
                used_p.add(i); used_g.add(j)
        tp, fp, fn = len(used_p), len(P) - len(used_p), len(G) - len(used_g)
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None and rec is not None else None)
        per[label] = {"labelled": len(G), "detected": len(P), "tp": tp, "fp": fp, "fn": fn,
                      "precision": _r(prec), "recall": _r(rec), "f1": _r(f1)}
        tot_tp += tp; tot_fp += fp; tot_fn += fn
    micro_p = tot_tp / (tot_tp + tot_fp) if tot_tp + tot_fp else None
    micro_r = tot_tp / (tot_tp + tot_fn) if tot_tp + tot_fn else None
    return {
        "iou_threshold": iou_thresh,
        "match_hand": match_hand,
        "per_label": per,
        "overall": {"tp": tot_tp, "fp": tot_fp, "fn": tot_fn, "precision": _r(micro_p), "recall": _r(micro_r)},
        "unscored_detected_labels": sorted({p["label"] for p in pred} - set(scored)),
    }


def _r(v):
    return None if v is None else round(v, 3)


def print_report(rep: dict) -> None:
    print(f"match: same label, time overlap (IoU) >= {rep['iou_threshold']}")
    print(f"{'label':12s} {'labelled':>8s} {'detected':>8s} {'precision':>9s} {'recall':>7s}")
    for label, r in rep["per_label"].items():
        fmt = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
        print(f"{label:12s} {r['labelled']:8d} {r['detected']:8d} {fmt(r['precision']):>9s} {fmt(r['recall']):>7s}")
    o = rep["overall"]
    print(f"overall: precision {o['precision']}, recall {o['recall']} (tp {o['tp']}, fp {o['fp']}, fn {o['fn']})")
    if rep["unscored_detected_labels"]:
        print(f"not scored (no labels for them): {', '.join(rep['unscored_detected_labels'])}")


def evaluate_files(pred_path: str | Path, labels_path: str | Path, iou_thresh: float = 0.5,
                   match_hand: bool = False) -> dict:
    pred = json.loads(Path(pred_path).read_text(encoding="utf-8"))["events"]
    return evaluate(pred, load_labels(labels_path), iou_thresh, match_hand)
