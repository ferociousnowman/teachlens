"""Train the sign classifier and measure it honestly.

Evaluation is leave-one-signer-out: for each signer, train on everyone else and test on
that signer's clips. A random split would put the same person's near-identical clips on
both sides and overstate accuracy.

A prediction becomes "unknown" when the best probability is below `threshold`, or when
the best class is the recorded "unknown" class.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .dataset import UNKNOWN, Clip, clip_landmarks
from .features import T_DEFAULT, sequence_features

FEATURE_VERSION = 1


def make_model(kind: str = "logreg") -> Pipeline:
    if kind == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=2000, random_state=0)
    else:
        clf = LogisticRegression(C=0.5, max_iter=5000)
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def build_xy(clips: list[Clip], cache_dir: Optional[str | Path], T: int = T_DEFAULT, quiet: bool = False):
    X, y, groups, durations, skipped = [], [], [], [], []
    for i, clip in enumerate(clips, 1):
        doc = clip_landmarks(clip, cache_dir)
        v = sequence_features(doc["frames"], doc["video"]["width"], doc["video"]["height"], T)
        if v is None:
            skipped.append(clip.path.name)
            continue
        X.append(v); y.append(clip.sign); groups.append(clip.signer)
        durations.append(doc["video"]["duration"])
        if not quiet and i % 20 == 0:
            print(f"  {i}/{len(clips)} clips", file=sys.stderr)
    return np.asarray(X), np.asarray(y), np.asarray(groups), durations, skipped


def predict_with_threshold(model: Pipeline, X: np.ndarray, threshold: float) -> tuple[list[str], np.ndarray]:
    proba = model.predict_proba(X)
    classes = model.classes_
    best = proba.argmax(axis=1)
    labels = [UNKNOWN if proba[i, b] < threshold else str(classes[b]) for i, b in enumerate(best)]
    return labels, proba.max(axis=1)


def leave_one_signer_out(X, y, groups, kind: str = "logreg", threshold: float = 0.6) -> dict:
    signers = sorted(set(groups))
    if len(signers) < 2:
        raise ValueError("need clips from at least 2 signers for a fair test")
    labels = sorted({str(v) for v in y} | {UNKNOWN})
    index = {lab: i for i, lab in enumerate(labels)}
    confusion = np.zeros((len(labels), len(labels)), dtype=int)
    folds = []
    for held in signers:
        train, test = groups != held, groups == held
        if len(set(y[train])) < 2:
            continue
        model = make_model(kind).fit(X[train], y[train])
        pred, _ = predict_with_threshold(model, X[test], threshold)
        truth = list(y[test])
        for t, p in zip(truth, pred):
            confusion[index[t], index[p]] += 1
        known = [(t, p) for t, p in zip(truth, pred) if t != UNKNOWN]
        unk = [(t, p) for t, p in zip(truth, pred) if t == UNKNOWN]
        folds.append({
            "held_out_signer": str(held),
            "clips": len(truth),
            "accuracy": round(float(np.mean([t == p for t, p in zip(truth, pred)])), 3),
            "known_sign_accuracy": round(float(np.mean([t == p for t, p in known])), 3) if known else None,
            "unknown_rejected": round(float(np.mean([p == UNKNOWN for _, p in unk])), 3) if unk else None,
        })
    total = confusion.sum()
    known_rows = [index[lab] for lab in labels if lab != UNKNOWN]
    return {
        "protocol": "leave-one-signer-out",
        "threshold": threshold,
        "classifier": kind,
        "labels": labels,
        "folds": folds,
        "accuracy": round(float(np.trace(confusion) / total), 3) if total else None,
        "known_sign_accuracy": _ratio(sum(confusion[i, i] for i in known_rows), confusion[known_rows].sum()),
        "known_signs_wrongly_rejected": _ratio(confusion[known_rows, index[UNKNOWN]].sum(), confusion[known_rows].sum()),
        "unknown_rejected": _ratio(confusion[index[UNKNOWN], index[UNKNOWN]], confusion[index[UNKNOWN]].sum()),
        "confusion_matrix": {"rows_are_truth": True, "labels": labels, "counts": confusion.tolist()},
    }


def _ratio(a, b):
    return round(float(a) / float(b), 3) if b else None


def train(clips: list[Clip], model_out: str | Path, report_out: Optional[str | Path] = None,
          cache_dir: Optional[str | Path] = None, kind: str = "logreg", threshold: float = 0.6,
          T: int = T_DEFAULT, quiet: bool = False) -> dict:
    X, y, groups, durations, skipped = build_xy(clips, cache_dir, T, quiet)
    if len(X) == 0:
        raise ValueError("no usable clips: no hands were found in any of them")
    report = leave_one_signer_out(X, y, groups, kind, threshold)
    report["clips_used"] = int(len(X))
    report["clips_skipped_no_hands"] = skipped
    report["clips_per_sign"] = dict(sorted(Counter(y.tolist()).items()))
    report["signers"] = sorted(set(groups.tolist()))
    final = make_model(kind).fit(X, y)
    bundle = {
        "pipeline": final,
        "classes": [str(c) for c in final.classes_],
        "T": T,
        "threshold": threshold,
        "window_s": round(float(np.median(durations)), 2),
        "feature_version": FEATURE_VERSION,
        "loso": report,
    }
    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_out)
    if report_out:
        Path(report_out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def print_report(rep: dict) -> None:
    print(f"{rep['protocol']}, classifier {rep['classifier']}, threshold {rep['threshold']}")
    print(f"clips used: {rep['clips_used']} from signers {', '.join(rep['signers'])}; per sign: {rep['clips_per_sign']}")
    for f in rep["folds"]:
        print(f"  test on signer {f['held_out_signer']}: {f['clips']} clips, accuracy {f['accuracy']}, "
              f"known signs {f['known_sign_accuracy']}, unknown rejected {f['unknown_rejected']}")
    print(f"overall accuracy {rep['accuracy']}; known signs {rep['known_sign_accuracy']}; "
          f"known signs wrongly rejected {rep['known_signs_wrongly_rejected']}; unknown rejected {rep['unknown_rejected']}")
    labels = rep["confusion_matrix"]["labels"]
    print("confusion (rows = truth):")
    print("  " + " ".join(f"{lab[:8]:>8s}" for lab in [""] + labels))
    for lab, row in zip(labels, rep["confusion_matrix"]["counts"]):
        print("  " + f"{lab[:8]:>8s} " + " ".join(f"{v:8d}" for v in row))
    if rep["clips_skipped_no_hands"]:
        print(f"skipped (no hands found): {len(rep['clips_skipped_no_hands'])} clips")
