"""transcript.json + gestures.json (+ signs.json, visuals.json) -> events.json

Rules. A gesture alone never makes an interpretation; speech has to support it.
- pointing_reference: a pointing gesture within `window_s` of a deictic word
  ("this", "here", "look"...). If visuals.json has boxed content near that time and the
  fingertip ray passes close to a box, that box becomes the target (geometry, inferred).
- enumeration: at least two ordinal words ("first", "second"...) each matched by a hand
  showing that many fingers within `window_s`, in increasing order.
- emphasis: an emphasis phrase ("important", "remember"...). Gestures within `window_s`
  (beat strokes, pointing, raised hand) are added as evidence; without one the event is
  speech-only, and `modalities` says so.
- sign: every recognised sign, with the speech around it as context.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

from ai.gestures.rules import count_for
from ai.gestures.schemas import EventsFile, TranscriptFile, VisualsFile

from .lexicon import DEICTIC, EMPHASIS, ITEM_STOPWORDS, ORDINALS

SCORE_MEANING = ("Lowest score among the event's evidence that has one: gesture pattern scores, "
                 "sign probabilities, Transcribe word confidences and the geometry fit. "
                 "Each evidence item keeps its own score and meaning.")

_NORM = re.compile(r"[^a-z0-9]+")


@dataclass
class FuseParams:
    window_s: float = 1.5            # speech-gesture pairing window
    emphasis_window_s: float = 2.0
    enum_max_gap_s: float = 45.0     # longest pause between items of one list
    target_max_dist: float = 0.08    # fingertip ray to box, as a fraction of the frame diagonal
    target_time_s: float = 5.0       # how far from the gesture a visual frame may be


@dataclass
class W:
    text: str
    norm: str
    start: float
    end: float
    conf: Optional[float]
    seg: str
    idx: int


def norm_word(s: str) -> str:
    return _NORM.sub("", s.lower())


def flatten_words(transcript: dict) -> list[W]:
    """All words in time order. Segments without word timings get evenly spread words."""
    out: list[W] = []
    for seg in TranscriptFile.model_validate(transcript).segments:
        if seg.words:
            items = [(w.word, w.start, w.end, w.confidence) for w in seg.words]
        else:
            tokens = seg.text.split()
            step = (seg.end - seg.start) / max(len(tokens), 1)
            items = [(tok, seg.start + i * step, seg.start + (i + 1) * step, None) for i, tok in enumerate(tokens)]
        for text, s, e, c in items:
            n = norm_word(text)
            if n:
                out.append(W(text, n, float(s), float(e), c, seg.id, len(out)))
    out.sort(key=lambda w: w.start)
    for i, w in enumerate(out):
        w.idx = i
    return out


def snippet(words: list[W], i: int, before: int = 4, after: int = 6) -> str:
    seg = words[i].seg
    lo, hi = i, i
    while lo > 0 and i - lo < before and words[lo - 1].seg == seg:
        lo -= 1
    while hi < len(words) - 1 and hi - i < after and words[hi + 1].seg == seg:
        hi += 1
    return " ".join(w.text for w in words[lo:hi + 1])


def _speech_ev(w: W, detail: str) -> dict:
    return {"kind": "detected", "source": "speech", "ref": w.seg, "score": w.conf, "detail": detail}


def _gesture_ev(g: dict, detail: Optional[str] = None) -> dict:
    return {"kind": "detected", "source": "gesture", "ref": g["id"], "score": g.get("score"),
            "detail": detail or f"{g['label']} ({g.get('hand') or 'body'}) {g['start']:.1f}-{g['end']:.1f}s"}


def _overlaps(g: dict, t0: float, t1: float) -> bool:
    return g["start"] <= t1 and g["end"] >= t0


def _segments_between(words: list[W], t0: float, t1: float) -> list[str]:
    seen = []
    for w in words:
        if w.end >= t0 and w.start <= t1 and w.seg not in seen:
            seen.append(w.seg)
    return seen


# ---------------------------------------------------------------------- pointing target

def boxes_near(visuals: Optional[dict], t: float, max_dt: float) -> tuple[Optional[str], list[dict]]:
    if not visuals:
        return None, []
    frames = VisualsFile.model_validate(visuals).frames
    best = None
    for f in frames:
        items = [{"kind": "equation", "text": e.latex, "box": e.box} for e in f.equations if e.box] + \
                [{"kind": r.kind, "text": r.text, "box": r.box} for r in f.regions if r.box]
        if items and abs(f.t - t) <= max_dt and (best is None or abs(f.t - t) < abs(best[0].t - t)):
            best = (f, items)
    return (best[0].frame_id, best[1]) if best else (None, [])


def resolve_target(fingertip, direction, boxes: list[dict], width: int, height: int,
                   max_dist: float) -> Optional[tuple[dict, float]]:
    """Box the fingertip is on or points at, with distance as a fraction of the frame diagonal."""
    tip = np.array([fingertip[0] * width, fingertip[1] * height])
    d = np.asarray(direction, dtype=float)
    d = d / (np.linalg.norm(d) or 1.0)
    diag = float(np.hypot(width, height))
    best = None
    for b in boxes:
        x0, y0, x1, y1 = b["box"]
        x0, x1, y0, y1 = x0 * width, x1 * width, y0 * height, y1 * height
        if x0 <= tip[0] <= x1 and y0 <= tip[1] <= y1:
            dist = 0.0
        else:
            # closest point of the box to the ray from the fingertip
            dist = np.inf
            for s in np.linspace(0, diag, 200):
                p = tip + s * d
                q = np.array([np.clip(p[0], x0, x1), np.clip(p[1], y0, y1)])
                dist = min(dist, float(np.linalg.norm(p - q)))
            # being near the fingertip also counts, even if the ray misses
            q = np.array([np.clip(tip[0], x0, x1), np.clip(tip[1], y0, y1)])
            dist = min(dist, float(np.linalg.norm(tip - q)))
        frac = dist / diag
        if best is None or frac < best[1]:
            best = (b, frac)
    return best if best and best[1] <= max_dist else None


# ---------------------------------------------------------------------- the rules

def pointing_references(words, gestures, visuals, video, p: FuseParams) -> list[dict]:
    events = []
    deictic = [w for w in words if w.norm in DEICTIC]
    for g in gestures:
        if g["label"] != "point":
            continue
        mid = (g["start"] + g["end"]) / 2
        near = [w for w in deictic if _overlaps(g, w.start - p.window_s, w.end + p.window_s)]
        if not near:
            continue
        w = min(near, key=lambda w: abs((w.start + w.end) / 2 - mid))
        said = snippet(words, w.idx)
        start, end = min(g["start"], w.start), max(g["end"], w.end)
        evidence = [_gesture_ev(g), _speech_ev(w, f"said \u201c{said}\u201d")]
        target = None
        frame_id, boxes = boxes_near(visuals, mid, p.target_time_s)
        if boxes and g.get("pointing"):
            hit = resolve_target(g["pointing"]["fingertip"], g["pointing"]["direction"], boxes,
                                 video["width"], video["height"], p.target_max_dist)
            if hit:
                box, frac = hit
                target = {"kind": box["kind"], "text": box["text"], "box": box["box"], "frame_id": frame_id}
                evidence.append({"kind": "inferred", "source": "geometry", "ref": frame_id,
                                 "score": round(1 - frac / p.target_max_dist, 3),
                                 "detail": f"fingertip ray passes {frac:.1%} of the frame diagonal from the {box['kind']}"})
        what = f"the {target['kind']} {target['text']}" if target else "something"
        events.append({
            "start": round(start, 3), "end": round(end, 3), "type": "pointing_reference",
            "summary": f"Points at {what} while saying \u201c{said}\u201d",
            "modalities": ["gesture", "speech"] + (["visual"] if target else []),
            "evidence": evidence, "target": target,
            "segment_ids": _segments_between(words, start, end),
        })
    return events


def enumerations(words, gestures, p: FuseParams) -> list[dict]:
    hands = [g for g in gestures if count_for(g["label"], g.get("finger_count")) is not None]
    matches = []
    for w in words:
        n = ORDINALS.get(w.norm)
        if n is None:
            continue
        for g in hands:
            if count_for(g["label"], g.get("finger_count")) == n and _overlaps(g, w.start - p.window_s, w.end + p.window_s):
                matches.append((w, g, n))
                break
    events, run = [], []
    for m in matches + [None]:
        if m is not None and run and m[2] == run[-1][2] + 1 and m[0].start - run[-1][0].end <= p.enum_max_gap_s:
            run.append(m)
            continue
        if len(run) >= 2:
            events.append(_enumeration_event(words, run))
        run = [m] if m is not None else []
    return events


def _item_after(words: list[W], i: int) -> str:
    out = []
    for w in words[i + 1:i + 6]:
        if w.seg != words[i].seg or w.norm in ORDINALS:
            break
        if w.norm in ITEM_STOPWORDS and not out:
            continue
        if w.norm in ITEM_STOPWORDS:
            break
        out.append(w.text.strip(",.;:!?"))
        if len(out) == 2:
            break
    return " ".join(out)


def _enumeration_event(words, run) -> dict:
    items = [_item_after(words, w.idx) for w, _, _ in run]
    start = min(min(w.start, g["start"]) for w, g, _ in run)
    end = max(max(w.end, g["end"]) for w, g, _ in run)
    evidence = []
    for w, g, n in run:
        evidence.append(_speech_ev(w, f"said \u201c{w.text}\u201d"))
        evidence.append(_gesture_ev(g, f"showed {n} finger{'s' if n > 1 else ''} ({g['label']}, {g.get('hand')})"))
    listing = ", ".join(f"{n}. {item or '?'}" for (_, _, n), item in zip(run, items))
    return {
        "start": round(start, 3), "end": round(end, 3), "type": "enumeration",
        "summary": f"Numbered list, counted on fingers: {listing}",
        "modalities": ["speech", "gesture"], "evidence": evidence, "items": items,
        "segment_ids": _segments_between(words, start, end),
    }


def emphases(words, gestures, p: FuseParams) -> list[dict]:
    support = [g for g in gestures if g["label"] in ("emphasis", "point", "raised_hand")]
    cues = []
    for i, w in enumerate(words):
        for phrase in EMPHASIS:
            if tuple(x.norm for x in words[i:i + len(phrase)]) == phrase:
                cues.append((w, words[i + len(phrase) - 1]))
                break
    events = []
    for first, last in cues:
        if events and events[-1]["_seg"] == first.seg:
            continue  # one emphasis event per sentence
        near = [g for g in support if _overlaps(g, first.start - p.emphasis_window_s, last.end + p.emphasis_window_s)]
        said = snippet(words, first.idx, 6, 8)
        start = min([first.start] + [g["start"] for g in near])
        end = max([last.end] + [g["end"] for g in near])
        evidence = [_speech_ev(first, f"said \u201c{said}\u201d")] + [_gesture_ev(g) for g in near]
        events.append({
            "start": round(start, 3), "end": round(end, 3), "type": "emphasis",
            "summary": f"Stresses: \u201c{said}\u201d" + (f" with {', '.join(sorted({g['label'] for g in near}))}" if near else ""),
            "modalities": ["speech"] + (["gesture"] if near else []), "evidence": evidence,
            "segment_ids": _segments_between(words, start, end), "_seg": first.seg,
        })
    for e in events:
        e.pop("_seg")
    return events


def sign_events(words, signs: Optional[dict]) -> list[dict]:
    if not signs:
        return []
    out = []
    for s in signs["events"]:
        near = [w for w in words if w.end >= s["start"] - 1 and w.start <= s["end"] + 1]
        evidence = [{"kind": "detected", "source": "sign", "ref": s["id"], "score": s["score"],
                     "detail": f"sign '{s['label']}' recognised ({s.get('hand')} hand)"}]
        if near:
            evidence.append(_speech_ev(near[0], "speech around the sign: \u201c"
                                       + " ".join(w.text for w in near[:12]) + "\u201d"))
        out.append({
            "start": s["start"], "end": s["end"], "type": "sign",
            "summary": f"Sign: {s['label']}",
            "modalities": ["sign"] + (["speech"] if near else []), "evidence": evidence,
            "segment_ids": _segments_between(words, s["start"], s["end"]),
        })
    return out


def fuse(transcript: dict, gestures: dict, signs: Optional[dict] = None, visuals: Optional[dict] = None,
         params: Optional[FuseParams] = None) -> dict:
    p = params or FuseParams()
    words = flatten_words(transcript)
    g_events = gestures["events"]
    video = gestures["video"]
    events = (pointing_references(words, g_events, visuals, video, p)
              + enumerations(words, g_events, p)
              + emphases(words, g_events, p)
              + sign_events(words, signs))
    frames = VisualsFile.model_validate(visuals).frames if visuals else []
    for e in events:
        scores = [ev["score"] for ev in e["evidence"] if ev.get("score") is not None]
        e["score"] = round(min(scores), 3) if scores else None
        e["frame_ids"] = [f.frame_id for f in frames if e["start"] - 2 <= f.t <= e["end"] + 2]
        e["source"] = "inferred"
    events.sort(key=lambda e: (e["start"], e["type"]))
    for i, e in enumerate(events, 1):
        e["id"] = f"e{i:04d}"
    doc = {"schema_version": 1, "params": asdict(p), "score_meaning": SCORE_MEANING, "events": events}
    EventsFile.model_validate(doc)
    return doc
