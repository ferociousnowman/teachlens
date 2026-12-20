"""Fusion rules on a scripted lecture where the right answers are known."""
from __future__ import annotations

from ai.fusion.fuse import fuse

VIDEO = {"path": "x.mp4", "fps": 30.0, "width": 1920, "height": 1080, "frame_count": 0, "duration": 300.0}


def _segment(seg_id, start, text, step=0.4, conf=0.95):
    words = [{"word": w, "start": round(start + i * step, 2), "end": round(start + i * step + step * 0.9, 2),
              "confidence": conf} for i, w in enumerate(text.split())]
    return {"id": seg_id, "start": words[0]["start"], "end": words[-1]["end"], "text": text, "words": words}


TRANSCRIPT = {"segments": [
    _segment("seg1", 20.0, "Heat escapes in three ways: first conduction, second convection, and third radiation."),
    _segment("seg2", 50.0, "Look at this equation for the wall."),
    _segment("seg3", 80.0, "The window glass is thin and cold."),
    _segment("seg4", 140.0, "This is extremely important for the exam."),
    _segment("seg5", 190.0, "Any question so far?"),
]}
# seg1 word times: first=22.0, conduction=22.4, second=22.8, convection=23.2, third=24.0, radiation=24.4


def _g(i, label, start, end, **kw):
    return {"id": f"g{i:04d}", "start": start, "end": end, "label": label, "hand": "right", "score": 0.9,
            "source": "detected", **kw}


GESTURES = {"video": VIDEO, "events": [
    _g(1, "point", 21.6, 22.6, finger_count=1, pointing={"fingertip": [0.5, 0.5], "direction": [0, -1]}),
    _g(2, "two", 22.7, 23.6, finger_count=2),
    _g(3, "three", 23.8, 24.8, finger_count=3),
    # pointing up at the equation box above the fingertip
    _g(4, "point", 50.2, 51.6, finger_count=1, pointing={"fingertip": [0.40, 0.60], "direction": [0.0, -1.0]}),
    # pointing with no deictic word nearby: must not become an event
    _g(5, "point", 80.4, 81.0, finger_count=1, pointing={"fingertip": [0.4, 0.6], "direction": [0, -1]}),
    _g(6, "emphasis", 140.5, 141.8),
]}
VISUALS = {"frames": [{"frame_id": "frame_0050", "t": 49.0, "equations": [
    {"latex": "Q = \\Delta T / R", "box": [0.35, 0.20, 0.55, 0.30]},
    {"latex": "R = R_1 + R_2", "box": [0.70, 0.20, 0.90, 0.30]},
]}]}
SIGNS = {"events": [{"id": "s0001", "start": 189.5, "end": 191.5, "label": "question", "score": 0.82,
                     "hand": "right", "source": "detected"}]}


def test_fusion_scripted_lecture():
    doc = fuse(TRANSCRIPT, GESTURES, SIGNS, VISUALS)
    by_type = {}
    for e in doc["events"]:
        by_type.setdefault(e["type"], []).append(e)

    enum = by_type["enumeration"]
    assert len(enum) == 1
    assert enum[0]["items"] == ["conduction", "convection", "radiation"]
    assert enum[0]["modalities"] == ["speech", "gesture"]

    refs = by_type["pointing_reference"]
    targeted = [e for e in refs if e["target"]]
    assert len(targeted) == 1
    assert targeted[0]["target"]["text"] == "Q = \\Delta T / R"
    assert targeted[0]["segment_ids"] == ["seg2"]
    assert any(ev["source"] == "geometry" and ev["kind"] == "inferred" for ev in targeted[0]["evidence"])
    assert "frame_0050" in targeted[0]["frame_ids"]
    # the pointing at 80 s has no deictic word: no event around it
    assert not [e for e in doc["events"] if 79 <= e["start"] <= 82]

    emph = [e for e in by_type["emphasis"] if e["segment_ids"] == ["seg4"]]
    assert len(emph) == 1 and emph[0]["modalities"] == ["speech", "gesture"]

    sign = by_type["sign"]
    assert sign[0]["summary"] == "Sign: question" and "seg5" in sign[0]["segment_ids"]

    for e in doc["events"]:
        assert e["source"] == "inferred"
        assert e["score"] == min(ev["score"] for ev in e["evidence"] if ev["score"] is not None)
    assert [e["id"] for e in doc["events"]] == [f"e{i:04d}" for i in range(1, len(doc["events"]) + 1)]


def test_no_speech_no_events():
    silent = {"segments": [_segment("s1", 0.0, "okay")]}
    doc = fuse(silent, GESTURES)
    assert doc["events"] == []


def test_far_pointing_gets_no_target():
    gestures = {"video": VIDEO, "events": [
        _g(4, "point", 50.2, 51.6, finger_count=1, pointing={"fingertip": [0.10, 0.90], "direction": [-1.0, 0.0]})]}
    refs = [e for e in fuse(TRANSCRIPT, gestures, None, VISUALS)["events"] if e["type"] == "pointing_reference"]
    assert len(refs) == 1 and refs[0]["target"] is None
    assert refs[0]["summary"].startswith("Points at something")
