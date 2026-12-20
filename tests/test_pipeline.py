from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.app.config import Settings
from backend.app.contracts import TranscriptFile
from backend.app.quiz import clean_questions, generate_quiz, parse_json_list, score_quiz
from backend.pipeline import runner
from backend.pipeline.keyframes import add_frames_at, extract_keyframes, frame_id
from backend.pipeline.media import clean_video, make_test_video, probe
from backend.pipeline.slides import candidate_terms
from backend.pipeline.transcribe import to_transcript, vocabulary_phrase, vocabulary_phrases
from tests.fakes import FakeGemini, transcribe_raw
from tools.validate import validate_dir

LECTURE = [
    (0.5, "Today we look at heat loss in winter."),
    (3.5, "There are three ways heat escapes."),
    (6.0, "First, conduction. Second, convection. Third, radiation."),
    (12.0, "This is important, so remember it."),
]


def test_clean_video_makes_constant_30_fps_h264(tmp_path):
    src = make_test_video(tmp_path / "phone.mp4", seconds=2, rate=24)
    info = clean_video(src, tmp_path / "video.mp4")
    assert info.fps == 30 and info.video_codec == "h264" and info.has_audio and info.audio_codec == "aac"
    assert abs(info.duration - 2.0) < 0.1
    raw = (tmp_path / "video.mp4").read_bytes()
    assert raw.find(b"moov") < raw.find(b"mdat"), "+faststart puts the index first so the browser can seek"


def test_clean_video_without_audio(tmp_path):
    src = make_test_video(tmp_path / "silent.mp4", seconds=1, audio=False)
    info = clean_video(src, tmp_path / "video.mp4")
    assert info.fps == 30 and not info.has_audio


def test_probe_rejects_non_video(tmp_path):
    bad = tmp_path / "notes.mp4"
    bad.write_text("not a video")
    with pytest.raises(ValueError):
        probe(bad)


def test_transcript_segments_keep_punctuation_out_of_words():
    doc = to_transcript(transcribe_raw(LECTURE), job_name="job-1", language="en-IN", duration=20)
    TranscriptFile.model_validate(doc)
    segs = doc["segments"]
    assert segs[0]["text"] == "Today we look at heat loss in winter."
    assert all(w["word"].isalpha() for s in segs for w in s["words"])
    assert [s["id"] for s in segs] == [f"s{i:04d}" for i in range(1, len(segs) + 1)]
    assert any(s["text"].startswith("First, conduction. Second, convection.") for s in segs)
    assert segs[-1]["start"] == pytest.approx(12.0)
    for s in segs:
        assert s["start"] <= s["end"]
        assert s["words"][0]["start"] == s["start"] and s["words"][-1]["end"] == s["end"]


def test_transcript_splits_on_long_pause_and_at_15_seconds():
    raw = transcribe_raw([(0.0, "one two three"), (5.0, "four five six")])
    assert len(to_transcript(raw)["segments"]) == 2
    long_raw = transcribe_raw([(0.0, " ".join(["word"] * 80))])
    segs = to_transcript(long_raw)["segments"]
    assert len(segs) == 2 and all(s["end"] - s["start"] <= 15.0 for s in segs)


def test_transcript_feeds_fusion():
    from ai.fusion.fuse import fuse
    transcript = to_transcript(transcribe_raw(LECTURE))
    gestures = {"video": {"path": "v.mp4", "fps": 30, "width": 1280, "height": 720, "frame_count": 600, "duration": 20},
                "events": [{"id": "g1", "start": 6.0, "end": 6.6, "label": "point", "score": 0.9, "finger_count": 1},
                           {"id": "g2", "start": 6.9, "end": 7.5, "label": "two", "score": 0.9, "finger_count": 2},
                           {"id": "g3", "start": 7.8, "end": 8.4, "label": "three", "score": 0.9, "finger_count": 3}]}
    events = fuse(transcript, gestures)["events"]
    enum = [e for e in events if e["type"] == "enumeration"]
    assert enum and enum[0]["items"][:3] == ["conduction", "convection", "radiation"]


def test_vocabulary_phrases():
    assert vocabulary_phrase("thermal resistance") == "thermal-resistance"
    assert vocabulary_phrase("Stefan-Boltzmann law") == "Stefan-Boltzmann-law"
    assert vocabulary_phrase("Q = ΔT/R") is None
    assert vocabulary_phrase("2024") is None
    assert vocabulary_phrases(["U-value", "u value", "conduction", "Conduction"]) == ["U-value", "conduction"]


def test_slide_terms():
    text = """Heat Loss in Winter
    Thermal Resistance of a wall: R = L / k
    Stefan-Boltzmann law for radiation. Insulation and insulation materials.
    Convection currents; convection currents near windows"""
    terms = candidate_terms(text)
    assert "Thermal Resistance" in terms and "Stefan-Boltzmann" in terms
    assert "insulation" in [t.lower() for t in terms]
    assert "the" not in terms


def _board_video(path: Path, fps: int = 10, seconds: int = 12) -> Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    rng = np.random.default_rng(0)
    for i in range(fps * seconds):
        img = np.full((180, 320, 3), 60, np.uint8)
        cv2.putText(img, "Q = dT / R", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        if i >= 6 * fps:
            img[:] = 200
            cv2.rectangle(img, (30, 30), (290, 150), (0, 0, 0), 3)
            cv2.putText(img, "Radiation", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        noise = rng.integers(-3, 4, img.shape)
        w.write(np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8))
    w.release()
    return path


def test_keyframes_interval_scene_change_and_dedup(tmp_path):
    video = _board_video(tmp_path / "board.mp4")
    doc = extract_keyframes(video, tmp_path, s3_prefix="lectures/x/")
    reasons = [(f["reason"], f["t"]) for f in doc["frames"]]
    assert reasons[0] == ("first", 0.0)
    assert ("scene_change", 6.0) in reasons
    assert len(doc["frames"]) == 2, f"static stretches must be deduplicated, got {reasons}"
    f0 = doc["frames"][0]
    assert f0["frame_id"] == "f0000000" and (tmp_path / f0["file"]).exists()
    assert f0["s3_key"] == "lectures/x/frames/f0000000.jpg"


def test_new_writing_on_the_board_is_kept(tmp_path):
    path, fps = tmp_path / "writing.mp4", 10
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360))
    rng = np.random.default_rng(1)
    for i in range(fps * 8):
        img = np.full((360, 640, 3), 235, np.uint8)
        cv2.putText(img, "Q = dT / R", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
        if i >= 3 * fps:
            cv2.putText(img, "R = L / k", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
        w.write(np.clip(img.astype(int) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8))
    w.release()
    reasons = [(f["reason"], f["t"]) for f in extract_keyframes(path, tmp_path)["frames"]]
    assert reasons == [("first", 0.0), ("interval", 5.0)]


def test_gesture_frames_added_unless_one_is_near(tmp_path):
    video = _board_video(tmp_path / "board.mp4")
    doc = extract_keyframes(video, tmp_path)
    doc2, added = add_frames_at(video, doc, tmp_path, [3.0, 6.3])
    assert added == 1
    g = [f for f in doc2["frames"] if f["reason"] == "gesture"]
    assert [f["frame_id"] for f in g] == [frame_id(3.0)] and (tmp_path / g[0]["file"]).exists()
    assert [f["t"] for f in doc2["frames"]] == sorted(f["t"] for f in doc2["frames"])


QUIZ_REPLY = """```json
[
 {"type": "mcq", "question": "Which way does heat flow?", "options": ["Hot to cold", "Cold to hot", "Both", "Neither"],
  "answer": 0, "explanation": "The lecture says heat flows from hot to cold.", "topic": "heat flow", "source_time": 3.5},
 {"type": "mcq", "question": "Bad index", "options": ["a", "b", "c"], "answer": 7, "explanation": "", "source_time": 1},
 {"type": "mcq", "question": "Outside the lecture", "options": ["a", "b", "c"], "answer": 1, "explanation": "", "source_time": 999},
 {"type": "true_false", "question": "Radiation needs air.", "options": ["yes", "no"], "answer": "False",
  "explanation": "Radiation crosses empty space.", "topic": "radiation", "source_time": 6.0},
 {"type": "mcq", "question": "Answer given as text", "options": ["Conduction", "Convection", "Radiation"],
  "answer": "Radiation", "explanation": "Third way.", "source_time": 7}
]
```"""


def test_quiz_questions_are_validated_not_repaired():
    qs = clean_questions(parse_json_list(QUIZ_REPLY), duration=20)
    assert [q["question"] for q in qs] == ["Which way does heat flow?", "Radiation needs air.", "Answer given as text"]
    assert qs[1]["options"] == ["True", "False"] and qs[1]["answer"] == 1
    assert qs[2]["answer"] == 2
    assert all(q["source"] == "inferred" for q in qs)


def test_generate_and_score_quiz():
    fake = FakeGemini(QUIZ_REPLY)
    transcript = to_transcript(transcribe_raw(LECTURE), duration=20)
    quiz = generate_quiz(fake, "gemini-3.5-flash-lite", "lec_1", transcript, n=2)
    assert len(quiz["questions"]) == 2 and quiz["model"] == "gemini-3.5-flash-lite"
    prompt = fake.calls[0]["contents"]
    assert "[0.5s] Today we look at heat loss in winter." in prompt
    res = score_quiz(quiz, [0, 0], "student-1")
    assert (res["score"], res["total"]) == (1, 2)
    assert res["results"][1] == {"id": "q2", "chosen": 0, "answer": 1, "correct": False,
                                 "explanation": "Radiation crosses empty space.", "source_time": 6.0}


def test_quiz_fails_cleanly_on_unusable_reply():
    with pytest.raises(RuntimeError):
        generate_quiz(FakeGemini("Sorry, I cannot help."), "m", "lec_1",
                      to_transcript(transcribe_raw(LECTURE)))


def _ctx(tmp_path, video=None, **kw) -> runner.Context:
    settings = Settings(data_dir=tmp_path)
    return runner.Context(lecture_id="t", work_dir=tmp_path / "t", settings=settings, raw_video=video,
                          log_fn=lambda m: None, **kw)


def test_runner_local_without_transcript(tmp_path, monkeypatch):
    video = make_test_video(tmp_path / "in.mp4", seconds=1)
    monkeypatch.setattr(runner.STAGE_BY_NAME["landmarks"], "fn", lambda ctx: ctx.path("landmarks.json.gz").write_bytes(b"x") or "fake")
    monkeypatch.setattr(runner.STAGE_BY_NAME["gestures"], "fn", lambda ctx: ctx.write_json("gestures.json", {"events": []}) and "fake")
    monkeypatch.setattr(runner.STAGE_BY_NAME["visuals"], "fn", lambda ctx: (_ for _ in ()).throw(runner.SkipStage("visual analysis not part of this test")))
    res = runner.run_pipeline(_ctx(tmp_path, video))
    state = {k: v["state"] for k, v in res.items()}
    assert state["ingest"] == "done" and state["keyframes"] == "done" and state["gestures"] == "done"
    assert state["transcribe"] == "skipped" and state["fusion"] == "skipped"
    assert res["fusion"]["message"] == "needs transcript.json"
    assert state["visuals"] == "skipped" and "not part of this test" in res["visuals"]["message"]
    assert (tmp_path / "t" / "pipeline.log").exists()


def test_runner_failure_skips_what_depends_on_it(tmp_path, monkeypatch):
    video = make_test_video(tmp_path / "in.mp4", seconds=1)

    def boom(ctx):
        raise RuntimeError("camera too far")

    monkeypatch.setattr(runner.STAGE_BY_NAME["landmarks"], "fn", boom)
    res = runner.run_pipeline(_ctx(tmp_path, video))
    assert res["landmarks"]["state"] == "failed" and "camera too far" in res["landmarks"]["message"]
    assert res["gestures"]["state"] == "skipped" and res["signs"]["state"] == "skipped"
    assert res["keyframes"]["state"] == "done", "the other branch keeps going"


def test_runner_reuses_until_an_input_changes(tmp_path, monkeypatch):
    video = make_test_video(tmp_path / "in.mp4", seconds=1)
    calls = []
    monkeypatch.setattr(runner.STAGE_BY_NAME["landmarks"], "fn",
                        lambda ctx: calls.append("lm") or ctx.path("landmarks.json.gz").write_bytes(b"x") or "fake")
    monkeypatch.setattr(runner.STAGE_BY_NAME["gestures"], "fn",
                        lambda ctx: calls.append("g") or ctx.write_json("gestures.json", {"events": []}) and "fake")
    runner.run_pipeline(_ctx(tmp_path, video))
    runner.run_pipeline(_ctx(tmp_path, video))
    assert calls == ["lm", "g"], "second run reuses everything"
    import os
    import time
    lm = tmp_path / "t" / "landmarks.json.gz"
    later = time.time() + 5
    os.utime(lm, (later, later))
    res = runner.run_pipeline(_ctx(tmp_path, video))
    assert calls == ["lm", "g", "g"] and res["gestures"]["message"] == "fake"


class _Shelf:
    def __init__(self):
        self.keys = set()
        self.artifacts = []

    def list_names(self, lecture_id):
        return sorted(k.split(f"lectures/{lecture_id}/", 1)[1] for k in self.keys)

    def put_file(self, path, key):
        self.keys.add(key)

    def set_stage(self, lecture_id, name, status):
        pass

    def update_lecture(self, lecture_id, **fields):
        if "artifacts" in fields:
            self.artifacts = fields["artifacts"]


def test_rerunning_one_stage_keeps_the_other_artifacts_listed(tmp_path, monkeypatch):
    video = make_test_video(tmp_path / "in.mp4", seconds=1)
    monkeypatch.setattr(runner.STAGE_BY_NAME["landmarks"], "fn", lambda ctx: ctx.path("landmarks.json.gz").write_bytes(b"x") or "fake")
    monkeypatch.setattr(runner.STAGE_BY_NAME["gestures"], "fn", lambda ctx: ctx.write_json("gestures.json", {"events": []}) and "fake")
    shelf = _Shelf()
    runner.run_pipeline(_ctx(tmp_path, video, storage=shelf, db=shelf))
    full = set(shelf.artifacts)
    assert {"video.mp4", "frames.json", "landmarks.json.gz", "gestures.json"} <= full
    uploads = set(shelf.keys)
    res = runner.run_pipeline(_ctx(tmp_path, video, storage=shelf, db=shelf), only=["gestures"])
    assert res["landmarks"]["message"] == "not rerun; using existing files"
    assert set(shelf.artifacts) == full
    assert shelf.keys == uploads


def test_hook_stage_runs_member3_module(tmp_path, monkeypatch):
    pkg = tmp_path / "hooks" / "fakevis"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "stage.py").write_text(
        "import json\n"
        "def run(work_dir, lecture_id):\n"
        "    (work_dir / 'visuals.json').write_text(json.dumps({'frames': []}))\n"
        "    return 'analysed 0 frames'\n")
    monkeypatch.syspath_prepend(str(tmp_path / "hooks"))
    ctx = _ctx(tmp_path)
    ctx.work_dir.mkdir(parents=True)
    with pytest.raises(runner.SkipStage):
        runner.hook_stage("notbuilt.stage", "visuals.json")(ctx)
    assert runner.hook_stage("fakevis.stage", "visuals.json")(ctx) == "analysed 0 frames"
    assert "already in the folder" in runner.hook_stage("notbuilt.stage", "visuals.json")(ctx)


def test_validator_checks_files_and_cross_references(tmp_path):
    transcript = to_transcript(transcribe_raw(LECTURE), duration=20)
    (tmp_path / "transcript.json").write_text(json.dumps(transcript), encoding="utf-8")
    events = {"schema_version": 1, "params": {}, "score_meaning": "", "events": [{
        "id": "e0001", "start": 6.0, "end": 8.0, "type": "enumeration", "summary": "three ways",
        "modalities": ["speech"], "evidence": [], "segment_ids": ["s0003", "s9999"], "frame_ids": []}]}
    (tmp_path / "events.json").write_text(json.dumps(events), encoding="utf-8")
    checked, problems = validate_dir(tmp_path)
    assert checked == ["transcript.json", "events.json"]
    assert problems == ["event e0001: segment ids not in transcript.json: ['s9999']"]
    (tmp_path / "events.json").write_text('{"events": "nope"}', encoding="utf-8")
    assert validate_dir(tmp_path)[1][0].startswith("events.json:")
