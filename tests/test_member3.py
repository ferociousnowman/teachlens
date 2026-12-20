from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from ai.agent.service import chat
from ai.agent import service as agent_service
from ai.knowledge.stage import build_knowledge, run as build_stage
from ai.rag.retrieve import retrieve
from ai.rag.stage import run as index_stage
from ai.visual_analysis.stage import analyse_image, run as visual_stage
from backend.app import main
from backend.app.contracts import ChatRequest, ChunksFile, VisualFrame, VisualsFile
from backend.app.quiz import lecture_digest
from backend.app.storage import lecture_key
from tools.validate import validate_dir


TRANSCRIPT = {"segments": [
    {"id": "s1", "start": 0, "end": 8, "text": "Heat flow equals temperature difference divided by thermal resistance."},
    {"id": "s2", "start": 8, "end": 15, "text": "Look at this equation on the board."},
    {"id": "s3", "start": 20, "end": 27, "text": "A window is a parallel path for heat loss."},
]}
EVENTS = {"schema_version": 1, "params": {}, "score_meaning": "test event evidence", "events": [
    {"id": "e1", "start": 9, "end": 11, "type": "pointing_reference", "summary": "Points at the equation Q = ΔT / R",
     "modalities": ["speech", "gesture", "visual"], "evidence": [], "segment_ids": ["s2"],
     "frame_ids": ["f0010000"], "target": {"kind": "equation", "text": "Q = ΔT / R", "box": [.1, .2, .7, .4], "frame_id": "f0010000"}}
]}
VISUALS = {"frames": [{"frame_id": "f0010000", "t": 10, "content_types": ["board"],
                        "description": "An equation is written on the board", "equations": [{"latex": "Q = ΔT / R", "box": [.1, .2, .7, .4]}],
                        "topics": ["thermal resistance"]}]}


class MemoryStorage:
    def __init__(self, doc):
        self.doc = doc

    def exists(self, key):
        return key == lecture_key("lesson", "chunks.json")

    def get_json(self, key):
        assert key == lecture_key("lesson", "chunks.json")
        return self.doc


def test_knowledge_preserves_fused_evidence_and_source_times():
    chunks, notes = build_knowledge("lesson", TRANSCRIPT, EVENTS, VISUALS)
    parsed = ChunksFile.model_validate(chunks)
    assert parsed.chunks
    matching = [c for c in parsed.chunks if "Q = ΔT / R" in c.equations]
    assert matching and matching[0].start <= 10 <= matching[0].end
    assert "e1" in matching[0].model_extra["event_ids"]
    assert "f0010000" in matching[0].frame_ids
    assert any(n["kind"] == "formula" and n["frame_ids"] for n in notes["notes"])


def test_ocr_text_reaches_knowledge_and_quiz():
    visuals = {"frames": [{"frame_id": "f0010000", "t": 10, "content_types": ["text"],
                           "description": "Visible text: Thermal resistance",
                           "regions": [{"kind": "text", "text": "Thermal resistance", "box": [.1, .2, .7, .4]}]}]}
    chunks, _ = build_knowledge("lesson", TRANSCRIPT, visuals=visuals)
    assert any("Visible text: Thermal resistance" in chunk["text"] for chunk in chunks["chunks"])
    assert any(source["text"] == "Thermal resistance" for chunk in chunks["chunks"]
               for source in chunk["source_visuals"])
    assert "[10.0s] Thermal resistance" in lecture_digest(TRANSCRIPT, visuals=visuals)


def test_chat_uses_canonical_citation_and_refuses_missing_topic(monkeypatch):
    monkeypatch.setenv("TEACHLENS_TUTOR_MODE", "extractive")
    chunks, _ = build_knowledge("lesson", TRANSCRIPT, EVENTS, VISUALS)
    svc = SimpleNamespace(storage=MemoryStorage(chunks))
    answer = chat(ChatRequest(lecture_id="lesson", question="Explain the equation pointed to"), svc)
    assert answer.answerable and answer.citations
    source_times = [s["start"] for c in chunks["chunks"] for s in c["source_segments"] + c["source_events"] + c["source_visuals"]]
    assert answer.citations[0].start in source_times
    assert "Q = ΔT / R" in answer.answer
    refused = chat(ChatRequest(lecture_id="lesson", question="What about heat pumps?"), svc)
    assert not refused.answerable and not refused.citations


def test_chat_rejects_cross_lecture_knowledge(monkeypatch):
    monkeypatch.setenv("TEACHLENS_TUTOR_MODE", "extractive")
    chunks, _ = build_knowledge("other", TRANSCRIPT)
    with pytest.raises(HTTPException) as exc:
        chat(ChatRequest(lecture_id="lesson", question="heat flow"), SimpleNamespace(storage=MemoryStorage(chunks)))
    assert exc.value.status_code == 409


def test_visual_analysis_keeps_only_valid_boxes(monkeypatch):
    from ai.visual_analysis import stage as visual_module
    tsv = ("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
           "5\t1\t1\t1\t1\t1\t64\t72\t50\t36\t95\tQ\n"
           "5\t1\t1\t1\t1\t2\t120\t72\t30\t36\t95\t=\n"
           "5\t1\t1\t1\t1\t3\t160\t72\t40\t36\t95\t5\n"
           "5\t1\t1\t1\t1\t4\t600\t72\t80\t36\t95\toutside\n")
    monkeypatch.setattr(visual_module.subprocess, "run",
                        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=tsv, stderr=""))
    frame = analyse_image(Path("frame.jpg"), "f0010000", 10, 640, 360)
    VisualsFile(frames=[frame])
    assert frame.equations[0].latex == "Q = 5"
    assert frame.equations[0].box == [.1, .2, .3125, .3]
    assert len(frame.regions) == 1
    assert frame.model_extra["source"] == "ocr"

def test_retrieval_prioritizes_question_terms():
    chunks, _ = build_knowledge("lesson", TRANSCRIPT, EVENTS, VISUALS)
    hits = retrieve(chunks, "window parallel heat", limit=2)
    assert hits and "window" in hits[0]["chunk"]["text"].lower()


def test_extractive_definition_uses_explanation_not_intro_or_passing_mention(monkeypatch):
    monkeypatch.setenv("TEACHLENS_TUTOR_MODE", "extractive")
    transcript = {"segments": [
        {"id": "s1", "start": 0, "end": 4, "text": "Today we will learn what a linear equation is."},
        {"id": "s2", "start": 5, "end": 9, "text": "A linear equation is an algebraic equation of degree one."},
        {"id": "s3", "start": 10, "end": 14, "text": "Later it will be quadratic."},
    ]}
    chunks, _ = build_knowledge("lesson", transcript)
    svc = SimpleNamespace(storage=MemoryStorage(chunks))
    answer = chat(ChatRequest(lecture_id="lesson", question="What is a linear equation?"), svc)
    assert answer.answerable and "degree one" in answer.answer
    assert answer.citations[0].start == 5
    unrelated = chat(ChatRequest(lecture_id="lesson", question="What is a quadratic equation?"), svc)
    assert not unrelated.answerable and not unrelated.citations


def test_fastapi_chat_route_uses_member3_service(monkeypatch):
    monkeypatch.setenv("TEACHLENS_TUTOR_MODE", "extractive")
    chunks, _ = build_knowledge("lesson", TRANSCRIPT, EVENTS, VISUALS)

    class DB:
        def get_lecture(self, lecture_id):
            return {"lecture_id": lecture_id} if lecture_id == "lesson" else None

        def log_question(self, *args):
            pass

    svc = SimpleNamespace(storage=MemoryStorage(chunks), db=DB())
    monkeypatch.setattr(agent_service, "get_services", lambda: svc)
    response = main.chat(ChatRequest(lecture_id="lesson", question="Explain the equation pointed to"), svc)
    assert response.answerable and response.citations[0].frame_url == "/lectures/lesson/frames/f0010000"


def test_pipeline_hooks_write_contract_artifacts(tmp_path, monkeypatch):
    from ai.visual_analysis import stage as visual_module
    monkeypatch.setattr(visual_module, "get_settings", lambda: SimpleNamespace(tesseract_cmd=sys.executable))
    monkeypatch.setattr(visual_module, "analyse_image", lambda path, fid, t, width, height, command:
                        VisualFrame(frame_id=fid, t=t, content_types=["text"], description="Visible text: Q = 5",
                                    equations=[{"latex": "Q = 5", "box": [.1, .2, .7, .4]}],
                                    regions=[{"kind": "text", "text": "Q = 5", "box": [.1, .2, .7, .4]}],
                                    topics=[], source="ocr", model="tesseract"))
    (tmp_path / "frames").mkdir()
    (tmp_path / "frames" / "f0010000.jpg").write_bytes(b"fake jpeg for stub")
    (tmp_path / "frames.json").write_text(
        '{"schema_version":1,"params":{},"frames":[{"frame_id":"f0010000","t":10,"s3_key":null,"file":"frames/f0010000.jpg","reason":"interval","width":640,"height":360,"hash":"test"}]}',
        encoding="utf-8")
    (tmp_path / "transcript.json").write_text(json.dumps(TRANSCRIPT), encoding="utf-8")
    (tmp_path / "events.json").write_text(json.dumps(EVENTS), encoding="utf-8")
    assert "1 frames" in visual_stage(tmp_path, "lesson")
    assert "chunks" in build_stage(tmp_path, "lesson")
    assert "local lexical" in index_stage(tmp_path, "lesson")
    checked, problems = validate_dir(tmp_path)
    assert {"visuals.json", "chunks.json"} <= set(checked)
    assert not problems
