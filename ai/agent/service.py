from __future__ import annotations

import json
import logging
import os

from fastapi import HTTPException

from backend.app.config import get_settings
from backend.app.contracts import ChatRequest, ChatResponse, ChunksFile, Citation
from backend.app.quiz import make_gemini_client
from backend.app.services import get_services
from backend.app.storage import lecture_key
from ai.rag.retrieve import extractive_answer, retrieve, supported, tokens


REFUSAL = "The lecture does not provide enough evidence to answer that question."
LEVELS = {"beginner": "a beginner who is new to the topic",
          "standard": "a typical student taking this course",
          "advanced": "an advanced student who wants precise detail"}
SYSTEM = ("You are TeachLens, a tutor for one recorded lecture. The numbered lecture excerpts are your "
          "source. The transcript is automatic and may contain recognition errors or Hindi-English "
          "mixing: read past obvious mistakes. Take definitions, facts and methods from the excerpts. "
          "When the student gives an exercise or example on the lecture's subject, always solve it step "
          "by step with the lecture's methods, and if a step needs something the lecture does not show, "
          "do it anyway and say briefly that this step goes beyond the lecture. Explain clearly in your "
          "own words, as plain text without markdown, lists, headings or timestamps, in at most 150 "
          "words. Set answerable to false only when the question is about a different subject from the "
          "lecture. Put the numbers of the excerpts you used in sources.")
SCHEMA = {"type": "OBJECT",
          "properties": {"answer": {"type": "STRING"}, "answerable": {"type": "BOOLEAN"},
                         "sources": {"type": "ARRAY", "items": {"type": "INTEGER"}}},
          "required": ["answer", "answerable", "sources"]}
log = logging.getLogger(__name__)


def tutor_mode() -> str:
    return os.environ.get("TEACHLENS_TUTOR_MODE", "gemini").strip().lower()


def stamp(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


def excerpt(chunk: dict) -> dict:
    speech = " ".join(s["text"].strip() for s in chunk.get("source_segments", []) if s.get("text"))
    board = list(dict.fromkeys(v["text"].strip() for v in chunk.get("source_visuals", [])
                               if v.get("text", "").strip()))
    return {"speech": speech or chunk["text"], "board": board[:12],
            "actions": chunk.get("gesture_summaries", [])[:4]}


def build_prompt(req: ChatRequest, chunks: list[dict]) -> str:
    parts = [f"Student level: {LEVELS.get(req.level, LEVELS['standard'])}.", "", "Lecture excerpts:"]
    for n, chunk in enumerate(chunks, 1):
        ex = excerpt(chunk)
        parts.append(f"[{n}] {stamp(chunk['start'])} to {stamp(chunk['end'])}")
        parts.append("Speech: " + ex["speech"][:1500])
        if ex["board"]:
            parts.append("Board: " + "; ".join(ex["board"])[:600])
        if ex["actions"]:
            parts.append("Teacher actions: " + "; ".join(ex["actions"])[:600])
    turns = req.history[-4:]
    if turns:
        parts += ["", "Earlier conversation:"]
        parts += [f"{'Student' if t.role == 'user' else 'TeachLens'}: {t.text[:400]}" for t in turns]
    parts += ["", f"Question: {req.question}"]
    return "\n".join(parts)


def chunk_citation(chunk: dict, answer: str) -> dict:
    words = set(tokens(answer))
    lines = ([{**x, "frame_id": None} for x in chunk.get("source_segments", [])]
             + chunk.get("source_events", []) + chunk.get("source_visuals", []))
    lines = [x for x in lines if x.get("text", "").strip()]
    if lines:
        best = max(lines, key=lambda x: len(words.intersection(tokens(x["text"]))))
        return {"start": best["start"], "end": best["end"], "excerpt": best["text"].strip()[:300],
                "frame_id": best.get("frame_id")}
    return {"start": chunk["start"], "end": chunk["end"], "excerpt": excerpt(chunk)["speech"][:300],
            "frame_id": (chunk.get("frame_ids") or [None])[0]}


def lecture_chunks(chunks: list[dict], at_time: float | None, limit: int = 40) -> list[dict]:
    if len(chunks) > limit:
        centre = at_time or 0
        chunks = sorted(chunks, key=lambda c: abs(c["start"] - centre))[:limit]
    return sorted(chunks, key=lambda c: c["start"])


def gemini_answer(client, model: str, req: ChatRequest, chunks: list[dict]) -> ChatResponse:
    resp = client.models.generate_content(
        model=model, contents=build_prompt(req, chunks),
        config={"system_instruction": SYSTEM, "response_mime_type": "application/json",
                "response_schema": SCHEMA, "temperature": 0.2, "http_options": {"timeout": 25000}})
    doc = json.loads(resp.text or "")
    answer = str(doc.get("answer", "")).strip()
    if not doc.get("answerable") or not answer:
        return ChatResponse(answer=REFUSAL, answerable=False, citations=[])
    picks = [n for n in doc.get("sources") or [] if type(n) is int and 1 <= n <= len(chunks)]
    raw = [chunk_citation(chunks[n - 1], answer) for n in dict.fromkeys(picks or [1])]
    unique = list({(c["start"], c["excerpt"]): c for c in raw}.values())[:3]
    return ChatResponse(answer=answer, answerable=True,
                        citations=[Citation.model_validate(c) for c in unique])


def chat(req: ChatRequest, services=None) -> ChatResponse:
    svc = services or get_services()
    key = lecture_key(req.lecture_id, "chunks.json")
    if not svc.storage.exists(key):
        raise HTTPException(409, "lecture knowledge is not ready yet")
    doc = svc.storage.get_json(key)
    chunks = ChunksFile.model_validate(doc).chunks
    if not chunks or any(c.lecture_id != req.lecture_id for c in chunks):
        raise HTTPException(409, "lecture knowledge is empty or has the wrong lecture ID")
    results = retrieve(doc, req.question, req.at_time, limit=20)
    found = supported(results, req.question)
    settings = get_settings()
    if tutor_mode() != "extractive" and settings.gemini_api_key:
        if found:
            context = [hit["chunk"] for hit in results if hit["coverage"] > 0][:5]
        else:
            context = lecture_chunks(doc["chunks"], req.at_time)
        for attempt in range(2):
            try:
                client = make_gemini_client(settings.gemini_api_key)
                try:
                    return gemini_answer(client, settings.tutor_model, req, context)
                finally:
                    getattr(client, "close", lambda: None)()
            except Exception as exc:
                log.warning("Gemini tutor attempt %d failed: %s", attempt + 1, type(exc).__name__)
    if not found:
        return ChatResponse(answer=REFUSAL, answerable=False, citations=[])
    answer, raw_citations = extractive_answer(results, req.question)
    citations = [Citation.model_validate(item) for item in raw_citations]
    return ChatResponse(answer=answer, answerable=bool(citations), citations=citations)
