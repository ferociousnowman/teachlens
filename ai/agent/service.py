from __future__ import annotations

from fastapi import HTTPException

from backend.app.contracts import ChatRequest, ChatResponse, ChunksFile, Citation
from backend.app.services import get_services
from backend.app.storage import lecture_key
from ai.rag.retrieve import extractive_answer, retrieve, supported


REFUSAL = "The lecture does not provide enough evidence to answer that question."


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
    if not supported(results, req.question):
        return ChatResponse(answer=REFUSAL, answerable=False, citations=[])
    answer, raw_citations = extractive_answer(results, req.question)
    citations = [Citation.model_validate(item) for item in raw_citations]
    return ChatResponse(answer=answer, answerable=bool(citations), citations=citations)
