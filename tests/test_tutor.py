from __future__ import annotations

import json
from types import SimpleNamespace

from ai.agent import service
from ai.agent.service import REFUSAL, chat
from ai.knowledge.stage import build_knowledge
from backend.app.contracts import ChatRequest, ChatTurn
from tests.test_member3 import EVENTS, TRANSCRIPT, VISUALS, MemoryStorage


class FakeModels:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(text=json.dumps(self.reply))


class FakeClient:
    def __init__(self, reply):
        self.models = FakeModels(reply)
        self.closed = False

    def close(self):
        self.closed = True


def setup(monkeypatch, reply):
    monkeypatch.setenv("TEACHLENS_TUTOR_MODE", "gemini")
    monkeypatch.setattr(service, "get_settings",
                        lambda: SimpleNamespace(gemini_api_key="test-key", tutor_model="test-model"))
    client = FakeClient(reply)
    monkeypatch.setattr(service, "make_gemini_client", lambda key: client)
    chunks, _ = build_knowledge("lesson", TRANSCRIPT, EVENTS, VISUALS)
    return client, SimpleNamespace(storage=MemoryStorage(chunks))


def test_gemini_answer_is_grounded_and_cited(monkeypatch):
    reply = {"answer": "Heat flow is the temperature difference divided by thermal resistance .",
             "answerable": True, "sources": [1, 99]}
    client, svc = setup(monkeypatch, reply)
    req = ChatRequest(lecture_id="lesson", question="What is heat flow?",
                      history=[ChatTurn(role="user", text="Hi"), ChatTurn(role="assistant", text="Hello")])
    out = chat(req, svc)
    assert out.answerable and out.answer == reply["answer"]
    assert out.citations and out.citations[0].start == 0
    call = client.models.calls[0]
    assert call["model"] == "test-model"
    assert "Heat flow equals temperature difference" in call["contents"]
    assert "Student: Hi" in call["contents"] and "Question: What is heat flow?" in call["contents"]
    assert client.closed


def test_gemini_can_refuse(monkeypatch):
    client, svc = setup(monkeypatch, {"answer": "", "answerable": False, "sources": []})
    out = chat(ChatRequest(lecture_id="lesson", question="What is heat flow?"), svc)
    assert not out.answerable and out.answer == REFUSAL and not out.citations


def test_unmatched_question_sends_whole_lecture_and_gemini_decides(monkeypatch):
    client, svc = setup(monkeypatch, {"answer": "", "answerable": False, "sources": []})
    out = chat(ChatRequest(lecture_id="lesson", question="What is the capital of France?"), svc)
    assert not out.answerable and out.answer == REFUSAL
    prompt = client.models.calls[0]["contents"]
    assert "Heat flow equals" in prompt and "parallel path for heat loss" in prompt


def test_practice_question_without_matching_words_is_answered(monkeypatch):
    reply = {"answer": "Divide both sides by the resistance, as the lecture does.", "answerable": True, "sources": [1]}
    client, svc = setup(monkeypatch, reply)
    out = chat(ChatRequest(lecture_id="lesson", question="solve 5x=10"), svc)
    assert out.answerable and out.citations


def test_unmatched_question_is_refused_when_gemini_fails(monkeypatch):
    client, svc = setup(monkeypatch, RuntimeError("quota"))
    out = chat(ChatRequest(lecture_id="lesson", question="What is the capital of France?"), svc)
    assert not out.answerable and out.answer == REFUSAL


def test_gemini_failure_falls_back_to_extractive(monkeypatch):
    client, svc = setup(monkeypatch, RuntimeError("quota"))
    out = chat(ChatRequest(lecture_id="lesson", question="Explain the equation pointed to"), svc)
    assert out.answerable and out.answer.startswith("From the lecture:") and out.citations
    assert client.closed
