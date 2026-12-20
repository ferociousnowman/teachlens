from __future__ import annotations

import json
import re
from typing import Optional

from .contracts import PublicQuiz, QuizFile, QuizQuestion, QuizResult
from .db import new_id, now_iso

SYSTEM = (
    "You write quiz questions for students from one recorded lecture. Use only facts the lecture "
    "states; never add outside knowledge. Reply with JSON only, no prose and no code fences."
)

LEVELS = {
    "beginner": "Ask about definitions and the main ideas, in plain words.",
    "standard": "Mix definitions with questions that apply an idea or formula.",
    "advanced": "Prefer questions that combine two ideas or apply a formula to a new case.",
}


def _t(x: float) -> str:
    return f"{x:.1f}s"


def lecture_digest(transcript: dict, events: Optional[dict] = None, visuals: Optional[dict] = None,
                   max_chars: int = 24000) -> str:
    lines = ["TRANSCRIPT (start time, then what was said):"]
    lines += [f"[{_t(s['start'])}] {s['text']}" for s in transcript.get("segments", [])]
    if events and events.get("events"):
        lines.append("\nTEACHING MOMENTS (from speech plus gestures):")
        lines += [f"[{_t(e['start'])}] {e['summary']}" for e in events["events"]]
    if visuals and visuals.get("frames"):
        eqs = [(f["t"], eq["latex"]) for f in visuals["frames"] for eq in f.get("equations", [])]
        frame_text = [(f["t"], r["text"].strip()) for f in visuals["frames"]
                      for r in f.get("regions", []) if r.get("text", "").strip()]
        if eqs:
            lines.append("\nEQUATIONS ON THE BOARD:")
            seen = set()
            for t, latex in eqs:
                if latex not in seen:
                    seen.add(latex)
                    lines.append(f"[{_t(t)}] {latex}")
        if frame_text:
            lines.append("\nTEXT VISIBLE IN FRAMES (OCR may contain errors):")
            seen = set()
            for t, visible in frame_text:
                if visible not in seen:
                    seen.add(visible)
                    lines.append(f"[{_t(t)}] {visible}")
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[:max_chars] + "\n[... lecture truncated ...]"


def build_prompt(digest: str, n: int, level: str) -> str:
    return f"""{digest}

Write {n} quiz questions about this lecture. {LEVELS.get(level, LEVELS['standard'])}
Use "mcq" (4 options, one correct) for most questions and "true_false" for at most one.
Return a JSON array. Each item:
{{"type": "mcq" or "true_false", "question": "...", "options": ["...", "..."],
  "answer": <index of the correct option, starting at 0>,
  "explanation": "one sentence, quoting or paraphrasing the lecture",
  "topic": "two or three words", "source_time": <seconds where the lecture teaches the answer>}}
For true_false, options must be ["True", "False"]."""


def parse_json_list(text: str) -> list:
    text = re.sub(r"```(?:json)?", "", text).strip()
    for opener, closer in (("[", "]"), ("{", "}")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            try:
                doc = json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
            if isinstance(doc, dict):
                doc = doc.get("questions", [])
            if isinstance(doc, list):
                return doc
    raise ValueError("the model's reply has no JSON list of questions")


def clean_questions(items: list, duration: Optional[float]) -> list[dict]:
    out = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        try:
            qtype = str(raw.get("type", "mcq")).lower().replace("-", "_")
            options = [str(o).strip() for o in raw.get("options", []) if str(o).strip()]
            if qtype in ("true_false", "truefalse", "tf"):
                qtype, options = "true_false", ["True", "False"]
            elif qtype != "mcq" or not 3 <= len(options) <= 5 or len(set(options)) != len(options):
                continue
            answer = raw.get("answer")
            if isinstance(answer, str) and not answer.strip().isdigit():
                match = [i for i, o in enumerate(options) if o.lower() == answer.strip().lower()]
                answer = match[0] if match else None
            answer = int(answer)
            if not 0 <= answer < len(options):
                continue
            t = float(raw.get("source_time"))
            if t < 0 or (duration and t > duration + 1):
                continue
            q = QuizQuestion(id=f"q{len(out) + 1}", type=qtype, question=str(raw["question"]).strip(),
                             options=options, answer=answer, explanation=str(raw.get("explanation", "")).strip(),
                             topic=(str(raw["topic"]).strip() if raw.get("topic") else None), source_time=round(t, 2))
        except (KeyError, TypeError, ValueError):
            continue
        if q.question:
            out.append(q.model_dump())
    return out


def make_gemini_client(api_key: str):
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("google-genai is not installed; install requirements-backend.txt") from exc
    return genai.Client(api_key=api_key)


def ask_model(client, model_id: str, prompt: str) -> str:
    resp = client.models.generate_content(
        model=model_id,
        contents=prompt,
        config={"system_instruction": SYSTEM, "response_mime_type": "application/json", "temperature": 0.3},
    )
    return resp.text or ""


def generate_quiz(client, model_id: str, lecture_id: str, transcript: dict,
                  events: Optional[dict] = None, visuals: Optional[dict] = None,
                  n: int = 5, level: str = "standard") -> dict:
    if not transcript.get("segments"):
        raise ValueError("the transcript is empty, so there is nothing to quiz on")
    prompt = build_prompt(lecture_digest(transcript, events, visuals), n, level)
    duration = transcript.get("duration") or max(s["end"] for s in transcript["segments"])
    questions: list[dict] = []
    for _ in range(2):
        try:
            questions = clean_questions(parse_json_list(ask_model(client, model_id, prompt)), duration)
        except ValueError:
            questions = []
        if questions:
            break
    if not questions:
        raise RuntimeError("the model returned no usable questions")
    quiz = {"schema_version": 1, "quiz_id": new_id("qz_"), "lecture_id": lecture_id, "created_at": now_iso(),
            "model": model_id, "level": level, "questions": questions[:n]}
    QuizFile.model_validate(quiz)
    return quiz


def public_quiz(quiz: dict) -> dict:
    return PublicQuiz(quiz_id=quiz["quiz_id"], lecture_id=quiz["lecture_id"], level=quiz["level"],
                      questions=quiz["questions"]).model_dump()


def score_quiz(quiz: dict, answers: list[Optional[int]], user: str) -> dict:
    results = []
    for i, q in enumerate(quiz["questions"]):
        chosen = answers[i] if i < len(answers) else None
        results.append({"id": q["id"], "chosen": chosen, "answer": q["answer"], "correct": chosen == q["answer"],
                        "explanation": q["explanation"], "source_time": q["source_time"]})
    res = {"attempt_id": f"{now_iso()}#{new_id()}", "quiz_id": quiz["quiz_id"], "lecture_id": quiz["lecture_id"],
           "user": user, "score": sum(r["correct"] for r in results), "total": len(results), "results": results}
    QuizResult.model_validate(res)
    return res
