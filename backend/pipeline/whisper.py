from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path
from typing import Optional

from .transcribe import to_transcript

PUNCT = ".,?!;:"


@lru_cache(maxsize=2)
def load_model(name: str):
    from faster_whisper import WhisperModel
    return WhisperModel(name, device="cpu", compute_type="int8")


def whisper_language(code: str) -> str:
    return (code or "en").split("-")[0].lower()


def to_transcribe_format(segments) -> dict:
    items = []
    for seg in segments:
        for w in getattr(seg, "words", None) or []:
            text = w.word.strip()
            word = text.rstrip(PUNCT).lstrip("\"'(")
            punct = text[len(text.rstrip(PUNCT)):]
            if word:
                items.append({"type": "pronunciation", "start_time": f"{w.start:.3f}", "end_time": f"{w.end:.3f}",
                              "alternatives": [{"content": word, "confidence": f"{w.probability:.3f}"}]})
            for p in punct:
                items.append({"type": "punctuation", "alternatives": [{"content": p}]})
    return {"results": {"items": items}}


def run_whisper(video: str | Path, model_name: str = "small", language: str = "en-IN",
                terms: Optional[list[str]] = None, duration: Optional[float] = None) -> tuple[dict, str]:
    started = time.time()
    model = load_model(model_name)
    prompt = ", ".join(terms[:60]) if terms else None
    segments, _ = model.transcribe(str(video), language=whisper_language(language), word_timestamps=True,
                                   initial_prompt=prompt, vad_filter=True)
    doc = to_transcript(to_transcribe_format(list(segments)), job_name=f"faster-whisper-{model_name}",
                        language=language, duration=duration)
    n_words = sum(len(s["words"]) for s in doc["segments"])
    return doc, (f"{len(doc['segments'])} segments, {n_words} words in {time.time() - started:.0f}s "
                 f"(faster-whisper {model_name}, on this machine)")
