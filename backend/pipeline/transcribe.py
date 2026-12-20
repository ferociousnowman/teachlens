from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from typing import Callable, Optional

from botocore.exceptions import ClientError

from backend.app.contracts import TranscriptFile

SENTENCE_END = (".", "?", "!")
MAX_SEGMENT_S = 15.0
PAUSE_S = 1.0
MIN_SENTENCE_S = 1.5


def to_transcript(raw: dict, job_name: Optional[str] = None, language: Optional[str] = None,
                  duration: Optional[float] = None) -> dict:
    words: list[dict] = []
    for it in raw.get("results", {}).get("items", []):
        alt = (it.get("alternatives") or [{}])[0]
        content = (alt.get("content") or "").strip()
        if not content:
            continue
        if it.get("type") == "punctuation":
            if words:
                words[-1]["punct"] += content
            continue
        if "start_time" not in it:
            continue
        conf = alt.get("confidence")
        words.append({
            "word": content, "start": float(it["start_time"]), "end": float(it["end_time"]),
            "confidence": round(float(conf), 3) if conf not in (None, "") else None,
            "speaker": it.get("speaker_label"), "punct": "",
        })

    segments: list[dict] = []
    cur: list[dict] = []

    def close():
        if not cur:
            return
        segments.append({
            "id": f"s{len(segments) + 1:04d}",
            "start": cur[0]["start"], "end": cur[-1]["end"],
            "text": " ".join(w["word"] + w["punct"] for w in cur),
            "speaker": cur[0]["speaker"],
            "words": [{"word": w["word"], "start": w["start"], "end": w["end"], "confidence": w["confidence"]} for w in cur],
        })
        cur.clear()

    for w in words:
        if cur and (w["speaker"] != cur[-1]["speaker"] or w["start"] - cur[-1]["end"] > PAUSE_S
                    or w["end"] - cur[0]["start"] > MAX_SEGMENT_S):
            close()
        cur.append(w)
        if w["punct"].endswith(SENTENCE_END) and w["end"] - cur[0]["start"] >= MIN_SENTENCE_S:
            close()
    close()

    doc = {"schema_version": 1, "language": language or raw.get("results", {}).get("language_code"),
           "duration": duration, "job_name": job_name or raw.get("jobName"), "source": "detected",
           "segments": segments}
    TranscriptFile.model_validate(doc)
    return doc


_WORD = re.compile(r"[A-Za-z][A-Za-z'.]*")


def vocabulary_phrase(term: str) -> Optional[str]:
    parts = [p.strip(".'") for p in _WORD.findall(term)]
    parts = [p for p in parts if p]
    if not parts or all(len(p) == 1 for p in parts):
        return None
    phrase = "-".join(parts)
    return phrase if 2 <= len(phrase) <= 256 else None


def vocabulary_phrases(terms: list[str], limit: int = 200) -> list[str]:
    seen, out = set(), []
    for t in terms:
        p = vocabulary_phrase(t)
        if p and p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
        if len(out) >= limit:
            break
    return out


def ensure_vocabulary(transcribe, name: str, language: str, phrases: list[str], wait_s: float = 360,
                      poll_s: float = 10, log: Callable[[str], None] = print) -> tuple[Optional[str], str]:
    if not phrases:
        return None, "no custom vocabulary (no terms)"
    try:
        try:
            transcribe.create_vocabulary(VocabularyName=name, LanguageCode=language, Phrases=phrases)
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ConflictException":
                raise
            transcribe.update_vocabulary(VocabularyName=name, LanguageCode=language, Phrases=phrases)
        deadline = time.time() + wait_s
        while True:
            v = transcribe.get_vocabulary(VocabularyName=name)
            state = v.get("VocabularyState")
            if state == "READY":
                return name, f"custom vocabulary {name}: {len(phrases)} terms"
            if state == "FAILED":
                return None, f"custom vocabulary failed ({v.get('FailureReason', 'no reason')}); ran without it"
            if time.time() > deadline:
                return None, "custom vocabulary not ready in time; ran without it"
            log(f"  vocabulary {name}: {state}")
            time.sleep(poll_s)
    except ClientError as exc:
        return None, f"custom vocabulary skipped: {exc.response['Error'].get('Message', exc)}"


def job_name_for(lecture_id: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return re.sub(r"[^0-9A-Za-z._-]", "-", f"teachlens-{lecture_id}-{stamp}")[:200]


def run_transcribe(transcribe, storage, lecture_id: str, media_key: str, language: str = "en-IN",
                   terms: Optional[list[str]] = None, duration: Optional[float] = None,
                   poll_s: float = 5, timeout_s: float = 3600,
                   log: Callable[[str], None] = print) -> tuple[dict, str]:
    notes = []
    vocab = None
    phrases = vocabulary_phrases(terms or [])
    if phrases:
        vocab, msg = ensure_vocabulary(transcribe, f"teachlens-{lecture_id}"[:200], language, phrases, log=log)
        notes.append(msg)

    job = job_name_for(lecture_id)
    out_key = f"lectures/{lecture_id}/transcribe/{job}.json"
    params = dict(
        TranscriptionJobName=job, LanguageCode=language, MediaFormat="mp4",
        Media={"MediaFileUri": f"s3://{storage.bucket}/{media_key}"},
        OutputBucketName=storage.bucket, OutputKey=out_key,
    )
    if vocab:
        params["Settings"] = {"VocabularyName": vocab}
    transcribe.start_transcription_job(**params)
    log(f"  Transcribe job {job} started ({language})")

    started = time.time()
    while True:
        j = transcribe.get_transcription_job(TranscriptionJobName=job)["TranscriptionJob"]
        status = j["TranscriptionJobStatus"]
        if status == "COMPLETED":
            break
        if status == "FAILED":
            raise RuntimeError(f"Transcribe job {job} failed: {j.get('FailureReason', 'no reason given')}")
        if time.time() - started > timeout_s:
            raise TimeoutError(f"Transcribe job {job} still {status} after {timeout_s:.0f}s")
        time.sleep(poll_s)

    raw = storage.get_json(out_key)
    doc = to_transcript(raw, job_name=job, language=language, duration=duration)
    n_words = sum(len(s["words"]) for s in doc["segments"])
    notes.insert(0, f"{len(doc['segments'])} segments, {n_words} words in {time.time() - started:.0f}s")
    return doc, "; ".join(notes)
