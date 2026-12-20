from __future__ import annotations

import json
import re
from pathlib import Path

from backend.app.contracts import Chunk, ChunksFile, EventsFile, TranscriptFile, VisualsFile


def _read(folder: Path, name: str) -> dict | None:
    path = folder / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write(folder: Path, name: str, data: dict) -> None:
    (folder / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _groups(segments: list, max_seconds: float = 38, max_chars: int = 650) -> list[list]:
    groups: list[list] = []
    current: list = []
    for segment in segments:
        if current and (segment.start - current[-1].end > 5
                        or segment.end - current[0].start > max_seconds
                        or sum(len(s.text) for s in current) + len(segment.text) > max_chars):
            groups.append(current)
            current = []
        current.append(segment)
    if current:
        groups.append(current)
    return groups


def _touches(start: float, end: float, other_start: float, other_end: float, pad: float = 0) -> bool:
    return other_start <= end + pad and other_end >= start - pad


def _topic(speech: str, visual_topics: list[str]) -> str | None:
    if visual_topics:
        return visual_topics[0]
    sentence = re.split(r"[.!?]", speech.strip())[0].strip()
    return sentence[:65] if sentence else None


def build_knowledge(lecture_id: str, transcript: dict, events: dict | None = None,
                    visuals: dict | None = None) -> tuple[dict, dict]:
    spoken = TranscriptFile.model_validate(transcript)
    if not spoken.segments:
        raise ValueError("transcript.json contains no segments")
    fused = EventsFile.model_validate(events).events if events else []
    seen = VisualsFile.model_validate(visuals).frames if visuals else []
    chunks = []
    for number, group in enumerate(_groups(sorted(spoken.segments, key=lambda s: s.start)), 1):
        start, end = group[0].start, group[-1].end
        speech = " ".join(s.text.strip() for s in group if s.text.strip())
        nearby_events = [e for e in fused if _touches(start, end, e.start, e.end, 1.5)]
        nearby_frames = [f for f in seen if start - 2 <= f.t <= end + 2]
        equations = list(dict.fromkeys(eq.latex for f in nearby_frames for eq in f.equations if eq.latex.strip()))
        visual_text = list(dict.fromkeys(r.text.strip() for f in nearby_frames for r in f.regions
                                       if r.text.strip() and r.text.strip() not in equations))
        topics = list(dict.fromkeys(topic for f in nearby_frames for topic in f.topics if topic.strip()))
        frame_ids = list(dict.fromkeys([f.frame_id for f in nearby_frames]
                                       + [fid for e in nearby_events for fid in e.frame_ids]
                                       + [e.target.frame_id for e in nearby_events if e.target]))
        event_lines = list(dict.fromkeys(e.summary for e in nearby_events if e.summary.strip()))
        lines = [f"Speech: {speech}"]
        if equations:
            lines.append("Board equations: " + "; ".join(equations))
        if visual_text:
            lines.append("Visible text: " + "; ".join(visual_text))
        for summary in event_lines:
            lines.append("Teaching event: " + summary)
        chunk = Chunk(
            chunk_id=f"{lecture_id}-c{number:03d}", lecture_id=lecture_id,
            topic=_topic(speech, topics), text="\n".join(lines), start=start, end=end,
            frame_ids=frame_ids, equations=equations, gesture_summaries=event_lines,
            segment_ids=[s.id for s in group], event_ids=[e.id for e in nearby_events],
            source_segments=[{"id": s.id, "start": s.start, "end": s.end, "text": s.text} for s in group],
            source_events=[{"id": e.id, "start": e.start, "end": e.end, "text": e.summary,
                            "frame_id": e.target.frame_id if e.target else (e.frame_ids[0] if e.frame_ids else None)}
                           for e in nearby_events],
            source_visuals=[{"start": f.t, "end": f.t, "frame_id": f.frame_id, "text": text}
                            for f in nearby_frames
                            for text in dict.fromkeys([eq.latex for eq in f.equations if eq.latex.strip()]
                                                      + [r.text.strip() for r in f.regions if r.text.strip()])],
        )
        chunks.append(chunk)

    notes: list[dict] = []
    for chunk in chunks:
        for equation in chunk.equations:
            notes.append({"id": f"note-{len(notes)+1:03d}", "kind": "formula", "text": equation,
                          "start": chunk.start, "end": chunk.end, "chunk_id": chunk.chunk_id,
                          "frame_ids": chunk.frame_ids, "source": "inferred"})
        for summary in chunk.gesture_summaries:
            notes.append({"id": f"note-{len(notes)+1:03d}", "kind": "teaching_event", "text": summary,
                          "start": chunk.start, "end": chunk.end, "chunk_id": chunk.chunk_id,
                          "frame_ids": chunk.frame_ids, "source": "inferred"})
    return ChunksFile(chunks=chunks).model_dump(), {"notes": notes}


def run(work_dir: Path, lecture_id: str) -> str:
    folder = Path(work_dir)
    transcript = _read(folder, "transcript.json")
    if transcript is None:
        raise FileNotFoundError("transcript.json is required")
    chunks, notes = build_knowledge(lecture_id, transcript, _read(folder, "events.json"),
                                    _read(folder, "visuals.json"))
    _write(folder, "chunks.json", chunks)
    _write(folder, "notes.json", notes)
    return f"{len(chunks['chunks'])} grounded chunks, {len(notes['notes'])} source-linked notes"
