from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from backend.app import contracts as c

FILES = {
    "transcript.json": c.TranscriptFile,
    "frames.json": c.FramesFile,
    "visuals.json": c.VisualsFile,
    "landmarks.json.gz": c.LandmarksFile,
    "gestures.json": c.GesturesFile,
    "signs.json": c.SignsFile,
    "events.json": c.EventsFile,
    "chunks.json": c.ChunksFile,
    "quiz.json": c.QuizFile,
}

SCHEMAS = {**{k.split(".")[0]: v for k, v in FILES.items()},
           "lecture": c.Lecture, "upload_url_request": c.UploadUrlRequest, "upload_url_response": c.UploadUrlResponse,
           "chat_request": c.ChatRequest, "chat_response": c.ChatResponse, "public_quiz": c.PublicQuiz,
           "quiz_submission": c.QuizSubmission, "quiz_result": c.QuizResult, "correction_request": c.CorrectionRequest}


def _load(path: Path):
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def _spans(items, what: str, duration, problems: list[str]) -> None:
    for it in items:
        s, e = it.get("start"), it.get("end")
        if s is not None and e is not None and e < s:
            problems.append(f"{what} {it.get('id')}: end {e} is before start {s}")
        if duration and e is not None and e > duration + 1.0:
            problems.append(f"{what} {it.get('id')}: ends at {e}s, after the video ends ({duration:.1f}s)")


def validate_dir(folder: str | Path) -> tuple[list[str], list[str]]:
    folder = Path(folder)
    docs, problems, checked = {}, [], []
    for name, model in FILES.items():
        p = folder / name
        if not p.exists():
            continue
        checked.append(name)
        try:
            doc = _load(p)
            model.model_validate(doc)
            docs[name] = doc
        except (ValidationError, json.JSONDecodeError, OSError) as exc:
            first = str(exc).splitlines()
            problems.append(f"{name}: {' '.join(first[:3])}")

    duration = None
    for name in ("transcript.json", "gestures.json", "landmarks.json.gz"):
        d = docs.get(name)
        if d:
            duration = d.get("duration") or (d.get("video") or {}).get("duration") or duration
    if "transcript.json" in docs:
        _spans(docs["transcript.json"]["segments"], "segment", duration, problems)
    for name in ("gestures.json", "signs.json", "events.json"):
        if name in docs:
            _spans(docs[name]["events"], name.split(".")[0][:-1], duration, problems)

    seg_ids = {s["id"] for s in docs.get("transcript.json", {}).get("segments", [])}
    frame_ids = {f["frame_id"] for f in docs.get("frames.json", {}).get("frames", [])}
    if "frames.json" in docs and (folder / "frames").is_dir():
        for f in docs["frames.json"]["frames"]:
            if not (folder / f["file"]).exists():
                problems.append(f"frames.json: {f['file']} is missing")
                break
    if "visuals.json" in docs and frame_ids:
        unknown = [v["frame_id"] for v in docs["visuals.json"]["frames"] if v["frame_id"] not in frame_ids]
        if unknown:
            problems.append(f"visuals.json: frame ids not in frames.json: {unknown[:5]}")
    if "events.json" in docs:
        for e in docs["events.json"]["events"]:
            bad_s = [s for s in e.get("segment_ids", []) if seg_ids and s not in seg_ids]
            bad_f = [f for f in e.get("frame_ids", []) if frame_ids and f not in frame_ids]
            if bad_s:
                problems.append(f"event {e['id']}: segment ids not in transcript.json: {bad_s[:3]}")
            if bad_f:
                problems.append(f"event {e['id']}: frame ids not in frames.json: {bad_f[:3]}")
    return checked, problems


def write_schemas(out: str | Path) -> list[Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, model in SCHEMAS.items():
        p = out / f"{name}.schema.json"
        p.write_text(json.dumps(model.model_json_schema(), indent=1), encoding="utf-8")
        written.append(p)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.validate")
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--schemas", help="write JSON Schemas for every contract to this folder")
    a = ap.parse_args(argv)
    if a.schemas:
        print(f"wrote {len(write_schemas(a.schemas))} schemas to {a.schemas}")
        if not a.folder:
            return 0
    if not a.folder:
        ap.error("give a lecture folder or --schemas")
    checked, problems = validate_dir(a.folder)
    if not checked:
        print(f"{a.folder}: no contract files found")
        return 1
    for p in problems:
        print(f"FAIL  {p}")
    print(f"{'OK' if not problems else 'INVALID'}: checked {', '.join(checked)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
