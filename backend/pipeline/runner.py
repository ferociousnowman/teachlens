from __future__ import annotations

import importlib
import json
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from backend.app.config import Settings
from backend.app.storage import ARTIFACTS, Storage, lecture_key


class SkipStage(Exception):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Context:
    lecture_id: str
    work_dir: Path
    settings: Settings
    storage: Optional[Storage] = None
    db: Optional[object] = None
    transcribe: Optional[object] = None
    raw_video: Optional[Path] = None
    raw_key: Optional[str] = None
    slides: Optional[Path] = None
    slides_key: Optional[str] = None
    terms: list[str] = field(default_factory=list)
    fresh: bool = False
    given: set = field(default_factory=set)
    cloud_log: Optional[object] = None
    log_fn: Callable[[str], None] = lambda m: print(m, file=sys.stderr, flush=True)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    published: set = field(default_factory=set)

    def path(self, name: str) -> Path:
        return self.work_dir / name

    def has(self, name: str) -> bool:
        return self.path(name).exists()

    def read_json(self, name: str):
        p = self.path(name)
        if name.endswith(".gz"):
            import gzip
            with gzip.open(p, "rt", encoding="utf-8") as f:
                return json.load(f)
        return json.loads(p.read_text(encoding="utf-8"))

    def write_json(self, name: str, doc) -> Path:
        p = self.path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
        return p

    def log(self, msg: str, cloud: bool = True) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {self.lecture_id}: {msg}"
        self.log_fn(line)
        with self._lock:
            self.work_dir.mkdir(parents=True, exist_ok=True)
            with open(self.path("pipeline.log"), "a", encoding="utf-8") as f:
                f.write(line + "\n")
        if cloud and self.cloud_log:
            self.cloud_log.write(f"{self.lecture_id}: {msg}")

    def publish(self, *names: str, skip_existing: bool = False) -> None:
        if not self.storage:
            return
        in_s3 = set(self.storage.list_names(self.lecture_id)) if skip_existing else set()
        for name in names:
            p = self.path(name)
            if p.is_dir():
                for f in sorted(p.iterdir()):
                    if f"{name}/{f.name}" not in in_s3:
                        self.storage.put_file(f, lecture_key(self.lecture_id, f"{name}/{f.name}"))
            elif p.exists():
                if name not in in_s3:
                    self.storage.put_file(p, lecture_key(self.lecture_id, name))
            else:
                continue
            with self._lock:
                self.published.add(name)

    def db_call(self, method: str, *args, **kwargs) -> None:
        if not self.db:
            return
        with self._lock:
            getattr(self.db, method)(*args, **kwargs)


@dataclass
class Stage:
    name: str
    owner: str
    fn: Callable[[Context], str]
    outputs: list[str]
    needs: list[str] = field(default_factory=list)
    optional: bool = False
    publish: list[str] = field(default_factory=list)
    reads: list[str] = field(default_factory=list)


def stage_ingest(ctx: Context) -> str:
    from .media import clean_video
    src = ctx.raw_video
    if (src is None or not Path(src).exists()) and ctx.raw_key and ctx.storage:
        src = ctx.storage.download(ctx.raw_key, ctx.path("raw/" + Path(ctx.raw_key).name))
        ctx.raw_video = src
    if src is None or not Path(src).exists():
        raise RuntimeError("no uploaded video found (upload it first)")
    if ctx.slides_key and ctx.storage and not (ctx.slides and Path(ctx.slides).exists()):
        ctx.slides = ctx.storage.download(ctx.slides_key, ctx.path("slides.pdf"))
    info = clean_video(src, ctx.path("video.mp4"))
    if ctx.db:
        ctx.db_call("update_lecture", ctx.lecture_id, duration=info.duration,
                    video_key=lecture_key(ctx.lecture_id, "video.mp4"))
    audio = "with audio" if info.has_audio else "NO AUDIO TRACK"
    return f"{info.width}x{info.height}, {info.duration:.1f}s at 30 fps, {audio}"


def stage_transcribe(ctx: Context) -> str:
    from .media import probe
    from .transcribe import run_transcribe
    whisper = ctx.settings.transcriber == "whisper"
    if not whisper and (not ctx.storage or not ctx.transcribe):
        raise SkipStage("no AWS in a local run; pass --transcript or set TEACHLENS_TRANSCRIBER=whisper")
    info = probe(ctx.path("video.mp4"))
    if not info.has_audio:
        raise RuntimeError("video.mp4 has no audio track, so there is nothing to transcribe")
    terms = list(ctx.terms)
    if ctx.slides and Path(ctx.slides).exists():
        from .slides import slide_terms
        try:
            terms += slide_terms(ctx.slides)
        except Exception as exc:
            ctx.log(f"slide terms skipped: {exc}")
    if whisper:
        from . import whisper as local_whisper
        doc, msg = local_whisper.run_whisper(ctx.path("video.mp4"), ctx.settings.whisper_model,
                                             ctx.settings.language, terms, info.duration)
        ctx.write_json("transcript.json", doc)
        return msg
    key = lecture_key(ctx.lecture_id, "video.mp4")
    if not ctx.storage.exists(key):
        ctx.publish("video.mp4")
    doc, msg = run_transcribe(ctx.transcribe, ctx.storage, ctx.lecture_id, key, ctx.settings.language,
                              terms=terms, duration=info.duration, log=ctx.log)
    ctx.write_json("transcript.json", doc)
    return msg


def stage_keyframes(ctx: Context) -> str:
    from .keyframes import extract_keyframes
    if ctx.path("frames").exists():
        shutil.rmtree(ctx.path("frames"))
    prefix = lecture_key(ctx.lecture_id, "") if ctx.storage else None
    doc = extract_keyframes(ctx.path("video.mp4"), ctx.work_dir, s3_prefix=prefix)
    ctx.write_json("frames.json", doc)
    by = {}
    for f in doc["frames"]:
        by[f["reason"]] = by.get(f["reason"], 0) + 1
    return f"{len(doc['frames'])} frames {by}"


def stage_gesture_frames(ctx: Context) -> str:
    from .keyframes import add_frames_at, gesture_times
    times = gesture_times(ctx.read_json("gestures.json"))
    if not times:
        raise SkipStage("no pointing gestures")
    prefix = lecture_key(ctx.lecture_id, "") if ctx.storage else None
    doc, added = add_frames_at(ctx.path("video.mp4"), ctx.read_json("frames.json"), ctx.work_dir, times, s3_prefix=prefix)
    if not added:
        raise SkipStage(f"every pointing moment already has a frame nearby ({len(times)} pointing gestures)")
    ctx.write_json("frames.json", doc)
    return f"{added} frames added at pointing moments ({len(times)} pointing gestures)"


def stage_landmarks(ctx: Context) -> str:
    from ai.gestures.assets import MODEL_FILES, MODELS_DIR, download_models
    from ai.gestures.extract import extract_video
    missing = [k for k, (name, _) in MODEL_FILES.items() if not (MODELS_DIR / name).exists()]
    if missing:
        download_models(missing)
    lm = extract_video(ctx.path("video.mp4"), ctx.path("landmarks.json.gz"), ctx.settings.gesture_fps, "auto", quiet=True)
    with_hands = sum(1 for f in lm["frames"] if f["hands"])
    return f"{len(lm['frames'])} frames at {ctx.settings.gesture_fps:g} fps, hands in {with_hands}"


def stage_gestures(ctx: Context) -> str:
    from ai.gestures.detect import detect_gestures, write_json
    doc = detect_gestures(ctx.read_json("landmarks.json.gz"))
    write_json(doc, ctx.path("gestures.json"))
    return f"{len(doc['events'])} gestures {doc['stats'].get('events_by_label', {})}"


def stage_signs(ctx: Context) -> str:
    from ai.gestures.assets import MODELS_DIR
    from ai.signs.infer import detect_signs
    model = MODELS_DIR / "signs.joblib"
    if not model.exists():
        raise SkipStage("no sign model yet (models/signs.joblib); train it with python -m ai.signs train")
    doc = detect_signs(ctx.read_json("landmarks.json.gz"), model)
    ctx.write_json("signs.json", doc)
    return f"{len(doc['events'])} signs"


def stage_fusion(ctx: Context) -> str:
    from ai.fusion.fuse import fuse
    signs = ctx.read_json("signs.json") if ctx.has("signs.json") else None
    visuals = ctx.read_json("visuals.json") if ctx.has("visuals.json") else None
    doc = fuse(ctx.read_json("transcript.json"), ctx.read_json("gestures.json"), signs, visuals)
    ctx.write_json("events.json", doc)
    by = {}
    for e in doc["events"]:
        by[e["type"]] = by.get(e["type"], 0) + 1
    extra = "" if visuals else " (no visuals.json yet, so no pointed-at targets)"
    return f"{len(doc['events'])} events {by}{extra}"


def hook_stage(module: str, output: Optional[str]) -> Callable[[Context], str]:
    def run(ctx: Context) -> str:
        try:
            mod = importlib.import_module(module)
        except ModuleNotFoundError as exc:
            parts = module.split(".")
            ours = {".".join(parts[:i]) for i in range(1, len(parts) + 1)}
            if exc.name not in ours:
                raise
            if output and ctx.has(output):
                return f"{module} not built yet; using the {output} already in the folder"
            raise SkipStage(f"{module} not built yet")
        fn = getattr(mod, "run", None)
        if fn is None:
            raise SkipStage(f"{module} has no run(work_dir, lecture_id)")
        msg = fn(work_dir=ctx.work_dir, lecture_id=ctx.lecture_id)
        if output and not ctx.has(output):
            raise RuntimeError(f"{module}.run finished but wrote no {output}")
        return str(msg or "done")
    return run


STAGES: list[Stage] = [
    Stage("ingest", "Member 2", stage_ingest, ["video.mp4"]),
    Stage("transcribe", "Member 2", stage_transcribe, ["transcript.json"], ["video.mp4"]),
    Stage("keyframes", "Member 2", stage_keyframes, ["frames.json"], ["video.mp4"], publish=["frames", "frames.json"]),
    Stage("landmarks", "Member 1", stage_landmarks, ["landmarks.json.gz"], ["video.mp4"]),
    Stage("gestures", "Member 1", stage_gestures, ["gestures.json"], ["landmarks.json.gz"]),
    Stage("signs", "Member 1", stage_signs, ["signs.json"], ["landmarks.json.gz"], optional=True),
    Stage("gesture_frames", "Member 2", stage_gesture_frames, [], ["frames.json", "gestures.json", "video.mp4"],
          optional=True, publish=["frames", "frames.json"]),
    Stage("visuals", "Member 3", hook_stage("ai.visual_analysis.stage", "visuals.json"),
          ["visuals.json"], ["frames.json"], optional=True),
    Stage("fusion", "Member 1", stage_fusion, ["events.json"], ["transcript.json", "gestures.json"],
          reads=["signs.json", "visuals.json"]),
    Stage("knowledge", "Member 3", hook_stage("ai.knowledge.stage", "chunks.json"),
          ["chunks.json"], ["transcript.json"], optional=True, publish=["chunks.json", "notes.json"],
          reads=["events.json", "visuals.json"]),
    Stage("index", "Member 3", hook_stage("ai.rag.stage", None), [], ["chunks.json"], optional=True),
]
BRANCH_SPEECH = ["transcribe"]
BRANCH_VISION = ["keyframes", "landmarks", "gestures", "signs", "gesture_frames", "visuals"]
AFTER = ["fusion", "knowledge", "index"]
STAGE_BY_NAME = {s.name: s for s in STAGES}


def initial_stages() -> dict:
    return {s.name: {"state": "pending", "owner": s.owner, "message": ""} for s in STAGES}


def _up_to_date(ctx: Context, stage: Stage) -> bool:
    outs = [ctx.path(o) for o in stage.outputs]
    if not outs or not all(p.exists() for p in outs):
        return False
    ins = [ctx.path(n) for n in stage.needs + stage.reads if ctx.has(n)]
    return not ins or min(p.stat().st_mtime for p in outs) >= max(p.stat().st_mtime for p in ins)


def _record_artifacts(ctx: Context) -> None:
    if ctx.db:
        ctx.db_call("update_lecture", ctx.lecture_id,
                    artifacts=sorted(n for n in ctx.published if n in ARTIFACTS or n == "video.mp4"))


def _run_stage(ctx: Context, stage: Stage, only: Optional[set]) -> dict:
    status = {"state": "running", "owner": stage.owner, "message": "", "started_at": _now()}
    t0 = time.time()

    def finish(state: str, message: str) -> dict:
        status.update(state=state, message=message[:900], ended_at=_now(), seconds=round(time.time() - t0, 2))
        ctx.db_call("set_stage", ctx.lecture_id, stage.name, status)
        ctx.log(f"{stage.name}: {state} - {message}", cloud=False)
        if ctx.cloud_log:
            ctx.cloud_log.event(event="stage", lecture_id=ctx.lecture_id, stage=stage.name, owner=stage.owner,
                                state=state, seconds=status["seconds"], message=status["message"])
            ctx.cloud_log.flush()
        return status

    if only is not None and stage.name not in only:
        if stage.outputs and all(ctx.has(o) for o in stage.outputs):
            ctx.publish(*[p for p in stage.publish or stage.outputs if p not in ctx.published], skip_existing=True)
            _record_artifacts(ctx)
            return finish("done", "not rerun; using existing files")
        return finish("skipped", "not selected")
    missing = [n for n in stage.needs if not ctx.has(n)]
    if missing:
        return finish("skipped", f"needs {', '.join(missing)}")
    publish = stage.publish or stage.outputs
    given = stage.outputs and all(o in ctx.given and ctx.has(o) for o in stage.outputs)
    chosen = only is not None and stage.name in only
    if given or (not ctx.fresh and not chosen and _up_to_date(ctx, stage)):
        ctx.publish(*[p for p in publish if p not in ctx.published], skip_existing=not given)
        _record_artifacts(ctx)
        return finish("done", f"{'using the given' if given else 'reused existing'} {', '.join(stage.outputs)}")

    ctx.db_call("set_stage", ctx.lecture_id, stage.name, status)
    ctx.log(f"{stage.name}: running ({stage.owner})")
    try:
        msg = stage.fn(ctx)
        ctx.publish(*publish)
        _record_artifacts(ctx)
        return finish("done", msg or "done")
    except SkipStage as exc:
        return finish("skipped", str(exc))
    except Exception as exc:
        tb = traceback.format_exc(limit=3)
        ctx.log(tb)
        return finish("failed", f"{type(exc).__name__}: {exc}")


def run_pipeline(ctx: Context, only: Optional[list[str]] = None) -> dict:
    ctx.work_dir.mkdir(parents=True, exist_ok=True)
    selected = set(only) if only else None
    if selected:
        unknown = selected - set(STAGE_BY_NAME)
        if unknown:
            raise ValueError(f"unknown stages {sorted(unknown)}; choose from {list(STAGE_BY_NAME)}")
    ctx.db_call("update_lecture", ctx.lecture_id, status="processing", failed_stage=None, stages=initial_stages())
    if ctx.cloud_log:
        ctx.db_call("update_lecture", ctx.lecture_id, log_url=ctx.cloud_log.url)
        ctx.cloud_log.event(event="pipeline_started", lecture_id=ctx.lecture_id, fresh=ctx.fresh,
                            stages=only or [s.name for s in STAGES])
    ctx.log(f"pipeline started in {ctx.work_dir}")
    t0 = time.time()
    results: dict[str, dict] = {}

    def run_list(names: list[str]) -> None:
        for n in names:
            results[n] = _run_stage(ctx, STAGE_BY_NAME[n], selected)

    run_list(["ingest"])
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="stage") as pool:
        futures = [pool.submit(run_list, BRANCH_SPEECH), pool.submit(run_list, BRANCH_VISION)]
        for f in futures:
            f.result()
    run_list(AFTER)

    failed = [s.name for s in STAGES if results.get(s.name, {}).get("state") == "failed" and not s.optional]
    status = "failed" if failed else "ready"
    ctx.db_call("update_lecture", ctx.lecture_id, status=status, failed_stage=failed[0] if failed else None)
    ctx.log(f"pipeline {status} in {time.time() - t0:.0f}s" + (f" (failed: {', '.join(failed)})" if failed else ""))
    if ctx.cloud_log:
        ctx.cloud_log.event(event="pipeline_finished", lecture_id=ctx.lecture_id, status=status,
                            seconds=round(time.time() - t0, 1), failed=failed)
        ctx.cloud_log.flush()
        if ctx.cloud_log.error:
            ctx.log(f"CloudWatch Logs stopped: {ctx.cloud_log.error}", cloud=False)
    return {s.name: results[s.name] for s in STAGES if s.name in results}


def hydrate(ctx: Context) -> list[str]:
    if not ctx.storage or ctx.fresh:
        return []
    got = []
    names = ctx.storage.list_names(ctx.lecture_id)
    for name in names:
        top = name.split("/")[0]
        if (name in ARTIFACTS or name == "video.mp4" or top == "frames") and not ctx.has(name):
            ctx.storage.download(lecture_key(ctx.lecture_id, name), ctx.path(name))
            got.append(name)
    return got
