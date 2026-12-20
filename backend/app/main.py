from __future__ import annotations

import importlib
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from typing import Optional

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from .config import get_settings
from .contracts import (
    ChatRequest, ChatResponse, Correction, CorrectionRequest, Lecture, ProcessRequest, PublicQuiz,
    QuizRequest, QuizResult, QuizSubmission, UploadUrlRequest, UploadUrlResponse, UrlResponse,
)
from .db import new_id, now_iso
from .quiz import generate_quiz, make_gemini_client, public_quiz, score_quiz
from .services import Services, get_services, lecture_context
from .storage import ARTIFACTS, lecture_key

log = logging.getLogger("teachlens")

app = FastAPI(title="TeachLens API", version="1.0",
              description="Lecture upload, processing status, lecture files, tutor chat, quizzes and corrections.")
app.add_middleware(CORSMiddleware, allow_origins=get_settings().cors_origins, allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
FRAME_ID = re.compile(r"^f\d{7}$")
_jobs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipeline")
_running: set[str] = set()
_running_lock = threading.Lock()


def svc() -> Services:
    try:
        return get_services()
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))


def _lecture(s: Services, lecture_id: str) -> dict:
    item = s.db.get_lecture(lecture_id)
    if not item:
        raise HTTPException(404, f"no lecture {lecture_id}")
    return item


@app.exception_handler(ClientError)
async def _aws_error(_, exc: ClientError):
    code = exc.response.get("Error", {}).get("Code", "")
    status = 404 if code in ("NoSuchKey", "404", "ResourceNotFoundException") else 502
    return JSONResponse({"detail": f"AWS {code}: {exc.response.get('Error', {}).get('Message', '')}"}, status_code=status)


@app.exception_handler(FileNotFoundError)
async def _missing_file(_, exc: FileNotFoundError):
    return JSONResponse({"detail": "file not found"}, status_code=404)


def _local_file(s: Services, method: str, key: str, expires: int, sig: str):
    from .local import LocalStorage
    if not isinstance(s.storage, LocalStorage):
        raise HTTPException(404, "files are served by S3 in this setup")
    try:
        path = s.storage.path_for(key)
    except ValueError:
        raise HTTPException(404, "bad file key")
    if not s.storage.verify(method, key, expires, sig):
        raise HTTPException(403, "this link is invalid or expired")
    return path


@app.put("/files/{key:path}")
async def put_local_file(key: str, request: Request, expires: int = 0, sig: str = "", s: Services = Depends(svc)):
    path = _local_file(s, "PUT", key, expires, sig)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
    tmp.replace(path)
    return {"key": key, "bytes": path.stat().st_size}


@app.get("/files/{key:path}")
def get_local_file(key: str, expires: int = 0, sig: str = "", s: Services = Depends(svc)):
    path = _local_file(s, "GET", key, expires, sig)
    if not path.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(path)


@app.get("/health")
def health():
    s = get_settings()
    return {"ok": True, "region": s.region, "bucket_set": bool(s.bucket), "quiz_model": s.quiz_model,
            "storage": s.storage, "db": s.db, "transcriber": s.transcriber, "log_group": s.log_group}


@app.post("/lectures/upload-url", response_model=UploadUrlResponse)
def upload_url(req: UploadUrlRequest, s: Services = Depends(svc)):
    ext = PurePosixPath(req.filename).suffix.lower() or ".mp4"
    if ext not in VIDEO_EXTS:
        raise HTTPException(400, f"unsupported video type {ext}; use one of {sorted(VIDEO_EXTS)}")
    from backend.pipeline.runner import initial_stages
    lecture_id = new_id("lec_")
    raw_key = lecture_key(lecture_id, f"raw/original{ext}")
    exp = s.settings.url_expiry
    video = {"url": s.storage.presign_put(raw_key, req.content_type, exp), "key": raw_key,
             "headers": {"Content-Type": req.content_type}, "expires_in": exp}
    slides, slides_key = None, None
    if req.slides_filename:
        slides_key = lecture_key(lecture_id, "raw/slides.pdf")
        slides = {"url": s.storage.presign_put(slides_key, "application/pdf", exp), "key": slides_key,
                  "headers": {"Content-Type": "application/pdf"}, "expires_in": exp}
    item = {"lecture_id": lecture_id, "title": req.title, "created_at": now_iso(), "status": "uploading",
            "raw_key": raw_key, "slides_key": slides_key, "terms": req.terms, "stages": initial_stages(),
            "artifacts": []}
    s.db.put_lecture(item)
    return {"lecture_id": lecture_id, "video": video, "slides": slides}


def _run_job(lecture_id: str, fresh: bool) -> None:
    from backend.pipeline.runner import hydrate, run_pipeline
    s = get_services()
    try:
        ctx = lecture_context(s, s.db.get_lecture(lecture_id), fresh=fresh, log_fn=log.info)
        hydrate(ctx)
        run_pipeline(ctx)
    except Exception as exc:
        log.exception("pipeline crashed for %s", lecture_id)
        s.db.update_lecture(lecture_id, status="failed", failed_stage="runner", error=str(exc)[:500])
    finally:
        with _running_lock:
            _running.discard(lecture_id)


@app.post("/lectures/{lecture_id}/process", response_model=Lecture)
def process(lecture_id: str, req: Optional[ProcessRequest] = None, s: Services = Depends(svc)):
    item = _lecture(s, lecture_id)
    with _running_lock:
        if lecture_id in _running:
            raise HTTPException(409, "this lecture is already processing")
        if not s.storage.exists(item["raw_key"]) and not s.storage.exists(lecture_key(lecture_id, "video.mp4")):
            raise HTTPException(409, "the video upload has not finished (PUT it to the upload URL first)")
        _running.add(lecture_id)
    s.db.update_lecture(lecture_id, status="processing")
    _jobs.submit(_run_job, lecture_id, bool(req and req.fresh))
    return _lecture(s, lecture_id)


@app.get("/lectures", response_model=list[Lecture])
def list_lectures(s: Services = Depends(svc)):
    return s.db.list_lectures()


@app.get("/lectures/{lecture_id}", response_model=Lecture)
def get_lecture(lecture_id: str, s: Services = Depends(svc)):
    return _lecture(s, lecture_id)


@app.get("/lectures/{lecture_id}/artifacts/{name}")
def get_artifact(lecture_id: str, name: str, with_corrections: bool = Query(False), s: Services = Depends(svc)):
    if name not in ARTIFACTS:
        raise HTTPException(404, f"unknown file {name}; choose from {sorted(ARTIFACTS)}")
    key = lecture_key(lecture_id, name)
    if not s.storage.exists(key):
        raise HTTPException(404, f"{name} is not ready for {lecture_id}")
    if name.endswith(".gz"):
        return Response(s.storage.get_bytes(key), media_type="application/json", headers={"Content-Encoding": "gzip"})
    if with_corrections and name in ("gestures.json", "signs.json", "events.json"):
        return _apply_corrections(s.storage.get_json(key), s.db.list_corrections(lecture_id), name.split(".")[0])
    return Response(s.storage.get_bytes(key), media_type="application/json")


@app.get("/lectures/{lecture_id}/video-url", response_model=UrlResponse)
def video_url(lecture_id: str, s: Services = Depends(svc)):
    _lecture(s, lecture_id)
    key = lecture_key(lecture_id, "video.mp4")
    if not s.storage.exists(key):
        raise HTTPException(404, "video.mp4 is not ready yet (the ingest stage makes it)")
    return {"url": s.storage.presign_get(key, s.settings.url_expiry), "expires_in": s.settings.url_expiry}


@app.get("/lectures/{lecture_id}/frames/{frame_id}")
def frame(lecture_id: str, frame_id: str, s: Services = Depends(svc)):
    if not FRAME_ID.match(frame_id):
        raise HTTPException(404, "frame ids look like f0005000")
    return RedirectResponse(s.storage.presign_get(lecture_key(lecture_id, f"frames/{frame_id}.jpg"), 900))


TUTOR_MODULES = ("ai.agent.service", "ai.rag.service")


def _tutor():
    for name in TUTOR_MODULES:
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name and name.startswith(exc.name):
                continue
            raise
        if hasattr(mod, "chat"):
            return mod.chat
    return None


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, s: Services = Depends(svc)):
    _lecture(s, req.lecture_id)
    fn = _tutor()
    if fn is None:
        raise HTTPException(501, "the tutor is not built yet: Member 3 adds ai/agent/service.py with chat(request) -> response")
    out = ChatResponse.model_validate(fn(req))
    for c in out.citations:
        if c.frame_id and not c.frame_url and FRAME_ID.match(c.frame_id):
            c.frame_url = f"/lectures/{req.lecture_id}/frames/{c.frame_id}"
    try:
        s.db.log_question(req.lecture_id, req.question, out.answerable, req.at_time, req.level)
    except (ClientError, BotoCoreError):
        log.warning("could not log the question", exc_info=True)
    return out


@app.get("/lectures/{lecture_id}/questions")
def questions(lecture_id: str, s: Services = Depends(svc)):
    return s.db.list_questions(lecture_id)


@app.post("/lectures/{lecture_id}/quiz", response_model=PublicQuiz)
def make_quiz(lecture_id: str, req: Optional[QuizRequest] = None, s: Services = Depends(svc)):
    req = req or QuizRequest()
    _lecture(s, lecture_id)
    key = lecture_key(lecture_id, "transcript.json")
    if not s.storage.exists(key):
        raise HTTPException(409, "transcript.json is not ready yet, so there is nothing to quiz on")
    transcript = s.storage.get_json(key)
    extra = {}
    for name in ("events", "visuals"):
        k = lecture_key(lecture_id, f"{name}.json")
        extra[name] = s.storage.get_json(k) if s.storage.exists(k) else None
    if not s.settings.gemini_api_key:
        raise HTTPException(503, "GEMINI_API_KEY is not configured on the API server")
    try:
        client = make_gemini_client(s.settings.gemini_api_key)
        try:
            quiz = generate_quiz(client, s.settings.quiz_model, lecture_id, transcript, extra["events"],
                                 extra["visuals"], req.n, req.level)
        finally:
            client.close()
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(502, f"quiz generation failed: {exc}")
    except Exception as exc:
        log.exception("Gemini quiz generation failed")
        raise HTTPException(502, "quiz generation failed: Gemini request unavailable") from exc
    s.db.put_quiz(quiz)
    s.storage.put_json(lecture_key(lecture_id, "quiz.json"), quiz)
    return public_quiz(quiz)


@app.get("/quizzes/{quiz_id}", response_model=PublicQuiz)
def get_quiz(quiz_id: str, s: Services = Depends(svc)):
    quiz = s.db.get_quiz(quiz_id)
    if not quiz:
        raise HTTPException(404, f"no quiz {quiz_id}")
    return public_quiz(quiz)


@app.post("/quizzes/{quiz_id}/submit", response_model=QuizResult)
def submit_quiz(quiz_id: str, sub: QuizSubmission, s: Services = Depends(svc)):
    quiz = s.db.get_quiz(quiz_id)
    if not quiz:
        raise HTTPException(404, f"no quiz {quiz_id}")
    if len(sub.answers) != len(quiz["questions"]):
        raise HTTPException(400, f"expected {len(quiz['questions'])} answers, got {len(sub.answers)}")
    result = score_quiz(quiz, sub.answers, sub.user)
    s.db.put_attempt(result)
    return result


@app.get("/users/{user}/progress", response_model=list[QuizResult])
def progress(user: str, s: Services = Depends(svc)):
    return s.db.list_attempts(user)


@app.post("/lectures/{lecture_id}/corrections", response_model=Correction)
def add_correction(lecture_id: str, req: CorrectionRequest, s: Services = Depends(svc)):
    _lecture(s, lecture_id)
    item = {**req.model_dump(), "lecture_id": lecture_id, "correction_id": f"{now_iso()}#{new_id()}",
            "created_at": now_iso()}
    s.db.put_correction(item)
    return item


@app.get("/lectures/{lecture_id}/corrections", response_model=list[Correction])
def list_corrections(lecture_id: str, s: Services = Depends(svc)):
    return s.db.list_corrections(lecture_id)


def _apply_corrections(doc: dict, corrections: list[dict], file: str) -> dict:
    latest = {}
    for c in sorted(corrections, key=lambda c: c["correction_id"]):
        if c["file"] == file:
            latest[(c["item_id"], c["field"])] = c
    for e in doc.get("events", []):
        for (item_id, field), c in latest.items():
            if e.get("id") == item_id:
                e.setdefault("corrected_from", {})[field] = e.get(field)
                e[field] = c["new_value"]
    return doc

