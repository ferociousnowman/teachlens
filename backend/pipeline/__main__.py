from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

SHARED = ["transcript.json", "frames.json", "visuals.json", "gestures.json", "signs.json", "events.json",
          "chunks.json", "notes.json", "quiz.json", "landmarks.json.gz"]


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:40] or "lecture"


def print_stages(stages: dict) -> None:
    for name, st in stages.items():
        secs = f"{st['seconds']:.1f}s" if st.get("seconds") is not None else ""
        print(f"  {name:15s} {st.get('state', ''):8s} {secs:>8s}  {st.get('message', '')}")


def cmd_run(a) -> int:
    from backend.app.config import get_settings
    from backend.pipeline.runner import Context, hydrate, run_pipeline

    video = Path(a.video)
    if not video.exists():
        print(f"no such file: {video}", file=sys.stderr)
        return 2
    lecture_id = a.lecture_id or _slug(video.stem)
    terms = [t.strip() for t in (a.terms or "").split(",") if t.strip()]
    only = [s.strip() for s in a.only.split(",")] if a.only else None
    settings = get_settings()

    if a.local:
        ctx = Context(lecture_id=lecture_id, work_dir=settings.data_dir / lecture_id, settings=settings,
                      raw_video=video, slides=Path(a.slides) if a.slides else None, terms=terms, fresh=a.fresh)
    else:
        from backend.app.db import now_iso
        from backend.app.services import get_services, lecture_context
        from backend.app.storage import lecture_key
        from backend.pipeline.runner import initial_stages
        svc = get_services()
        item = svc.db.get_lecture(lecture_id)
        raw_key = lecture_key(lecture_id, f"raw/original{video.suffix.lower() or '.mp4'}")
        slides_key = lecture_key(lecture_id, "raw/slides.pdf") if a.slides else None
        if not item:
            item = {"lecture_id": lecture_id, "title": a.title or video.stem, "created_at": now_iso(),
                    "status": "uploaded", "raw_key": raw_key, "slides_key": slides_key, "terms": terms,
                    "stages": initial_stages(), "artifacts": []}
            svc.db.put_lecture(item)
        else:
            changes = {k: v for k, v in (("title", a.title), ("terms", terms or None), ("slides_key", slides_key)) if v}
            if changes:
                svc.db.update_lecture(lecture_id, **changes)
                item.update(changes)
        if not svc.storage.exists(item["raw_key"]):
            print(f"uploading {video.name} to {svc.storage.uri(item['raw_key'])}")
            svc.storage.put_file(video, item["raw_key"])
        if a.slides and not svc.storage.exists(slides_key):
            svc.storage.put_file(a.slides, slides_key, "application/pdf")
        ctx = lecture_context(svc, item, fresh=a.fresh, raw_video=video, slides=Path(a.slides) if a.slides else None)
        pulled = hydrate(ctx)
        if pulled:
            print(f"downloaded {len(pulled)} existing files from S3")

    if a.transcript:
        ctx.work_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.transcript, ctx.path("transcript.json"))
        ctx.given.add("transcript.json")

    results = run_pipeline(ctx, only)
    print(f"\nlecture {lecture_id}: files in {ctx.work_dir}")
    print_stages(results)
    if ctx.cloud_log and not ctx.cloud_log.error:
        print(f"\nCloudWatch Logs: {ctx.cloud_log.url}")

    if a.copy_to:
        dest = Path(a.copy_to)
        dest.mkdir(parents=True, exist_ok=True)
        copied = [n for n in SHARED if ctx.has(n) and shutil.copyfile(ctx.path(n), dest / n)]
        print(f"copied {', '.join(copied)} to {dest}")
    failed = [n for n, st in results.items() if st["state"] == "failed"]
    return 1 if failed else 0


def cmd_status(a) -> int:
    from backend.app.services import get_services
    item = get_services().db.get_lecture(a.lecture_id)
    if not item:
        print(f"no lecture {a.lecture_id}", file=sys.stderr)
        return 2
    print(f"{item['lecture_id']}  {item['title']}  status={item['status']}"
          + (f"  failed_stage={item['failed_stage']}" if item.get("failed_stage") else ""))
    print_stages(item.get("stages", {}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backend.pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process one lecture video")
    r.add_argument("video")
    r.add_argument("--title")
    r.add_argument("--lecture-id", help="default: made from the file name")
    r.add_argument("--slides", help="slide PDF; its terms go into Transcribe's custom vocabulary")
    r.add_argument("--terms", help="comma-separated technical words the lecture uses")
    r.add_argument("--local", action="store_true", help="no AWS: files stay in data/lectures/<id>/")
    r.add_argument("--transcript", help="use this transcript.json instead of running Transcribe")
    r.add_argument("--fresh", action="store_true", help="redo every stage instead of reusing outputs")
    r.add_argument("--only", help="comma-separated stages to run; the rest reuse existing files")
    r.add_argument("--copy-to", help="copy the JSON outputs here, e.g. sample_data/hero")
    s = sub.add_parser("status", help="show a lecture's stages from DynamoDB")
    s.add_argument("lecture_id")
    a = ap.parse_args(argv)
    try:
        return cmd_run(a) if a.cmd == "run" else cmd_status(a)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    for _s in (sys.stdout, sys.stderr):
        _s.reconfigure(errors="replace")
    from ai._quiet import quiet_native_logs
    quiet_native_logs()
    sys.exit(main())
