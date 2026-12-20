from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from . import aws
from .config import Settings, get_settings
from .db import DB
from .storage import Storage


@dataclass
class Services:
    settings: Settings
    storage: object
    db: object
    transcribe: object
    bedrock: object


@lru_cache
def get_services() -> Services:
    s = get_settings()
    if s.storage == "local":
        from .local import LocalStorage
        storage = LocalStorage(s.store_dir, s.public_url)
    else:
        storage = Storage(aws.client("s3"), s.require_bucket())
    if s.db == "local":
        from .local import LocalDB
        db = LocalDB(s.store_dir / "teachlens.sqlite3")
    else:
        db = DB(aws.resource("dynamodb"), s)
    return Services(
        settings=s,
        storage=storage,
        db=db,
        transcribe=aws.client("transcribe") if s.transcriber == "aws" else None,
        bedrock=aws.client("bedrock-runtime"),
    )


def reset_services() -> None:
    get_services.cache_clear()
    aws.reset()


def lecture_context(svc: Services, lecture: dict, fresh: bool = False, raw_video=None, slides=None,
                    log_fn: Optional[callable] = None):
    from backend.pipeline.runner import Context
    kw = {"log_fn": log_fn} if log_fn else {}
    ctx = Context(
        lecture_id=lecture["lecture_id"], work_dir=svc.settings.data_dir / lecture["lecture_id"],
        settings=svc.settings, storage=svc.storage, db=svc.db, transcribe=svc.transcribe,
        raw_video=raw_video, raw_key=lecture.get("raw_key"), slides=slides, slides_key=lecture.get("slides_key"),
        terms=list(lecture.get("terms") or []), fresh=fresh, **kw)
    if svc.settings.log_group:
        from .cloudwatch import CloudWatchLog
        ctx.cloud_log, note = CloudWatchLog.open(aws.client("logs"), svc.settings.log_group, ctx.lecture_id,
                                                 svc.settings.region)
        if note:
            ctx.log(note)
    return ctx
