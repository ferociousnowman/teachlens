from __future__ import annotations

from functools import lru_cache

import boto3
from botocore.config import Config

from .config import get_settings

_RETRIES = Config(retries={"max_attempts": 5, "mode": "standard"})


@lru_cache
def session() -> boto3.session.Session:
    return boto3.session.Session(region_name=get_settings().region)


def client(name: str):
    if name == "s3":
        region = get_settings().region
        cfg = _RETRIES.merge(Config(signature_version="s3v4", s3={"addressing_style": "virtual"}))
        return session().client("s3", config=cfg, endpoint_url=f"https://s3.{region}.amazonaws.com")
    return session().client(name, config=_RETRIES)


def resource(name: str):
    return session().resource(name, config=_RETRIES)


def reset() -> None:
    session.cache_clear()
    get_settings.cache_clear()
