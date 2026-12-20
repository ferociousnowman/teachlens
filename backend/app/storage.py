from __future__ import annotations

import gzip
import json
import mimetypes
from pathlib import Path
from typing import Optional

from botocore.exceptions import ClientError

ARTIFACTS = {
    "transcript.json": "application/json",
    "frames.json": "application/json",
    "visuals.json": "application/json",
    "landmarks.json.gz": "application/json",
    "gestures.json": "application/json",
    "signs.json": "application/json",
    "events.json": "application/json",
    "chunks.json": "application/json",
    "notes.json": "application/json",
    "quiz.json": "application/json",
}


def lecture_prefix(lecture_id: str) -> str:
    return f"lectures/{lecture_id}/"


def lecture_key(lecture_id: str, name: str) -> str:
    return f"{lecture_prefix(lecture_id)}{name}"


class Storage:
    def __init__(self, s3, bucket: str):
        self.s3 = s3
        self.bucket = bucket

    def uri(self, key: str) -> str:
        return f"s3://{self.bucket}/{key}"

    def put_file(self, local: str | Path, key: str, content_type: Optional[str] = None) -> str:
        local = Path(local)
        ctype = content_type or _content_type(local.name)
        extra = {"ContentType": ctype}
        if local.name.endswith(".gz"):
            extra = {"ContentType": "application/json", "ContentEncoding": "gzip"}
        self.s3.upload_file(str(local), self.bucket, key, ExtraArgs=extra)
        return key

    def put_json(self, key: str, doc) -> str:
        body = json.dumps(doc, ensure_ascii=False).encode("utf-8")
        extra = {}
        if key.endswith(".gz"):
            body = gzip.compress(body)
            extra = {"ContentEncoding": "gzip"}
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=body, ContentType="application/json", **extra)
        return key

    def exists(self, key: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def get_bytes(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def get_json(self, key: str):
        raw = self.get_bytes(key)
        if key.endswith(".gz"):
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8"))

    def download(self, key: str, local: str | Path) -> Path:
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        self.s3.download_file(self.bucket, key, str(local))
        return local

    def list_names(self, lecture_id: str) -> list[str]:
        prefix = lecture_prefix(lecture_id)
        names = []
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix):
            names += [o["Key"][len(prefix):] for o in page.get("Contents", [])]
        return names

    def presign_put(self, key: str, content_type: str, expires: int = 3600) -> str:
        return self.s3.generate_presigned_url(
            "put_object", Params={"Bucket": self.bucket, "Key": key, "ContentType": content_type}, ExpiresIn=expires)

    def presign_get(self, key: str, expires: int = 3600) -> str:
        return self.s3.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=expires)


def _content_type(name: str) -> str:
    if name.endswith(".json"):
        return "application/json"
    return mimetypes.guess_type(name)[0] or "application/octet-stream"
