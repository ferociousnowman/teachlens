from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import quote

from botocore.exceptions import BotoCoreError, ClientError


def console_url(region: str, group: str, stream: Optional[str] = None) -> str:
    def enc(s: str) -> str:
        return quote(s, safe="").replace("%", "$25")
    url = f"https://{region}.console.aws.amazon.com/cloudwatch/home?region={region}#logsV2:log-groups/log-group/{enc(group)}"
    return url + (f"/log-events/{enc(stream)}" if stream else "")


def ensure_group(logs, group: str, retention_days: int = 14) -> None:
    try:
        logs.create_log_group(logGroupName=group, tags={"project": "teachlens"})
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceAlreadyExistsException":
            raise
    try:
        logs.put_retention_policy(logGroupName=group, retentionInDays=retention_days)
    except ClientError:
        pass


class CloudWatchLog:
    def __init__(self, logs, group: str, stream: str, region: str):
        self.logs = logs
        self.group = group
        self.stream = stream
        self.url = console_url(region, group, stream)
        self.error: Optional[str] = None
        self._buf: list[dict] = []
        self._lock = threading.Lock()
        ensure_group(logs, group)
        try:
            logs.create_log_stream(logGroupName=group, logStreamName=stream)
        except ClientError as exc:
            if exc.response["Error"]["Code"] != "ResourceAlreadyExistsException":
                raise

    @classmethod
    def open(cls, logs, group: str, lecture_id: str, region: str) -> tuple[Optional["CloudWatchLog"], str]:
        stream = f"{lecture_id}/{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H-%M-%SZ')}"
        try:
            return cls(logs, group, stream, region), ""
        except (ClientError, BotoCoreError) as exc:
            return None, f"CloudWatch Logs off: {exc}"

    def write(self, message: str) -> None:
        if self.error:
            return
        with self._lock:
            self._buf.append({"timestamp": int(time.time() * 1000), "message": message})
            full = len(self._buf) >= 50
        if full:
            self.flush()

    def event(self, **fields) -> None:
        self.write(json.dumps(fields, ensure_ascii=False, default=str))

    def flush(self) -> None:
        with self._lock:
            batch, self._buf = self._buf, []
        if not batch or self.error:
            return
        batch.sort(key=lambda e: e["timestamp"])
        try:
            self.logs.put_log_events(logGroupName=self.group, logStreamName=self.stream, logEvents=batch)
        except (ClientError, BotoCoreError) as exc:
            self.error = str(exc)
