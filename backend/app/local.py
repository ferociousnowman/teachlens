from __future__ import annotations

import gzip
import hashlib
import hmac
import json
import secrets
import shutil
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path, PurePosixPath
from typing import Optional
from urllib.parse import quote

from .config import TABLES
from .db import now_iso


def safe_key(key: str) -> str:
    p = PurePosixPath(key)
    if not key or "\\" in key or p.is_absolute() or any(part in ("..", "") for part in key.split("/")):
        raise ValueError(f"bad file key {key!r}")
    return str(p)


class LocalStorage:
    def __init__(self, root: str | Path, public_url: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.public_url = public_url.rstrip("/")
        self.bucket = "local"
        secret_file = self.root / ".url-secret"
        if not secret_file.exists():
            secret_file.write_bytes(secrets.token_bytes(32))
        self._secret = secret_file.read_bytes()

    def path_for(self, key: str) -> Path:
        return self.root / safe_key(key)

    def uri(self, key: str) -> str:
        return str(self.path_for(key))

    def put_file(self, local: str | Path, key: str, content_type: Optional[str] = None) -> str:
        dest = self.path_for(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if Path(local).resolve() != dest.resolve():
            shutil.copyfile(local, dest)
        return key

    def put_json(self, key: str, doc) -> str:
        body = json.dumps(doc, ensure_ascii=False).encode("utf-8")
        if key.endswith(".gz"):
            body = gzip.compress(body)
        dest = self.path_for(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(body)
        return key

    def exists(self, key: str) -> bool:
        try:
            return self.path_for(key).is_file()
        except ValueError:
            return False

    def get_bytes(self, key: str) -> bytes:
        return self.path_for(key).read_bytes()

    def get_json(self, key: str):
        raw = self.get_bytes(key)
        if key.endswith(".gz"):
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8"))

    def download(self, key: str, local: str | Path) -> Path:
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.path_for(key), local)
        return local

    def list_names(self, lecture_id: str) -> list[str]:
        base = self.path_for(f"lectures/{lecture_id}")
        if not base.is_dir():
            return []
        return sorted(p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file())

    def sign(self, method: str, key: str, expires: int) -> str:
        msg = f"{method}\n{key}\n{expires}".encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()[:40]

    def verify(self, method: str, key: str, expires: int, sig: str) -> bool:
        return expires >= time.time() and hmac.compare_digest(self.sign(method, key, expires), sig or "")

    def _url(self, method: str, key: str, expires_in: int) -> str:
        safe_key(key)
        exp = int(time.time()) + expires_in
        return f"{self.public_url}/files/{quote(key)}?expires={exp}&sig={self.sign(method, key, exp)}"

    def presign_put(self, key: str, content_type: str, expires: int = 3600) -> str:
        return self._url("PUT", key, expires)

    def presign_get(self, key: str, expires: int = 3600) -> str:
        return self._url("GET", key, expires)


class LocalDB:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._run("CREATE TABLE IF NOT EXISTS items (tbl TEXT, pk TEXT, sk TEXT, doc TEXT, PRIMARY KEY (tbl, pk, sk))")

    def _run(self, sql: str, params: tuple = (), fetch: bool = False):
        with self._lock, closing(sqlite3.connect(self.path, timeout=30)) as conn:
            with conn:
                rows = conn.execute(sql, params).fetchall()
            return rows if fetch else None

    def _put(self, table: str, item: dict) -> None:
        pk, sk = TABLES[table]
        self._run("INSERT OR REPLACE INTO items VALUES (?, ?, ?, ?)",
                  (table, str(item[pk]), str(item[sk]) if sk else "", json.dumps(item, ensure_ascii=False)))

    def _get(self, table: str, pk: str, sk: str = "") -> Optional[dict]:
        rows = self._run("SELECT doc FROM items WHERE tbl = ? AND pk = ? AND sk = ?", (table, pk, sk), fetch=True)
        return json.loads(rows[0][0]) if rows else None

    def _query(self, table: str, pk: str) -> list[dict]:
        rows = self._run("SELECT doc FROM items WHERE tbl = ? AND pk = ? ORDER BY sk", (table, pk), fetch=True)
        return [json.loads(r[0]) for r in rows]

    def put_lecture(self, item: dict) -> None:
        self._put("lectures", item)

    def get_lecture(self, lecture_id: str) -> Optional[dict]:
        return self._get("lectures", lecture_id)

    def list_lectures(self) -> list[dict]:
        rows = self._run("SELECT doc FROM items WHERE tbl = 'lectures'", fetch=True)
        return sorted((json.loads(r[0]) for r in rows), key=lambda i: i.get("created_at", ""), reverse=True)

    def update_lecture(self, lecture_id: str, **fields) -> None:
        if not fields:
            return
        with self._lock:
            item = self.get_lecture(lecture_id)
            if item is None:
                return
            item.update(fields, updated_at=now_iso())
            self.put_lecture(item)

    def set_stage(self, lecture_id: str, stage: str, status: dict) -> None:
        with self._lock:
            item = self.get_lecture(lecture_id)
            if item is None:
                return
            item.setdefault("stages", {})[stage] = status
            item["updated_at"] = now_iso()
            self.put_lecture(item)

    def put_quiz(self, quiz: dict) -> None:
        self._put("quizzes", quiz)

    def get_quiz(self, quiz_id: str) -> Optional[dict]:
        return self._get("quizzes", quiz_id)

    def put_attempt(self, attempt: dict) -> None:
        self._put("progress", attempt)

    def list_attempts(self, user: str) -> list[dict]:
        return self._query("progress", user)

    def put_correction(self, item: dict) -> None:
        self._put("corrections", item)

    def list_corrections(self, lecture_id: str) -> list[dict]:
        return self._query("corrections", lecture_id)

    def log_question(self, lecture_id: str, question: str, answerable: Optional[bool],
                     at_time: Optional[float], level: str) -> None:
        self._put("questions", {
            "lecture_id": lecture_id, "asked_at": f"{now_iso()}#{uuid.uuid4().hex[:6]}",
            "question": question, "answerable": answerable, "at_time": at_time, "level": level,
        })

    def list_questions(self, lecture_id: str) -> list[dict]:
        return self._query("questions", lecture_id)
