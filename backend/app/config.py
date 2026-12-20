from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

try:
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env", override=False)
except ImportError:
    pass


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass
class Settings:
    region: str = field(default_factory=lambda: _env("AWS_REGION") or _env("AWS_DEFAULT_REGION") or "us-east-1")
    bucket: str = field(default_factory=lambda: _env("TEACHLENS_BUCKET"))
    table_prefix: str = field(default_factory=lambda: _env("TEACHLENS_TABLE_PREFIX", "teachlens-"))
    gemini_api_key: str = field(default_factory=lambda: _env("GEMINI_API_KEY"))
    quiz_model: str = field(default_factory=lambda: _env("TEACHLENS_QUIZ_MODEL", "gemini-3.5-flash-lite"))
    tutor_model: str = field(default_factory=lambda: _env("TEACHLENS_TUTOR_MODEL", "gemini-3.5-flash-lite"))
    tesseract_cmd: str = field(default_factory=lambda: _env("TEACHLENS_TESSERACT_CMD", "tesseract"))
    language: str = field(default_factory=lambda: _env("TEACHLENS_TRANSCRIBE_LANGUAGE", "en-IN"))
    data_dir: Path = field(default_factory=lambda: Path(_env("TEACHLENS_DATA_DIR") or REPO_ROOT / "data" / "lectures"))
    cors_origins: list[str] = field(default_factory=lambda: [
        o.strip() for o in _env("TEACHLENS_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()])
    gesture_fps: float = field(default_factory=lambda: float(_env("TEACHLENS_GESTURE_FPS", "15")))
    storage: str = field(default_factory=lambda: _env("TEACHLENS_STORAGE", "s3").lower())
    db: str = field(default_factory=lambda: _env("TEACHLENS_DB", "dynamodb").lower())
    transcriber: str = field(default_factory=lambda: _env("TEACHLENS_TRANSCRIBER", "aws").lower())
    whisper_model: str = field(default_factory=lambda: _env("TEACHLENS_WHISPER_MODEL", "small"))
    store_dir: Path = field(default_factory=lambda: Path(_env("TEACHLENS_STORE_DIR") or REPO_ROOT / "data" / "store"))
    public_url: str = field(default_factory=lambda: _env("TEACHLENS_PUBLIC_URL", "http://localhost:8000").rstrip("/"))
    log_group: str = field(default_factory=lambda: _env("TEACHLENS_LOG_GROUP"))
    url_expiry: int = 3600

    def table(self, name: str) -> str:
        return f"{self.table_prefix}{name}"

    def require_bucket(self) -> str:
        if not self.bucket:
            raise RuntimeError("TEACHLENS_BUCKET is not set. Copy .env.example to .env and fill it in.")
        return self.bucket


@lru_cache
def get_settings() -> Settings:
    return Settings()


TABLES = {
    "lectures": ("lecture_id", None),
    "quizzes": ("quiz_id", None),
    "progress": ("user", "attempt_id"),
    "corrections": ("lecture_id", "correction_id"),
    "questions": ("lecture_id", "asked_at"),
}
