from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

TARGET_FPS = 30
MAX_WIDTH = 1920


@lru_cache
def ffmpeg_exe() -> str:
    explicit = os.environ.get("TEACHLENS_FFMPEG")
    if explicit:
        return explicit
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("FFmpeg not found: pip install imageio-ffmpeg, or put ffmpeg on PATH") from exc


@dataclass
class MediaInfo:
    duration: Optional[float]
    width: Optional[int]
    height: Optional[int]
    fps: Optional[float]
    video_codec: Optional[str]
    has_audio: bool
    audio_codec: Optional[str]

    def as_dict(self) -> dict:
        return asdict(self)


_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VIDEO = re.compile(r"Stream #\d+:\d+.*?: Video: (\w+).*?, (\d{2,5})x(\d{2,5})")
_FPS = re.compile(r"(\d+(?:\.\d+)?) fps")
_AUDIO = re.compile(r"Stream #\d+:\d+.*?: Audio: (\w+)")


def probe(path: str | Path) -> MediaInfo:
    proc = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    err = proc.stderr
    if "Invalid data found" in err or "No such file" in err:
        raise ValueError(f"{path} is not a readable video: {err.strip().splitlines()[-1]}")
    d = _DURATION.search(err)
    duration = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3)) if d else None
    v = _VIDEO.search(err)
    fps = None
    if v:
        line = err[v.start():err.find("\n", v.start())]
        f = _FPS.search(line)
        fps = float(f.group(1)) if f else None
    a = _AUDIO.search(err)
    return MediaInfo(duration=duration, width=int(v.group(2)) if v else None, height=int(v.group(3)) if v else None,
                     fps=fps, video_codec=v.group(1) if v else None, has_audio=bool(a),
                     audio_codec=a.group(1) if a else None)


def clean_video(src: str | Path, dst: str | Path, fps: int = TARGET_FPS, max_width: int = MAX_WIDTH) -> MediaInfo:
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    info = probe(src)
    if not info.width:
        raise ValueError(f"{src} has no video stream")
    tmp = dst.with_name(dst.stem + ".part.mp4")
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src),
           "-map", "0:v:0", "-map", "0:a:0?",
           "-vf", f"fps={fps},scale='min({max_width},iw)':-2,format=yuv420p",
           "-fps_mode", "cfr",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-c:a", "aac", "-b:a", "128k", "-ac", "1", "-ar", "48000",
           "-movflags", "+faststart", str(tmp)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()[-800:]}")
    tmp.replace(dst)
    return probe(dst)


def make_test_video(path: str | Path, seconds: float = 3.0, size: str = "320x240", rate: int = 25,
                    audio: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
           "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-c:a", "aac"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest", str(path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return path
