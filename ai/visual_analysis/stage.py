from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

from backend.app.config import get_settings
from backend.app.contracts import FramesFile, VisualFrame, VisualsFile

FORMULA = re.compile(r"[A-Za-z0-9][A-Za-z0-9\s=+*/^().,\[\]{}-]*=[A-Za-z0-9\s+*/^().,\[\]{}-]+")


def _read_lines(tsv: str, width: int, height: int) -> list[tuple[str, list[float]]]:
    grouped: dict[tuple[str, str, str, str], list[tuple[str, int, int, int, int]]] = defaultdict(list)
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t"):
        if row.get("level") != "5":
            continue
        word = (row.get("text") or "").strip()
        try:
            confidence = float(row["conf"])
            left, top = int(row["left"]), int(row["top"])
            right, bottom = left + int(row["width"]), top + int(row["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if not word or confidence < 50 or not (0 <= left < right <= width and 0 <= top < bottom <= height):
            continue
        key = tuple(row.get(name, "") for name in ("page_num", "block_num", "par_num", "line_num"))
        grouped[key].append((word, left, top, right, bottom))

    lines = []
    for words in grouped.values():
        line = " ".join(word for word, *_ in words)
        if re.fullmatch(r"\d{1,2}:\d{2}", line):
            continue
        if sum(char.isalpha() for char in line) < 2 and not FORMULA.fullmatch(line):
            continue
        box = [min(item[1] for item in words) / width, min(item[2] for item in words) / height,
               max(item[3] for item in words) / width, max(item[4] for item in words) / height]
        lines.append((line, box))
    return lines


def analyse_image(image_path: Path, frame_id: str, t: float, width: int, height: int,
                  tesseract_cmd: str = "tesseract") -> VisualFrame:
    result = subprocess.run([tesseract_cmd, str(image_path), "stdout", "-l", "eng", "--psm", "11", "tsv"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
    if result.returncode:
        raise RuntimeError(f"Tesseract OCR failed: {result.stderr.strip()[:300]}")
    lines = _read_lines(result.stdout, width, height)
    regions = [{"kind": "text", "text": line, "box": box} for line, box in lines]
    equations = [{"latex": line, "box": box} for line, box in lines
                 if len(line) <= 100 and FORMULA.fullmatch(line)]
    description = "Visible text: " + " | ".join(line for line, _ in lines)[:500] if lines else ""
    return VisualFrame(frame_id=frame_id, t=t, content_types=["text"] if lines else [],
                       description=description, equations=equations, regions=regions, topics=[],
                       source="ocr", model="tesseract")


WINDOWS_TESSERACT = [Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
                     Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe")]


def find_tesseract(command: str) -> str | None:
    if Path(command).is_file():
        return command
    found = shutil.which(command)
    if found:
        return found
    return next((str(p) for p in WINDOWS_TESSERACT if p.is_file()), None)


def run(work_dir: Path, lecture_id: str) -> str:
    folder = Path(work_dir)
    manifest = FramesFile.model_validate_json((folder / "frames.json").read_text(encoding="utf-8"))
    if not manifest.frames:
        raise ValueError("frames.json contains no frames")
    command = find_tesseract(get_settings().tesseract_cmd)
    if command is None:
        raise RuntimeError("Tesseract is not installed or not on PATH; set TEACHLENS_TESSERACT_CMD to its executable")
    cache_path = folder / ".visual-analysis-cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    output = []
    for frame in manifest.frames:
        candidate = (folder / frame.file).resolve()
        if not candidate.is_relative_to(folder.resolve()) or not candidate.is_file():
            raise FileNotFoundError(f"frame image unavailable: {frame.file}")
        cached = cache.get(frame.frame_id)
        if cached and cached.get("hash") == frame.hash and cached.get("model") == "tesseract":
            visual = VisualFrame.model_validate(cached["result"])
        else:
            visual = analyse_image(candidate, frame.frame_id, frame.t, frame.width, frame.height, command)
            cache[frame.frame_id] = {"hash": frame.hash, "model": "tesseract", "result": visual.model_dump()}
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        output.append(visual)
    doc = VisualsFile(frames=output)
    (folder / "visuals.json").write_text(doc.model_dump_json(indent=2), encoding="utf-8")
    return f"{len(doc.frames)} frames read with Tesseract OCR"
