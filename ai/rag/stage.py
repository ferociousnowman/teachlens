from __future__ import annotations

import json
from pathlib import Path

from backend.app.contracts import ChunksFile
from .retrieve import tokens


def run(work_dir: Path, lecture_id: str) -> str:
    folder = Path(work_dir)
    chunks = ChunksFile.model_validate_json((folder / "chunks.json").read_text(encoding="utf-8")).chunks
    if any(c.lecture_id != lecture_id for c in chunks):
        raise ValueError("chunks.json includes a different lecture")
    index = {"lecture_id": lecture_id, "mode": "local_lexical", "entries": [
        {"chunk_id": c.chunk_id, "tokens": sorted(set(tokens(c.text)))} for c in chunks]}
    (folder / "retrieval-index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return f"{len(chunks)} chunks prepared for local lexical retrieval"
