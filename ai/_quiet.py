from __future__ import annotations

import io
import os
import sys


def quiet_native_logs() -> None:
    if os.environ.get("TEACHLENS_NATIVE_LOGS") or getattr(quiet_native_logs, "done", False):
        return
    try:
        sys.stderr.flush()
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
        sys.stderr = io.TextIOWrapper(os.fdopen(saved, "wb", 0), encoding="utf-8", write_through=True)
        quiet_native_logs.done = True
    except (OSError, ValueError):
        pass
