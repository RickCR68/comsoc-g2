"""Bookkeeping for long batches of trials: a progress line and an on-disk checkpoint.

A checkpoint is one JSON Lines file per experiment. Every finished trial is appended as one
line, holding its settings and results, so an interrupted batch can be resumed: trials already
in the file are read back instead of rerun.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, TextIO

import numpy as np


def job_key(label: str, settings: dict[str, Any], rep: int) -> str:
    """Identify a trial by its cell (label and settings) and repetition."""
    cell = json.dumps([label, settings, rep], sort_keys=True, default=_plain)
    return hashlib.sha256(cell.encode()).hexdigest()[:16]


def _plain(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"cannot store {type(x).__name__} in a checkpoint")


class Checkpoint:
    """Finished trials of one experiment, kept in a JSON Lines file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.done: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            text = self.path.read_text(encoding="utf-8")
            whole = text[: text.rfind("\n") + 1]  # drop a last line cut short by an interruption
            if whole != text:
                self.path.write_text(whole, encoding="utf-8")
            for line in whole.splitlines():
                entry = json.loads(line)
                self.done[entry["key"]] = entry["row"]
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, key: str, row: dict[str, Any]) -> dict[str, Any]:
        """Append one trial and return its row as it reads back from disk."""
        line = json.dumps({"key": key, "row": row}, default=_plain)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        stored: dict[str, Any] = json.loads(line)["row"]
        return stored


class Progress:
    """A one-line progress report with an estimate of the time left, updated at most every
    second."""

    def __init__(self, total: int, stream: TextIO = sys.stderr) -> None:
        self.total, self.stream = total, stream
        self.count = 0
        self.start = self.last = time.perf_counter()

    def step(self) -> None:
        self.count += 1
        now = time.perf_counter()
        if now - self.last >= 1 or self.count == self.total:
            self.last = now
            left = (now - self.start) / self.count * (self.total - self.count)
            end = "\n" if self.count == self.total else ""
            self.stream.write(
                f"\r{self.count}/{self.total} trials, {_clock(now - self.start)} elapsed, "
                f"about {_clock(left)} left{end}"
            )
            self.stream.flush()


def _clock(seconds: float) -> str:
    m, s = divmod(round(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}"
