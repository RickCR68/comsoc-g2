"""Many trials: run cells of settings in parallel, with a progress line and an on-disk checkpoint.

Checkpoint:
    - one JSON Lines file per experiment;
    - every finished trial is appended as one line, holding its settings and results;
    - an interrupted batch resumes: trials already in the file are read back instead of rerun.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from .. import trial


def job_key(label: str, settings: dict[str, Any], rep: int) -> str:
    """Identify a trial by its cell (label and settings) and repetition."""
    cell = json.dumps([label, settings, rep], sort_keys=True, default=_plain)
    return hashlib.sha256(cell.encode()).hexdigest()[:16]


def trial_rng(label: str, rep: int) -> np.random.Generator:
    """The random stream of repetition `rep` of the cells labelled `label`.

    - a batch trial reruns as `trial.run_trial(settings, trial_rng(label, rep))`, with the label, rep and settings of its row.
    """
    h = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little")
    return np.random.default_rng(np.random.SeedSequence([h, rep]))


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
    """A one-line progress report with an estimate of the time left, updated at most every second."""

    def __init__(self, total: int, stream: TextIO | None = None) -> None:
        self.total, self.stream = total, stream or sys.stderr  # stderr at creation, not import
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
                f"\r{self.count}/{self.total} trials, {timedelta(seconds=round(now - self.start))} "
                f"elapsed, about {timedelta(seconds=round(left))} left{end}"
            )
            self.stream.flush()


def run_cells(
    cells: list[tuple[str, trial.Settings]],
    reps: int,
    workers: int = 1,
    checkpoint: str | Path | None = None,
    progress: bool = False,
) -> list[dict[str, Any]]:
    """Run `reps` trials of every `(label, Settings)` cell; one dict per trial.

    - seeds depend only on (label, repetition), so results do not depend on `workers`;
    - `checkpoint`: a file where every finished trial is saved;
        - trials already in it are read back instead of rerun, so an interrupted batch resumes with the same numbers;
    - `progress`: print the number of trials done and an estimate of the time left.
    """
    jobs = [(lab, trial_settings, r) for lab, trial_settings in cells for r in range(reps)]
    keys = [job_key(lab, asdict(trial_settings), r) for lab, trial_settings, r in jobs]
    saved = Checkpoint(checkpoint) if checkpoint is not None else None
    rows: dict[str, dict[str, Any]] = dict(saved.done) if saved else {}
    pending = {k: job for k, job in zip(keys, jobs, strict=True) if k not in rows}
    progress_line = Progress(len(pending)) if progress and pending else None
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        done = pool.map(_work, pending.values()) if pool else map(_work, pending.values())
        for key, row in zip(pending, done, strict=True):
            rows[key] = saved.add(key, row) if saved else row
            if progress_line:
                progress_line.step()
    return [rows[k] for k in keys]


def _plain(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"cannot store {type(x).__name__} in a checkpoint")


def _work(job: tuple[str, trial.Settings, int]) -> dict[str, Any]:
    label, trial_settings, rep = job
    measures = trial.run_trial(trial_settings, trial_rng(label, rep))
    return {"label": label, "rep": rep, **asdict(trial_settings), **asdict(measures)}
