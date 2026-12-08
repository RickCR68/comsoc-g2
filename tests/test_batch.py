"""Checkpointed batches must give the same trials as uninterrupted ones."""

import io

import pandas as pd

from wnv import batch, tsang

CELLS = [
    ("ER", tsang.Settings(n=40, graph_params={"pr": 0.15})),
    ("BA", tsang.Settings(n=40, topology="tl_ba", graph_params={"attach": 3})),
]


def frame(rows):
    return pd.DataFrame(rows).astype({"converged": bool})


def test_resumed_run_equals_uninterrupted_run(tmp_path):
    path = tmp_path / "exp.jsonl"
    full = tsang.run_cells(CELLS, reps=3)
    tsang.run_cells(CELLS, reps=3, checkpoint=path)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:2]) + "\n" + lines[2][:40], encoding="utf-8")  # cut mid-line

    resumed = tsang.run_cells(CELLS, reps=3, checkpoint=path)
    pd.testing.assert_frame_equal(frame(resumed), frame(full), check_dtype=False)
    assert len(batch.Checkpoint(path).done) == 6


def test_finished_trials_are_not_rerun(tmp_path, monkeypatch):
    path = tmp_path / "exp.jsonl"
    first = tsang.run_cells(CELLS, reps=2, checkpoint=path)
    monkeypatch.setattr(tsang, "_work", lambda job: (_ for _ in ()).throw(AssertionError(job)))
    assert tsang.run_cells(CELLS, reps=2, checkpoint=path) == first


def test_one_worker_equals_several(tmp_path):
    one = tsang.run_cells(CELLS, reps=2, checkpoint=tmp_path / "one.jsonl")
    two = tsang.run_cells(CELLS, reps=2, workers=2, checkpoint=tmp_path / "two.jsonl")
    assert one == two


def test_same_label_with_other_settings_is_a_different_trial():
    st = CELLS[0][1]
    other = tsang.Settings(n=40, graph_params={"pr": 0.2})
    assert batch.job_key("ER", vars(st), 0) != batch.job_key("ER", vars(other), 0)


def test_progress_reports_count_and_time_left():
    out = io.StringIO()
    bar = batch.Progress(2, stream=out)
    bar.step()
    bar.step()
    assert out.getvalue().endswith("2/2 trials, 0:00:00 elapsed, about 0:00:00 left\n")
