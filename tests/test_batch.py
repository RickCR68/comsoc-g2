"""Checkpointed batches must give the same trials as uninterrupted ones."""

import dataclasses
import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wnv import trial
from wnv.study import batch

CELLS = [
    ("ER", trial.Settings(n=40, topology_params={"pr": 0.15})),
    ("BA", trial.Settings(n=40, topology="tl_ba", topology_params={"attach": 3})),
]


def frame(rows):
    return pd.DataFrame(rows).astype({"converged": bool})


class TestRunCells:
    def test_reports_progress_when_asked(self, capsys):
        batch.run_cells(CELLS, reps=1, progress=True)
        assert "2/2 trials" in capsys.readouterr().err

    def test_is_quiet_by_default(self, capsys):
        batch.run_cells(CELLS, reps=1)
        assert capsys.readouterr().err == ""

    def test_keeps_apart_cells_that_share_a_label_or_settings(self):
        trial_settings = CELLS[0][1]
        cells = [("a", trial_settings), ("b", trial_settings), ("a", CELLS[1][1])]
        rows = batch.run_cells(cells, reps=1)
        assert [(r["label"], r["topology"]) for r in rows] == [
            ("a", "tl_er"),
            ("b", "tl_er"),
            ("a", "tl_ba"),
        ]

    @pytest.fixture
    def rows(self):
        return batch.run_cells(CELLS, reps=2)

    def test_gives_one_row_per_trial_with_its_label_and_settings(self, rows):
        assert len(rows) == 4 and rows[0]["label"] == "ER" and rows[0]["n"] == 40

    def test_has_a_column_for_every_setting_and_measure(self, rows):
        columns = ["label", "rep"] + [
            f.name
            for record in (trial.Settings, trial.run.Trial)
            for f in dataclasses.fields(record)
        ]
        assert list(rows[0]) == columns


class TestRunCellsWithACheckpoint:
    def test_resumes_with_the_same_trials_as_an_uninterrupted_run(self, tmp_path):
        path = tmp_path / "exp.jsonl"
        full = batch.run_cells(CELLS, reps=3)
        batch.run_cells(CELLS, reps=3, checkpoint=path)
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text(
            "\n".join(lines[:2]) + "\n" + lines[2][:40], encoding="utf-8"
        )  # cut mid-line

        resumed = batch.run_cells(CELLS, reps=3, checkpoint=path)
        pd.testing.assert_frame_equal(frame(resumed), frame(full), check_dtype=False)
        assert len(batch.Checkpoint(path).done) == 6

    def test_does_not_rerun_finished_trials(self, tmp_path):
        path = tmp_path / "exp.jsonl"
        first = batch.run_cells(CELLS, reps=2, checkpoint=path)
        saved = path.read_text(encoding="utf-8")
        assert batch.run_cells(CELLS, reps=2, checkpoint=path) == first
        assert path.read_text(encoding="utf-8") == saved  # nothing rerun, so nothing appended

    def test_creates_the_checkpoints_folder(self, tmp_path):
        path = tmp_path / "results" / "raw" / "exp.jsonl"
        batch.run_cells(CELLS[:1], reps=1, checkpoint=path)
        assert len(batch.Checkpoint(path).done) == 1

    def test_gives_the_same_trials_with_one_worker_or_several(self, tmp_path):
        one = batch.run_cells(CELLS, reps=2, checkpoint=tmp_path / "one.jsonl")
        two = batch.run_cells(CELLS, reps=2, workers=2, checkpoint=tmp_path / "two.jsonl")
        assert one == two


class TestTrialRng:
    def test_reruns_a_batch_trial_from_its_label_and_rep(self):
        trial_settings = trial.Settings(n=40, weighting_params={"p": 0.5}, max_rounds=200)
        row = batch.run_cells([("cell", trial_settings)], 3)[2]
        rerun = trial.run_trial(trial_settings, batch.trial_rng("cell", 2))
        assert {k: row[k] for k in dataclasses.asdict(rerun)} == dataclasses.asdict(rerun)

    def test_gives_each_repetition_and_label_its_own_stream(self):
        draws = [
            batch.trial_rng(label, rep).random() for label, rep in [("a", 0), ("a", 1), ("b", 0)]
        ]
        assert len(set(draws)) == 3 and batch.trial_rng("a", 0).random() == draws[0]


class TestCheckpoint:
    def test_stores_numpy_numbers_as_plain_numbers(self, tmp_path):
        stored = batch.Checkpoint(tmp_path / "exp.jsonl").add("k", {"n": np.int64(40)})
        assert stored == {"n": 40} and type(stored["n"]) is int


class TestJobKey:
    def test_ignores_the_order_of_the_settings(self):
        assert batch.job_key("ER", {"n": 40, "m": 4}, 0) == batch.job_key(
            "ER", {"m": 4, "n": 40}, 0
        )

    def test_gives_a_numpy_setting_the_key_of_its_plain_value(self):
        assert batch.job_key("ER", {"n": np.int64(40)}, 0) == batch.job_key("ER", {"n": 40}, 0)

    def test_rejects_settings_it_cannot_store(self):
        with pytest.raises(TypeError, match="cannot store"):
            batch.job_key("ER", {"rng": object()}, 0)

    def test_tells_apart_one_label_with_other_settings(self):
        trial_settings = CELLS[0][1]
        other = trial.Settings(n=40, topology_params={"pr": 0.2})
        assert batch.job_key("ER", vars(trial_settings), 0) != batch.job_key("ER", vars(other), 0)


class TestProgress:
    def test_reports_the_count_and_the_time_left(self):
        out = io.StringIO()
        bar = batch.Progress(2, stream=out)
        bar.step()
        bar.step()
        assert out.getvalue().endswith("2/2 trials, 0:00:00 elapsed, about 0:00:00 left\n")

    @pytest.fixture
    def four_trials(self, monkeypatch):
        # a clock that starts at 10 s; the last of four trials ends 3725 s (1:02:05) later
        clock = iter([10.0, 10.5, 11.0, 11.5, 3735.0])
        monkeypatch.setattr(batch, "time", SimpleNamespace(perf_counter=clock.__next__))
        out = io.StringIO()
        bar = batch.Progress(4, stream=out)
        for _ in range(4):
            bar.step()
        return out.getvalue()

    def test_updates_at_most_every_second(self, four_trials):
        # trials 1 and 3 end within a second of the start or of the last update
        assert [line.split(" ")[0] for line in four_trials.split("\r")[1:]] == ["2/4", "4/4"]

    def test_always_reports_the_last_trial(self, four_trials):
        assert four_trials.endswith("\r4/4 trials, 1:02:05 elapsed, about 0:00:00 left\n")
