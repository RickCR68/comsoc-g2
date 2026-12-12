"""Checkpointed batches must give the same trials as uninterrupted ones."""

import io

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

    @pytest.fixture(scope="class")
    @classmethod
    def rows(cls):
        return batch.run_cells(CELLS, reps=2)

    def test_gives_one_row_per_trial_with_its_label_and_settings(self, rows):
        assert len(rows) == 4 and rows[0]["label"] == "ER" and rows[0]["n"] == 40

    def test_flattens_the_outcome_measures_into_the_row(self, rows):
        assert (
            "final_regret" in rows[0]
            and "winner_measures" not in rows[0]
            and "extra" not in rows[0]
        )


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

    def test_gives_the_same_trials_with_one_worker_or_several(self, tmp_path):
        one = batch.run_cells(CELLS, reps=2, checkpoint=tmp_path / "one.jsonl")
        two = batch.run_cells(CELLS, reps=2, workers=2, checkpoint=tmp_path / "two.jsonl")
        assert one == two


class TestJobKey:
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
