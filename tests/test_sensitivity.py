from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from wnv.study import sensitivity

FACTORS = {"mean_degree": (4.0, 8.0), "mean_weight": (0.2, 0.8), "dummy": (0.0, 1.0)}


def record_points(calls, x):
    """A model for `stats.sobol_indices` that records the points it is asked to evaluate."""
    calls.append(x.copy())  # SciPy changes its arrays in place after the call
    return x[:1]


def tiny(**kw):
    settings = {"n": 20, "topology": "tl_er", "weighting": "beta", "quiet_rounds": 5}
    return sensitivity.Study(name="tiny", factors=FACTORS, settings=settings, **kw)


def fail(**kwargs):
    raise RuntimeError("bootstrap failed")


def failing_sobol_indices(**kwargs):
    """A `stats.sobol_indices` whose result fails to bootstrap."""
    return SimpleNamespace(bootstrap=fail)


class TestStudy:
    @pytest.fixture
    def point(self):
        return tiny().settings_at([6.0, 0.3, 0.5])

    def test_sets_the_field_each_factor_controls(self, point):
        assert point.mean_out_degree == 6.0 and point.weighting_params == {"mean": 0.3}

    def test_keeps_the_fixed_settings(self, point):
        assert point.topology_params == {} and point.n == 20

    def test_sets_the_beta_concentration_from_its_log(self, point):
        trial_settings = sensitivity.set_factor(point, "log10_concentration", 2.0)
        assert trial_settings.weighting_params == {"mean": 0.3, "concentration": 100.0}

    def test_samples_a_b_and_each_factors_mix_of_them_within_the_ranges(self):
        study = tiny(n_base=8)
        points = study.sample_points()
        k, n = len(FACTORS), 8
        assert points.shape == (k, n * (k + 2))
        for row, (lo, hi) in enumerate(FACTORS.values()):
            assert ((lo <= points[row]) & (points[row] <= hi)).all()
        a, b = points[:, :n], points[:, n : 2 * n]
        ab = points[:, 2 * n :].reshape(k, n, k)  # [factor, point, block]
        for block in range(k):  # A, with this block's factor taken from B
            expected = a.copy()
            expected[block] = b[block]
            assert np.array_equal(ab[:, :, block], expected)

    def test_samples_the_points_scipy_evaluates(self):
        study = tiny(n_base=8)
        calls = []
        stats.sobol_indices(
            func=partial(record_points, calls),
            n=8,
            dists=[stats.uniform(lo, hi - lo) for lo, hi in FACTORS.values()],
            rng=np.random.default_rng(study.seed),
        )
        assert np.array_equal(np.hstack(calls), study.sample_points())  # A, B, then AB

    def test_rejects_a_point_without_one_value_per_factor(self):
        with pytest.raises(ValueError):
            tiny().settings_at([6.0, 0.3])

    def test_rejects_an_unknown_factor(self):
        with pytest.raises(ValueError, match="unknown factors"):
            sensitivity.Study(name="x", factors={"colour": (0, 1)})

    def test_loads_from_a_toml_config(self):
        study = sensitivity.Study.from_toml("configs/sa_baseline.toml")
        assert study.factors["mean_degree"] == (8.0, 28.0)
        assert study.settings_at([8, 0.5, 0.0, 0.5]).weighting == "beta"


@pytest.mark.filterwarnings("ignore")  # bootstrap intervals of the all-zero dummy
class TestRun:
    @pytest.fixture(scope="class")
    @classmethod
    def study_and_result(cls):
        study = tiny(n_base=8, replicates=2, outputs=["frac_strategic", "rounds"])
        return study, sensitivity.run(study)

    def test_runs_n_base_times_k_plus_two_points(self, study_and_result):
        _, res = study_and_result
        assert len(res.runs) == 8 * (3 + 2) * 2

    def test_repeats_each_point_once_per_replicate(self, study_and_result):
        _, res = study_and_result
        assert res.runs.groupby("point").size().eq(2).all()

    def test_numbers_the_points_and_the_runs_from_zero(self, study_and_result):
        _, res = study_and_result
        assert res.runs["point"].dtype.kind == "i"
        assert res.runs["point"].unique().tolist() == list(range(8 * (3 + 2)))
        assert res.runs.index.tolist() == list(range(len(res.runs)))

    def test_records_each_runs_factor_values(self, study_and_result):
        _, res = study_and_result
        assert (res.runs["mean_degree"] == res.runs["mean_out_degree"]).all()
        assert res.runs["dummy"].between(0, 1).all() and res.runs["dummy"].nunique() > 1

    def test_gives_each_index_with_its_95_percent_interval(self, study_and_result):
        _, res = study_and_result
        assert res.indices.columns.tolist() == [
            "output",
            "factor",
            "S1",
            "S1_low",
            "S1_high",
            "ST",
            "ST_low",
            "ST_high",
        ]
        real = res.indices[res.indices.factor != "dummy"]
        assert (real.S1_low <= real.S1_high).all() and (real.ST_low <= real.ST_high).all()

    def test_records_its_running_time_in_seconds(self, study_and_result):
        _, res = study_and_result
        assert 0 < res.seconds < 600

    def test_finds_no_effect_of_the_dummy_factor(self, study_and_result):
        _, res = study_and_result
        dummy = res.indices[res.indices.factor == "dummy"]
        assert np.allclose(dummy[["S1", "ST"]], 0, atol=1e-12)

    def test_splits_the_variance_into_shares_that_sum_to_one(self, study_and_result):
        study, res = study_and_result
        assert np.allclose(sensitivity.variance_split(res.runs, study.outputs).sum(axis=1), 1)

    def test_seeds_its_bootstrap_whatever_numpys_global_state(self):
        study = tiny(n_base=4, replicates=1, outputs=["frac_strategic"])
        np.random.seed(1)
        one = sensitivity.run(study).indices
        np.random.seed(2)
        two = sensitivity.run(study).indices
        pd.testing.assert_frame_equal(one, two)

    def test_restores_numpys_global_state_when_the_bootstrap_fails(self, monkeypatch):
        monkeypatch.setattr(sensitivity.stats, "sobol_indices", failing_sobol_indices)
        np.random.seed(5)
        with pytest.raises(RuntimeError, match="bootstrap failed"):
            sensitivity.run(tiny(n_base=4, replicates=1))
        assert np.random.random() == np.random.RandomState(5).random()  # as if never seeded

    def test_runs_a_study_with_a_single_output_quietly_by_default(self, capsys):
        study = tiny(n_base=4, replicates=1, outputs=["frac_strategic"])
        assert len(sensitivity.run(study).indices) == len(FACTORS)
        assert capsys.readouterr().err == ""


class TestVarianceSplit:
    def test_gives_the_shares_due_to_the_points_the_seeds_and_the_rest(self):
        # f = [[1, 3], [5, 7]]: variance 5; point means [2, 6] vary by 4, seed means [3, 5] by 1
        runs = pd.DataFrame({"point": [0, 0, 1, 1], "rep": [0, 1, 0, 1], "y": [1, 3, 5, 7]})
        split = sensitivity.variance_split(runs, ["y"])
        assert split.index.tolist() == ["y"] and split.columns.tolist() == [
            "parameters",
            "seeds",
            "rest",
        ]
        assert split.loc["y"].tolist() == pytest.approx([0.8, 0.2, 0.0])


RUN = sensitivity.run


def run_in_this_process(study, workers, *, asked, **kw):
    """`sensitivity.run` with one worker, noting the workers it was asked for."""
    asked.append(workers)
    return RUN(study, 1, **kw)


TINY_TOML = """
name = "tiny"
n_base = 4
replicates = 1
outputs = ["frac_strategic"]

[settings]
n = 20
weighting = "beta"
quiet_rounds = 5

[factors]
mean_degree = [4, 8]
mean_weight = [0.2, 0.8]
"""


@pytest.mark.filterwarnings("ignore")  # bootstrap intervals from 4 base points
class TestMain:
    def test_writes_the_indices_variance_split_timing_and_every_trial(self, tmp_path, capsys):
        config = tmp_path / "tiny.toml"
        config.write_text(TINY_TOML)
        sensitivity.main([str(config), "--out", str(tmp_path / "results"), "--workers", "1"])
        written = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.csv"))
        assert written == [
            "results/raw/sa/tiny_runs.csv",
            "results/sa/tiny_indices.csv",
            "results/sa/tiny_timing.csv",
            "results/sa/tiny_variance_split.csv",
        ]
        printed = capsys.readouterr()
        assert "16 trials, 16 run" in printed.out  # 4 * (2 + 2) points, 1 replicate
        assert "S1_low" in printed.out  # the indices table
        assert printed.err.count("\r16/16 trials") == 1  # one progress line for the whole study

    def test_writes_its_tables_with_named_columns_only(self, tmp_path):
        config = tmp_path / "tiny.toml"
        config.write_text(TINY_TOML)
        sensitivity.main([str(config), "--out", str(tmp_path / "results"), "--workers", "1"])
        sa, raw = tmp_path / "results" / "sa", tmp_path / "results" / "raw" / "sa"
        headers = {
            name: pd.read_csv(path).columns.tolist()
            for name, path in [
                ("indices", sa / "tiny_indices.csv"),
                ("variance_split", sa / "tiny_variance_split.csv"),
                ("timing", sa / "tiny_timing.csv"),
                ("runs", raw / "tiny_runs.csv"),
            ]
        }
        assert headers["indices"][:2] == ["output", "factor"]
        assert headers["variance_split"] == ["output", "parameters", "seeds", "rest"]
        assert headers["timing"] == ["trials", "ran", "seconds", "workers"]
        assert headers["runs"][:2] == ["label", "rep"]

    def test_writes_to_results_with_four_workers_by_default(self, tmp_path, monkeypatch):
        (tmp_path / "tiny.toml").write_text(TINY_TOML)
        monkeypatch.chdir(tmp_path)
        asked: list[int] = []
        monkeypatch.setattr(sensitivity, "run", partial(run_in_this_process, asked=asked))
        sensitivity.main(["tiny.toml"])
        timing = pd.read_csv(tmp_path / "results" / "sa" / "tiny_timing.csv")
        assert asked == [4] and (timing.trials[0], timing.ran[0], timing.workers[0]) == (16, 16, 4)

    def test_resumes_from_its_checkpoint_with_the_same_indices(self, tmp_path):
        config = tmp_path / "tiny.toml"
        config.write_text(TINY_TOML)
        args = [str(config), "--out", str(tmp_path / "results"), "--workers", "1"]
        sa = tmp_path / "results" / "sa"
        sensitivity.main(args)
        first = pd.read_csv(sa / "tiny_indices.csv")
        sensitivity.main(args)
        assert pd.read_csv(sa / "tiny_timing.csv").ran[0] == 0  # every trial read back
        pd.testing.assert_frame_equal(pd.read_csv(sa / "tiny_indices.csv"), first)
