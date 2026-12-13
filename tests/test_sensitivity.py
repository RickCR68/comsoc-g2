from functools import partial

import numpy as np
import pandas as pd
import pytest

from wnv.study import sensitivity

FACTORS = {"mean_degree": (4.0, 8.0), "mean_weight": (0.2, 0.8), "dummy": (0.0, 1.0)}
# Ishigami's function (a = 7, b = 0.1) on [-pi, pi]^3 plus a dummy, with its known indices (Saltelli et al. 2008)
ISHIGAMI_FACTORS = {
    **{f: (-np.pi, np.pi) for f in ["mean_degree", "mean_weight", "log10_concentration"]},
    "dummy": (0.0, 1.0),
}
ISHIGAMI_S1, ISHIGAMI_ST = [0.3139, 0.4424, 0.0, 0.0], [0.5576, 0.4424, 0.2437, 0.0]
ISHIGAMI_S13 = 0.2437  # the only interaction


def tiny(**kw):
    settings = {"n": 20, "topology": "tl_er", "weighting": "beta"}
    return sensitivity.Study(name="tiny", factors=FACTORS, settings=settings, **kw)


def record_pawn_calls(calls, problem, x, y, **kwargs):
    """A stand-in for SALib's PAWN that records the points it gets."""
    calls.append(x)
    return {stat: np.zeros(problem["num_vars"]) for stat in ("minimum", "median", "maximum")}


def ishigami_trials(cells, replicates, workers, **kwargs):
    """A stand-in for `batch.run_cells`: Ishigami's function at each cell's point, read back from its settings."""
    rows = []
    for _, trial_settings in cells:
        x1 = trial_settings.mean_out_degree
        x2 = trial_settings.weighting_params["mean"]
        x3 = np.log10(trial_settings.weighting_params["concentration"])
        y = np.sin(x1) + 7 * np.sin(x2) ** 2 + 0.1 * x3**4 * np.sin(x1)
        rows += [{"y": y}] * replicates
    return rows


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

    def test_sets_the_utility_exponent(self, point):
        assert sensitivity.set_factor(point, "utility_exponent", 3.0).utility_exponent == 3.0

    def test_sets_the_electorate_size_from_its_log_rounded(self, point):
        assert sensitivity.set_factor(point, "log10_n", 2.2279).n == 169

    def test_describes_its_factors_as_salib_does(self):
        assert tiny().problem == {
            "num_vars": 3,
            "names": ["mean_degree", "mean_weight", "dummy"],
            "bounds": [[4.0, 8.0], [0.2, 0.8], [0.0, 1.0]],
        }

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

    def test_runs_n_base_times_two_k_plus_two_points(self, study_and_result):
        _, res = study_and_result
        assert len(res.runs) == 8 * (2 * 3 + 2) * 2

    def test_repeats_each_point_once_per_replicate(self, study_and_result):
        _, res = study_and_result
        assert res.runs.groupby("point").size().eq(2).all()

    def test_numbers_the_points_and_the_runs_from_zero(self, study_and_result):
        _, res = study_and_result
        assert res.runs["point"].dtype.kind == "i"
        assert res.runs["point"].unique().tolist() == list(range(8 * (2 * 3 + 2)))
        assert res.runs.index.tolist() == list(range(len(res.runs)))

    def test_records_each_runs_factor_values_within_their_ranges(self, study_and_result):
        _, res = study_and_result
        assert (res.runs["mean_degree"] == res.runs["mean_out_degree"]).all()
        for factor, (lo, hi) in FACTORS.items():
            assert res.runs[factor].between(lo, hi).all() and res.runs[factor].nunique() > 1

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

    def test_gives_each_pairs_interaction_with_its_95_percent_interval(self, study_and_result):
        _, res = study_and_result
        assert res.interactions.columns.tolist() == [
            "output",
            "factor_a",
            "factor_b",
            "S2",
            "S2_low",
            "S2_high",
        ]
        pairs = [("mean_degree", "mean_weight"), ("mean_degree", "dummy"), ("mean_weight", "dummy")]
        for out in ["frac_strategic", "rounds"]:
            rows = res.interactions[res.interactions.output == out]
            assert list(zip(rows.factor_a, rows.factor_b, strict=True)) == pairs

    def test_gives_each_factors_pawn_index_over_its_slices(self, study_and_result):
        _, res = study_and_result
        assert res.pawn.columns.tolist() == ["output", "factor", "minimum", "median", "maximum"]
        assert len(res.pawn) == 2 * len(FACTORS)  # two outputs

    def test_computes_pawn_from_the_trials_at_the_a_and_b_points_only(self, monkeypatch):
        calls = []
        monkeypatch.setattr(sensitivity.pawn_analysis, "analyze", partial(record_pawn_calls, calls))
        res = sensitivity.run(tiny(n_base=4, replicates=2, outputs=["frac_strategic"]))
        block = 2 * len(FACTORS) + 2
        independent = res.runs[(res.runs.point % block).isin([0, block - 1])]
        assert len(calls[0]) == 2 * 4 * 2  # A and B, two replicates each
        assert np.array_equal(calls[0], independent[list(FACTORS)].to_numpy())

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
        study = tiny(n_base=4, replicates=1, outputs=["frac_strategic"])  # seed 0
        np.random.seed(1)
        one = sensitivity.run(study).indices
        np.random.seed(2)
        two = sensitivity.run(study).indices
        pd.testing.assert_frame_equal(one, two)

    def test_leaves_numpys_global_state_alone(self):
        np.random.seed(5)
        sensitivity.run(tiny(n_base=4, replicates=1, outputs=["frac_strategic"]))
        assert np.random.random() == np.random.RandomState(5).random()

    def test_runs_a_study_with_a_single_output_quietly_by_default(self, capsys):
        study = tiny(n_base=4, replicates=1, outputs=["frac_strategic"])
        assert len(sensitivity.run(study).indices) == len(FACTORS)
        assert capsys.readouterr().err == ""


class TestIshigami:
    @pytest.fixture(scope="class")
    @classmethod
    def result(cls):
        study = sensitivity.Study(
            name="ishigami", factors=ISHIGAMI_FACTORS, outputs=["y"], n_base=4096, replicates=1
        )
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(sensitivity.batch, "run_cells", ishigami_trials)
            return sensitivity.run(study)

    def test_recovers_its_first_order_and_total_indices(self, result):
        assert result.indices.S1.to_numpy() == pytest.approx(ISHIGAMI_S1, abs=0.05)
        assert result.indices.ST.to_numpy() == pytest.approx(ISHIGAMI_ST, abs=0.05)

    def test_ranks_its_factors_by_pawn_with_the_dummy_last(self, result):
        median = result.pawn.set_index("factor")["median"]
        assert median.sort_values(ascending=False).index.tolist() == [
            "mean_weight",
            "mean_degree",
            "log10_concentration",
            "dummy",
        ]
        assert median["dummy"] < 0.05

    def test_recovers_its_one_interaction_between_the_first_and_third_factor(self, result):
        s2 = result.interactions.set_index(["factor_a", "factor_b"]).S2
        assert s2["mean_degree", "log10_concentration"] == pytest.approx(ISHIGAMI_S13, abs=0.05)
        assert s2["mean_degree", "mean_weight"] == pytest.approx(0, abs=0.05)
        assert s2["mean_weight", "log10_concentration"] == pytest.approx(0, abs=0.05)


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
            "results/sa/tiny_interactions.csv",
            "results/sa/tiny_pawn.csv",
            "results/sa/tiny_timing.csv",
            "results/sa/tiny_variance_split.csv",
        ]
        printed = capsys.readouterr()
        # 4 * (2 * 2 + 2) points, 1 replicate; with two factors, A with the first from B is B with
        # the second from A, and a repeated trial runs once
        assert "24 trials, 16 run" in printed.out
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
        assert asked == [4] and (timing.trials[0], timing.ran[0], timing.workers[0]) == (24, 16, 4)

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


class TestShards:
    def test_split_the_points_between_them_without_overlap(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            sensitivity.batch, "run_cells", lambda cells, *args, **kwargs: calls.append(cells) or []
        )
        study = tiny(n_base=4, replicates=1)
        for shard in (0, 1, 2):
            sensitivity.run_shard(study, {shard}, 3)
        runs = [[settings for _, settings in cells] for cells in calls]
        assert sum(len(cells) for cells in runs) == len(study.points())
        everything = [study.settings_at(x) for x in study.points()]
        ran = [settings for cells in runs for settings in cells]
        assert sorted(map(repr, ran)) == sorted(map(repr, everything))

    def test_complete_the_full_run_from_their_checkpoints(self, tmp_path):
        study = tiny(n_base=4, replicates=1, outputs=["frac_strategic"])
        checkpoint = tmp_path / "trials.jsonl"
        sensitivity.run_shard(study, {0}, 2, checkpoint=checkpoint)
        sensitivity.run_shard(study, {1}, 2, checkpoint=checkpoint)
        lines = checkpoint.read_text().count("\n")
        sharded = sensitivity.run(study, checkpoint=checkpoint)
        assert checkpoint.read_text().count("\n") == lines  # every trial read back
        pd.testing.assert_frame_equal(sharded.indices, sensitivity.run(study).indices)

    def test_run_from_the_command_line_as_pieces_of_k(self, tmp_path):
        config = tmp_path / "tiny.toml"
        config.write_text(
            'name = "tiny"\nn_base = 4\nreplicates = 1\noutputs = ["frac_strategic"]\n'
            '[settings]\nn = 20\ntopology = "tl_er"\nweighting = "beta"\n'
            "[factors]\nmean_degree = [4, 8]\nmean_weight = [0.2, 0.8]\ndummy = [0, 1]\n"
        )
        sensitivity.main(
            [str(config), "--shard", "1,3/4", "--workers", "1", "--out", str(tmp_path)]
        )
        trials = tmp_path / "raw" / "sa" / "tiny_trials.jsonl"
        study = sensitivity.Study.from_toml(config)
        direct = tmp_path / "direct.jsonl"
        sensitivity.run_shard(study, {0, 2}, 4, checkpoint=direct)
        assert trials.read_text().count("\n") == direct.read_text().count("\n") > 0
        assert not (tmp_path / "sa" / "tiny_indices.csv").exists()
