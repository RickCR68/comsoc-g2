from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wnv.study import sensitivity

FACTORS = {"mean_degree": (4.0, 8.0), "mean_weight": (0.2, 0.8), "dummy": (0.0, 1.0)}


def tiny(**kw):
    settings = {"n": 20, "topology": "tl_er", "weighting": "beta", "quiet_rounds": 5}
    return sensitivity.Study(name="tiny", factors=FACTORS, settings=settings, **kw)


def fail(**kwargs):
    raise RuntimeError("bootstrap failed")


def failing_sobol_indices(**kwargs):
    """A `stats.sobol_indices` whose result fails to bootstrap."""
    return SimpleNamespace(bootstrap=fail)


class TestStudy:
    ST = tiny().settings_at([6.0, 0.3, 0.5])

    def test_sets_the_field_each_factor_controls(self):
        assert self.ST.mean_out_degree == 6.0 and self.ST.weighting_params == {"mean": 0.3}

    def test_keeps_the_fixed_settings(self):
        assert self.ST.topology_params == {} and self.ST.n == 20

    def test_sets_the_beta_concentration_from_its_log(self):
        trial_settings = sensitivity.set_factor(self.ST, "log10_concentration", 1.0)
        assert trial_settings.weighting_params == {"mean": 0.3, "concentration": 10.0}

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

    def test_runs_a_study_with_a_single_output(self):
        study = tiny(n_base=4, replicates=1, outputs=["frac_strategic"])
        assert len(sensitivity.run(study).indices) == len(FACTORS)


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
        assert "16 trials" in capsys.readouterr().out  # 4 * (2 + 2) points, 1 replicate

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
