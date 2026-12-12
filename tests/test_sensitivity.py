from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wnv import sensitivity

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
    def test_sets_the_settings_each_factor_controls(self):
        st = tiny().settings_at([6.0, 0.3, 0.5])
        assert st.mean_out_degree == 6.0 and st.weighting_params == {"mean": 0.3}
        assert st.topology_params == {} and st.n == 20
        c = sensitivity.FACTORS["log10_concentration"](st, 1.0)
        assert c.weighting_params == {"mean": 0.3, "concentration": 10.0}

    def test_rejects_an_unknown_factor(self):
        with pytest.raises(ValueError, match="unknown factors"):
            sensitivity.Study(name="x", factors={"colour": (0, 1)})

    def test_loads_from_a_toml_config(self):
        study = sensitivity.Study.from_toml("configs/sa_baseline.toml")
        assert study.factors["mean_degree"] == (8.0, 28.0)
        assert study.settings_at([8, 0.5, 0.0, 0.5]).weighting == "beta"


class TestRun:
    @pytest.mark.filterwarnings("ignore")  # bootstrap intervals of the all-zero dummy
    def test_runs_a_small_study_where_the_dummy_has_no_effect(self):
        study = tiny(n_base=8, replicates=2, outputs=["frac_strategic", "rounds"])
        res = sensitivity.run(study)
        assert len(res.runs) == 8 * (3 + 2) * 2
        assert res.runs.groupby("point").size().eq(2).all()
        dummy = res.indices[res.indices.factor == "dummy"]
        assert np.allclose(dummy[["S1", "ST"]], 0, atol=1e-12)
        split = sensitivity.variance_split(res.runs, study.outputs)
        assert np.allclose(split.sum(axis=1), 1)

    @pytest.mark.filterwarnings("ignore")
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

    @pytest.mark.filterwarnings("ignore")
    def test_runs_a_study_with_a_single_output(self):
        study = tiny(n_base=4, replicates=1, outputs=["frac_strategic"])
        assert len(sensitivity.run(study).indices) == len(FACTORS)
