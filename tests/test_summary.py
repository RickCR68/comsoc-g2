import numpy as np
import pandas as pd
import pytest

from wnv.study import summary


class TestCvar:
    def test_averages_the_worst_tail(self):
        x = np.arange(100.0)
        assert summary.cvar(x, 0.95) == np.mean(x[-5:])

    def test_is_the_value_itself_for_one_run(self):
        assert summary.cvar([3.0], 0.95) == 3.0


class TestSummarise:
    S = summary.summarise(
        pd.DataFrame(
            {
                "cw_exists": [True, True, False],
                "weak_cw_exists": [True, True, False],
                "final_regret": [0.0, 0.2, 0.4],
                "final_worst_voter_regret": [0.5, 1.0, 1.0],
                "final_is_cw": [True, False, False],
                "final_is_weak_cw": [True, False, False],
            }
        )
    )

    def test_gives_the_expected_and_worst_regret(self):
        assert self.S["expected_regret"] == pytest.approx(0.2) and self.S["worst_regret"] == 0.4

    def test_gives_the_condorcet_efficiency_over_runs_with_a_winner(self):
        assert self.S["condorcet_efficiency"] == 0.5
        assert self.S["p_condorcet_winner"] == pytest.approx(2 / 3)
