import numpy as np
import pandas as pd
import pytest

from wnv.study import summary


class TestCvar:
    def test_averages_the_worst_five_percent_by_default(self):
        # (1 - 0.95) * 100 is 5.000000000000004 in floating point: still the worst 5
        x = np.arange(100.0)
        assert summary.cvar(x) == np.mean(x[-5:])

    def test_rounds_a_fractional_tail_up(self):
        assert summary.cvar(np.arange(10.0), 0.75) == 8.0  # 2.5 runs: the worst 3

    def test_is_the_value_itself_for_one_run(self):
        assert summary.cvar([3.0], 0.95) == 3.0


class TestSummarise:
    @pytest.fixture
    def measures(self):
        # a Condorcet winner in runs 0 and 1, a weak one in all three
        return summary.summarise(
            pd.DataFrame(
                {
                    "cw_exists": [True, True, False],
                    "weak_cw_exists": [True, True, True],
                    "final_regret": [0.0, 0.2, 0.4],
                    "final_worst_voter_regret": [0.5, 1.0, 1.0],
                    "final_is_cw": [True, False, False],
                    "final_is_weak_cw": [True, False, True],
                }
            )
        )

    def test_gives_the_expected_and_worst_regret(self, measures):
        assert measures["expected_regret"] == pytest.approx(0.2)
        assert measures["worst_regret"] == 0.4

    def test_gives_the_regrets_standard_error_and_its_mean_over_the_worst_runs(self, measures):
        assert measures["regret_se"] == pytest.approx(0.2 / np.sqrt(3))
        assert measures["regret_cvar95"] == 0.4  # three runs: the worst one

    def test_gives_the_mean_regret_of_each_runs_worst_off_voter(self, measures):
        assert measures["mean_worst_voter_regret"] == pytest.approx(2.5 / 3)

    def test_gives_the_condorcet_efficiency_over_runs_with_a_winner(self, measures):
        assert measures["condorcet_efficiency"] == 0.5
        assert measures["p_condorcet_winner"] == pytest.approx(2 / 3)

    def test_gives_the_weak_condorcet_efficiency_over_runs_with_a_weak_winner(self, measures):
        assert measures["weak_condorcet_efficiency"] == pytest.approx(2 / 3)

    def test_counts_the_runs(self, measures):
        assert measures["runs"] == 3
