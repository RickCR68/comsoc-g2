import numpy as np
import pandas as pd
import pytest

from wnv import metrics, profiles

# Three voters, three alternatives; alternative 1 is best overall, 0 is voter 0's favourite.
U = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.5], [0.5, 1.0, 0.0]])


class TestBordaUtilities:
    def test_give_one_to_the_top_and_zero_to_the_bottom(self):
        P = np.array([[0, 1, 2], [2, 1, 0]])
        assert metrics.borda_utilities(P).tolist() == [[1.0, 0.5, 0.0], [0.0, 0.5, 1.0]]


class TestRegret:
    def test_of_the_average_voter_and_of_each_voter(self):
        assert metrics.regret(U, 1) == 0.0
        assert metrics.regret(U, 0) == pytest.approx((2.5 - 1.5) / 3)
        assert metrics.voter_regrets(U, 0).tolist() == [0.0, 1.0, 0.5]


class TestPrices:
    def test_follow_the_paper_for_negative_utilities(self):
        D = -np.array([[1.0, 4.0], [9.0, 1.0], [4.0, 0.0]])  # SW = [-14, -5]
        assert metrics.price_of_honesty(D, 0, 1) == -14 / -5  # strategy helped: above 1
        assert metrics.price_of_stability(D, 0) == -14 / -5
        assert metrics.price_of_stability(D, 1) == 1.0

    def test_point_the_same_way_for_positive_utilities(self):
        assert metrics.price_of_honesty(U, 0, 1) == 2.5 / 1.5
        assert metrics.price_of_stability(U, 0) == 2.5 / 1.5


class TestCondorcet:
    def test_finds_strict_and_weak_winners(self):
        assert metrics.condorcet_winner(U) == 1
        cycle = metrics.borda_utilities(np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]]))
        assert metrics.condorcet_winner(cycle) == -1
        assert len(metrics.weak_condorcet_winners(cycle)) == 0
        split = metrics.borda_utilities(np.array([[0, 1, 2], [1, 0, 2]]))  # 0 and 1 tie
        assert metrics.condorcet_winner(split) == -1
        assert metrics.weak_condorcet_winners(split).tolist() == [0, 1]

    def test_treats_equal_utilities_as_no_preference(self):
        tied = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.5]])
        assert metrics.majority_matrix(tied)[0, 1] == 0
        assert metrics.condorcet_winner(tied) == 1


class TestCompare:
    def test_reports_the_truthful_against_the_final_winner(self):
        c = metrics.compare(U, 0, 1)
        assert c["cw_exists"] and c["weak_cw_exists"]
        assert not c["truthful_is_cw"] and c["final_is_cw"] and c["final_is_weak_cw"]
        assert c["final_regret"] == 0.0 and c["truthful_worst_voter_regret"] == 1.0
        assert (c["share_worse"], c["share_better"], c["max_loss"]) == (1 / 3, 2 / 3, 0.5)


class TestCvar:
    def test_averages_the_worst_tail(self):
        x = np.arange(100.0)
        assert metrics.cvar(x, 0.95) == np.mean(x[-5:])
        assert metrics.cvar([3.0], 0.95) == 3.0


class TestSummarise:
    def test_gives_regret_and_condorcet_efficiency_over_runs(self):
        runs = pd.DataFrame(
            {
                "cw_exists": [True, True, False],
                "weak_cw_exists": [True, True, False],
                "final_regret": [0.0, 0.2, 0.4],
                "final_worst_voter_regret": [0.5, 1.0, 1.0],
                "final_is_cw": [True, False, False],
                "final_is_weak_cw": [True, False, False],
            }
        )
        s = metrics.summarise(runs)
        assert s["expected_regret"] == pytest.approx(0.2) and s["worst_regret"] == 0.4
        assert s["condorcet_efficiency"] == 0.5 and s["p_condorcet_winner"] == pytest.approx(2 / 3)


class TestUtilities:
    def test_with_gamma_one_are_borda(self):
        prof = np.array([[2, 0, 1, 3], [0, 1, 2, 3]])
        U = metrics.utilities(profiles.rank_distances(prof), gamma=1)
        assert np.allclose(U, metrics.borda_utilities(prof))

    def test_with_gamma_two_are_the_papers_up_to_an_affine_map(self):
        sp = profiles.tl_spatial(50, 4, np.random.default_rng(3))
        paper = -((sp.voters[:, None] - sp.candidates[None, :]) ** 2).astype(float)
        assert np.allclose(metrics.utilities(sp.distances, gamma=2), 1 + paper / sp.span**2)

    def test_need_a_positive_gamma(self):
        with pytest.raises(ValueError, match="gamma"):
            metrics.utilities(np.zeros((1, 2)), gamma=0)
