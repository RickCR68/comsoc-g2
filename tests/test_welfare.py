import numpy as np
import pandas as pd
import pytest

from wnv import profiles, welfare

# Three voters, three alternatives; alternative 1 is best overall, 0 is voter 0's favourite.
U = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.5], [0.5, 1.0, 0.0]])


def test_borda_utilities():
    P = np.array([[0, 1, 2], [2, 1, 0]])
    assert welfare.borda_utilities(P).tolist() == [[1.0, 0.5, 0.0], [0.0, 0.5, 1.0]]


def test_regret_and_voter_regrets():
    assert welfare.regret(U, 1) == 0.0
    assert welfare.regret(U, 0) == pytest.approx((2.5 - 1.5) / 3)
    assert welfare.voter_regrets(U, 0).tolist() == [0.0, 1.0, 0.5]


def test_prices_follow_the_paper_for_negative_utilities():
    D = -np.array([[1.0, 4.0], [9.0, 1.0], [4.0, 0.0]])  # SW = [-14, -5]
    assert welfare.price_of_honesty(D, 0, 1) == -14 / -5  # strategy helped: above 1
    assert welfare.price_of_stability(D, 0) == -14 / -5
    assert welfare.price_of_stability(D, 1) == 1.0


def test_prices_point_the_same_way_for_positive_utilities():
    assert welfare.price_of_honesty(U, 0, 1) == 2.5 / 1.5
    assert welfare.price_of_stability(U, 0) == 2.5 / 1.5


def test_condorcet_winner_strict_and_weak():
    assert welfare.condorcet_winner(U) == 1
    cycle = welfare.borda_utilities(np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]]))
    assert welfare.condorcet_winner(cycle) == -1
    assert len(welfare.weak_condorcet_winners(cycle)) == 0
    split = welfare.borda_utilities(np.array([[0, 1, 2], [1, 0, 2]]))  # 0 and 1 tie
    assert welfare.condorcet_winner(split) == -1
    assert welfare.weak_condorcet_winners(split).tolist() == [0, 1]


def test_equal_utilities_are_no_preference():
    tied = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.5]])
    assert welfare.majority_matrix(tied)[0, 1] == 0
    assert welfare.condorcet_winner(tied) == 1


def test_compare():
    c = welfare.compare(U, 0, 1)
    assert c["cw_exists"] and c["weak_cw_exists"]
    assert not c["truthful_is_cw"] and c["final_is_cw"] and c["final_is_weak_cw"]
    assert c["final_regret"] == 0.0 and c["truthful_worst_voter_regret"] == 1.0
    assert (c["share_worse"], c["share_better"], c["max_loss"]) == (1 / 3, 2 / 3, 0.5)


def test_cvar():
    x = np.arange(100.0)
    assert welfare.cvar(x, 0.95) == np.mean(x[-5:])
    assert welfare.cvar([3.0], 0.95) == 3.0


def test_summarise():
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
    s = welfare.summarise(runs)
    assert s["expected_regret"] == pytest.approx(0.2) and s["worst_regret"] == 0.4
    assert s["condorcet_efficiency"] == 0.5 and s["p_condorcet_winner"] == pytest.approx(2 / 3)


def test_utilities_with_gamma_one_are_borda():
    prof = np.array([[2, 0, 1, 3], [0, 1, 2, 3]])
    U = welfare.utilities(profiles.rank_distances(prof), gamma=1)
    assert np.allclose(U, welfare.borda_utilities(prof))


def test_spatial_utilities_with_gamma_two_are_the_papers_up_to_an_affine_map():
    sp = profiles.tl_spatial(50, 4, np.random.default_rng(3))
    paper = -((sp.voters[:, None] - sp.candidates[None, :]) ** 2).astype(float)
    assert np.allclose(welfare.utilities(sp.distances, gamma=2), 1 + paper / sp.span**2)


def test_utilities_need_positive_gamma():
    with pytest.raises(ValueError, match="gamma"):
        welfare.utilities(np.zeros((1, 2)), gamma=0)
