import numpy as np
import pandas as pd
import pytest

from wnv.scenario import profiles
from wnv.trial import metrics

# Three voters, three alternatives; alternative 1 is best overall, 0 is voter 0's favourite.
UTILITIES = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.5], [0.5, 1.0, 0.0]])


class TestRegret:
    def test_is_zero_for_the_optimal_winner(self):
        assert metrics.regret(UTILITIES, 1) == 0.0

    def test_is_the_average_voters_loss(self):
        assert metrics.regret(UTILITIES, 0) == pytest.approx((2.5 - 1.5) / 3)


class TestVoterRegrets:
    def test_give_each_voters_loss(self):
        assert metrics.voter_regrets(UTILITIES, 0).tolist() == [0.0, 1.0, 0.5]


# the paper's negative utilities: SW = [-14, -5]
D = -np.array([[1.0, 4.0], [9.0, 1.0], [4.0, 0.0]])


class TestWelfareRatio:
    def test_is_how_many_times_better_the_first_is_for_either_sign(self):
        assert metrics.welfare_ratio(-1.0, -2.0) == 2.0
        assert metrics.welfare_ratio(2.0, 1.0) == 2.0

    def test_is_nan_when_the_signs_differ_or_one_is_zero(self):
        assert np.isnan(metrics.welfare_ratio(1.0, -1.0))
        assert np.isnan(metrics.welfare_ratio(0.0, -1.0))


class TestPriceOfHonesty:
    def test_is_above_one_when_strategy_helped_with_the_papers_utilities(self):
        assert metrics.price_of_honesty(D, 0, 1) == -14 / -5

    def test_reads_the_same_way_with_positive_utilities(self):
        assert metrics.price_of_honesty(UTILITIES, 0, 1) == 2.5 / 1.5


class TestPriceOfStability:
    def test_is_one_for_the_optimal_winner(self):
        assert metrics.price_of_stability(D, 1) == 1.0

    def test_is_above_one_for_a_worse_winner_with_the_papers_utilities(self):
        assert metrics.price_of_stability(D, 0) == -14 / -5

    def test_reads_the_same_way_with_positive_utilities(self):
        assert metrics.price_of_stability(UTILITIES, 0) == 2.5 / 1.5


CYCLE = profiles.rank_utilities(np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]]))
SPLIT = profiles.rank_utilities(np.array([[0, 1, 2], [1, 0, 2]]))  # 0 and 1 tie


class TestCondorcetWinner:
    def test_beats_every_other_alternative(self):
        assert metrics.condorcet_winner(UTILITIES) == 1

    def test_does_not_exist_in_a_cycle(self):
        assert metrics.condorcet_winner(CYCLE) == -1

    def test_does_not_exist_when_two_alternatives_tie(self):
        assert metrics.condorcet_winner(SPLIT) == -1


class TestWeakCondorcetWinners:
    def test_are_none_in_a_cycle(self):
        assert len(metrics.weak_condorcet_winners(CYCLE)) == 0

    def test_include_every_alternative_in_a_top_tie(self):
        assert metrics.weak_condorcet_winners(SPLIT).tolist() == [0, 1]


class TestMajorityMatrix:
    def test_counts_equal_utilities_as_no_preference(self):
        tied = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.5]])
        assert metrics.majority_matrix(tied)[0, 1] == 0
        assert metrics.condorcet_winner(tied) == 1


class TestWinnerMeasures:
    # truthful winner 0, final winner 1 (the Condorcet and optimal winner)
    C = metrics.winner_measures(UTILITIES, 0, 1)

    def test_says_whether_a_condorcet_winner_exists(self):
        assert self.C["cw_exists"] and self.C["weak_cw_exists"]

    def test_says_which_winner_is_the_condorcet_winner(self):
        assert not self.C["truthful_is_cw"] and self.C["final_is_cw"] and self.C["final_is_weak_cw"]

    def test_gives_each_winners_regret(self):
        assert self.C["final_regret"] == 0.0 and self.C["truthful_worst_voter_regret"] == 1.0

    def test_gives_the_shares_better_and_worse_off_and_the_largest_loss(self):
        assert (self.C["share_worse"], self.C["share_better"], self.C["max_loss"]) == (
            1 / 3,
            2 / 3,
            0.5,
        )


class TestMargin:
    def test_is_the_winners_lead_over_the_runner_up(self):
        assert metrics.margin([3, 5, 1]) == 2.0


class TestSfRatio:
    def test_is_third_over_second(self):
        assert metrics.sf_ratio([5, 2, 1]) == 0.5

    def test_is_nan_without_a_third_or_a_supported_second(self):
        assert np.isnan(metrics.sf_ratio([5, 2]))
        assert np.isnan(metrics.sf_ratio([5, 0, 0]))


class TestEffectiveCandidates:
    def test_is_one_for_a_single_scorer_and_m_for_equal_scores(self):
        assert metrics.effective_candidates([5, 0, 0]) == 1.0
        assert metrics.effective_candidates([2, 2, 2]) == pytest.approx(3.0)


class TestCampaignMeasures:
    # plurality on UTILITIES: truthful 0, 0, 1 elects 0; voter 1 moves to 1, which elects 1
    MEASURES = metrics.campaign_measures(
        UTILITIES,
        truthful=[0, 0, 1],
        ballots=[0, 1, 1],
        scores_truthful=[2, 1, 0],
        scores_final=[1, 2, 0],
        winner_truthful=0,
        winner_final=1,
    )

    def test_gives_the_truthful_final_and_optimal_winners(self):
        assert (
            self.MEASURES.winner_truthful,
            self.MEASURES.winner_final,
            self.MEASURES.winner_optimal,
        ) == (0, 1, 1)

    def test_gives_the_share_of_voters_strategic(self):
        assert self.MEASURES.frac_strategic == pytest.approx(1 / 3)

    def test_gives_the_prices_of_honesty_and_stability(self):
        assert (self.MEASURES.poh, self.MEASURES.pos) == (2.5 / 1.5, 1.0)

    def test_gives_the_effective_number_of_candidates(self):
        # scores 2, 1, 0 before and 1, 2, 0 after: shares 2/3 and 1/3 both times
        assert (
            self.MEASURES.effective_truthful
            == self.MEASURES.effective_final
            == pytest.approx(9 / 5)
        )

    def test_gives_the_margins_and_the_sf_ratio(self):
        assert (
            self.MEASURES.margin_truthful,
            self.MEASURES.margin_final,
            self.MEASURES.sf_ratio,
        ) == (1.0, 1.0, 0.0)


class TestCvar:
    def test_averages_the_worst_tail(self):
        x = np.arange(100.0)
        assert metrics.cvar(x, 0.95) == np.mean(x[-5:])

    def test_is_the_value_itself_for_one_run(self):
        assert metrics.cvar([3.0], 0.95) == 3.0


class TestSummarise:
    S = metrics.summarise(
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
