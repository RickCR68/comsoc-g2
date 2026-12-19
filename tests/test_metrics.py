import numpy as np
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

    def test_averages_over_the_voters_not_the_alternatives(self):
        two_voters = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # welfare [1, 1, 0]
        assert metrics.regret(two_voters, 2) == 0.5


class TestVoterRegrets:
    def test_give_each_voters_loss(self):
        assert metrics.voter_regrets(UTILITIES, 0).tolist() == [0.0, 1.0, 0.5]

    def test_measure_each_voter_against_her_own_favourite(self):
        favourites_apart = np.array([[0.5, 0.0], [1.0, 0.25]])
        assert metrics.voter_regrets(favourites_apart, 1).tolist() == [0.5, 0.75]


# the paper's negative utilities: SW = [-14, -5]
D = -np.array([[1.0, 4.0], [9.0, 1.0], [4.0, 0.0]])


class TestWelfareRatio:
    @pytest.mark.parametrize("better, worse", [(-1.0, -2.0), (2.0, 1.0), (0.5, 0.25)])
    def test_is_how_many_times_better_the_first_is_for_either_sign(self, better, worse):
        assert metrics.welfare_ratio(better, worse) == 2.0

    @pytest.mark.parametrize(
        "better, worse",
        [(1.0, -1.0), (-1.0, 0.5), (0.0, -1.0), (-1.0, 0.0), (0.0, 1.0), (1.0, 0.0)],
    )
    def test_is_nan_when_the_signs_differ_or_one_is_zero(self, better, worse):
        assert np.isnan(metrics.welfare_ratio(better, worse))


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
    @pytest.fixture
    def measures(self):
        # truthful winner 0, final winner 1 (the Condorcet and optimal winner)
        return metrics.winner_measures(UTILITIES, 0, 1)

    def test_says_whether_a_condorcet_winner_exists(self, measures):
        assert measures.cw_exists and measures.weak_cw_exists

    def test_says_which_winner_is_the_condorcet_winner(self, measures):
        assert not measures.truthful_is_cw and measures.final_is_cw and measures.final_is_weak_cw

    def test_gives_each_winners_mean_and_worst_voter_regret(self, measures):
        assert measures.truthful_regret == pytest.approx(
            1 / 3
        )  # welfare 2.5 against 1.5, over 3 voters
        assert measures.truthful_worst_voter_regret == 1.0  # voter 1 gets 0 instead of 1
        assert measures.final_regret == 0.0
        assert measures.final_worst_voter_regret == 0.5  # voter 0 gets 0.5 instead of 1

    def test_gives_the_shares_better_and_worse_off_and_the_largest_loss(self, measures):
        assert (measures.share_worse, measures.share_better, measures.max_loss) == (
            1 / 3,
            2 / 3,
            0.5,
        )

    class TestOtherElections:
        # 0 beats both others; voter 2 likes 1 and 2 equally
        ZERO_WINS = np.array([[1.0, 0.5, 0.0], [1.0, 0.0, 0.5], [0.0, 1.0, 1.0]])

        def test_find_a_condorcet_winner_whichever_alternative_it_is(self):
            measures = metrics.winner_measures(self.ZERO_WINS, 0, 1)
            assert measures.cw_exists and measures.weak_cw_exists
            assert measures.truthful_is_cw and measures.truthful_is_weak_cw

        def test_find_no_condorcet_winner_of_either_kind_in_a_cycle(self):
            measures = metrics.winner_measures(CYCLE, 0, 1)
            assert not measures.cw_exists and not measures.weak_cw_exists

        def test_count_a_voter_who_likes_both_winners_equally_as_neither_better_nor_worse_off(self):
            measures = metrics.winner_measures(self.ZERO_WINS, 1, 2)
            assert (measures.share_worse, measures.share_better) == (1 / 3, 1 / 3)


class TestMargin:
    def test_is_the_winners_lead_over_the_runner_up(self):
        assert metrics.margin([3, 5, 1]) == 2.0


class TestSfRatio:
    @pytest.mark.parametrize(
        "scores, ratio", [([5, 2, 1], 0.5), ([5, 2, 0], 0.0), ([5, 1, 1], 1.0)]
    )
    def test_is_third_over_second(self, scores, ratio):
        assert metrics.sf_ratio(scores) == ratio

    def test_is_nan_without_a_third_or_a_supported_second(self):
        assert np.isnan(metrics.sf_ratio([5, 2]))
        assert np.isnan(metrics.sf_ratio([5, 0, 0]))


class TestEffectiveCandidates:
    def test_is_one_for_a_single_scorer_and_m_for_equal_scores(self):
        assert metrics.effective_candidates([5, 0, 0]) == 1.0
        assert metrics.effective_candidates([2, 2, 2]) == pytest.approx(3.0)


class TestCampaignMeasures:
    @pytest.fixture
    def measures(self):
        # plurality on UTILITIES: truthful 0, 0, 1 elects 0; voter 1 moves to 1, which elects 1
        return metrics.campaign_measures(
            UTILITIES,
            truthful=[0, 0, 1],
            ballots=[0, 1, 1],
            scores_truthful=[2, 1, 0],
            scores_final=[1, 2, 0],
            winner_truthful=0,
            winner_final=1,
        )

    def test_gives_the_truthful_final_and_optimal_winners(self, measures):
        assert (
            measures.winner_truthful,
            measures.winner_final,
            measures.winner_optimal,
        ) == (0, 1, 1)

    def test_tells_whether_the_campaign_changed_the_winner(self, measures):
        unchanged = metrics.campaign_measures(
            UTILITIES, [0, 0, 1], [0, 0, 1], [2, 1, 0], [2, 1, 0], winner_truthful=0, winner_final=0
        )
        assert measures.winner_changed is True and unchanged.winner_changed is False

    def test_gives_the_share_of_voters_strategic(self, measures):
        assert measures.frac_strategic == pytest.approx(1 / 3)

    def test_gives_the_prices_of_honesty_and_stability(self, measures):
        assert (measures.poh, measures.pos) == (2.5 / 1.5, 1.0)

    def test_gives_the_effective_number_of_candidates(self, measures):
        # scores 2, 1, 0 before and 1, 2, 0 after: shares 2/3 and 1/3 both times
        assert measures.effective_truthful == measures.effective_final == pytest.approx(9 / 5)

    def test_gives_the_margins_and_the_sf_ratio(self, measures):
        assert (
            measures.margin_truthful,
            measures.margin_final,
            measures.sf_ratio,
        ) == (1.0, 1.0, 0.0)
