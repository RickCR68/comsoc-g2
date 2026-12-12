import itertools
from typing import get_args

import numpy as np
import pytest

from wnv.scenario import profiles, rules
from wnv.trial import metrics

BALLOTS = np.array([[0, 1, 2], [0, 2, 1], [1, 2, 0], [2, 1, 0], [1, 2, 0]])


class TestScores:
    @pytest.mark.parametrize(
        "rule, expected",
        [("plurality", [2, 2, 1]), ("borda", [4, 6, 5]), ("veto", [2, 4, 4])],
        ids=["plurality", "borda", "veto"],
    )
    def test_of_a_positional_rule_add_up_the_points_of_each_ballot(self, rule, expected):
        assert rules.scores(BALLOTS, rule).tolist() == expected

    def test_are_plurality_scores_by_default(self):
        assert rules.scores(BALLOTS).tolist() == [2, 2, 1]

    def test_of_copeland_count_pairwise_wins(self):
        # 1 beats 0 and 2, and 2 beats 0, each 3 to 2
        assert rules.scores(BALLOTS, "copeland").tolist() == [0.0, 2.0, 1.0]


class TestWinner:
    def test_breaks_a_tie_by_the_lowest_index(self):
        assert rules.winner(BALLOTS, "plurality") == 0  # 0 and 1 tie on two votes
        assert rules.winner(BALLOTS, "plurality", rng=1) == 0  # an rng alone draws nothing

    def test_is_the_plurality_winner_by_default(self):
        assert rules.winner(BALLOTS) == 0  # Borda, veto and Copeland elect 1

    def test_breaks_a_tie_at_random_when_asked(self):
        assert {rules.winner(BALLOTS, "plurality", "random", rng=s) for s in range(30)} == {0, 1}

    def test_draws_a_random_tie_break_from_the_given_rng(self):
        for seed in range(5):
            expected = np.random.default_rng(seed).choice([0, 1])
            assert rules.winner(BALLOTS, "plurality", "random", rng=seed) == expected

    def test_rejects_a_random_tie_break_without_an_rng(self):
        with pytest.raises(ValueError, match="rng"):
            rules.winner(BALLOTS, "plurality", "random")

    def test_rejects_an_unknown_rule(self):
        with pytest.raises(ValueError, match="rule"):
            rules.winner(BALLOTS, "approval")

    @pytest.mark.parametrize("seed", range(5), ids=lambda s: f"seed {s}")
    def test_under_copeland_is_the_condorcet_winner(self, seed):
        rng = np.random.default_rng(seed)
        rankings = profiles.mallows(51, 4, rng, phi=0.6, center=[2, 0, 3, 1])
        condorcet_winner = metrics.condorcet_winner(profiles.rank_utilities(rankings))
        assert condorcet_winner >= 0 and rules.winner(rankings, "copeland") == condorcet_winner


class TestWinShares:
    TIED = np.array([[2.0, 2.0, 1.0, 0.0]])

    def test_gives_a_tie_to_the_lowest_index_under_lex(self):
        assert rules.win_shares(self.TIED, "lex").tolist() == [[1.0, 0.0, 0.0, 0.0]]

    def test_splits_a_tie_evenly_under_random(self):
        assert rules.win_shares(self.TIED, "random").tolist() == [[0.5, 0.5, 0.0, 0.0]]


class TestContributions:
    def test_of_a_positional_rule_are_the_scores_of_each_alternatives_position(self):
        assert rules.contributions(np.array([[2, 0, 1]]), "borda").tolist() == [[1, 0, 2]]


class TestCopeland:
    def test_gives_half_a_point_per_pairwise_tie(self):
        totals = rules.contributions(np.array([[0, 1, 2], [2, 1, 0]]), "copeland").sum(
            axis=0
        )  # every pair ties
        assert rules.copeland(totals).tolist() == [1.0, 1.0, 1.0]


class TestBallotClasses:
    @pytest.mark.parametrize(
        ("rule", "size"), [("plurality", 4), ("veto", 4), ("borda", 24), ("copeland", 24)]
    )
    def test_are_one_per_candidate_or_one_per_ranking(self, rule, size):
        assert rules.ballot_classes(rule, 4).size == size

    def test_count_the_ballots_of_each_class(self):
        assert rules.ballot_classes("plurality", 3).count([0, 0, 1, 2, 1]).tolist() == [2, 2, 1]

    @pytest.mark.parametrize("rule", get_args(rules.Rule))
    def test_score_one_more_ballot_of_each_class(self, rule):
        bc = rules.ballot_classes(rule, 4)
        counts = np.random.default_rng(2).integers(0, 5, size=(3, bc.size))  # three count vectors
        plus = counts[:, None, :] + np.eye(bc.size, dtype=int)  # one more ballot of class b
        assert np.array_equal(bc.scores_with_one_more(counts), bc.scores(plus))

    def test_under_plurality_are_the_candidates(self):
        bc = rules.ballot_classes("plurality", 4)
        rankings = np.array(list(itertools.permutations(range(4))))
        assert bc.of(rankings).tolist() == rankings[:, 0].tolist()
        assert np.array_equal(bc.contributions, np.eye(4))

    class TestTally:
        def test_keeps_the_totals_of_a_positional_rule_as_its_scores(self):
            totals = np.array([[3.0, 1.0, 0.0], [0.0, 2.0, 2.0]])
            assert np.array_equal(rules.ballot_classes("borda", 3).tally(totals), totals)

        def test_turns_pairwise_totals_into_copeland_scores_for_any_leading_axes(self):
            totals = rules.contributions(np.array([[0, 1, 2], [0, 2, 1]]), "copeland").sum(
                axis=0
            )  # 0 beats both
            tally = rules.ballot_classes("copeland", 3).tally(np.stack([totals, totals]))
            assert tally.tolist() == [[2.0, 0.5, 0.5]] * 2

    class TestSwaps:
        def test_under_plurality_are_the_place_of_the_top_in_her_ranking(self):
            truthful = np.array([[2, 0, 3, 1]])
            assert rules.ballot_classes("plurality", 4).swaps(truthful).tolist() == [[1, 3, 0, 2]]

        def test_under_borda_are_the_swap_distances_to_each_classs_ranking(self):
            rankings = np.array(list(itertools.permutations(range(4))))
            borda = rules.ballot_classes("borda", 4)  # one ranking per class, in this order
            assert np.array_equal(
                borda.swaps(rankings[:1]), profiles.swap_distances(rankings[:1], rankings)
            )
