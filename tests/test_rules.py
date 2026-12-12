import numpy as np
import pytest

from wnv import metrics, profiles, rules

BALLOTS = np.array([[0, 1, 2], [0, 2, 1], [1, 2, 0], [2, 1, 0], [1, 2, 0]])


class TestScores:
    def test_of_plurality_borda_and_veto(self):
        assert rules.scores(BALLOTS, "plurality").tolist() == [2, 2, 1]
        assert rules.scores(BALLOTS, "borda").tolist() == [4, 6, 5]
        assert rules.scores(BALLOTS, "veto").tolist() == [2, 4, 4]

    def test_of_copeland_count_pairwise_wins_and_half_ties(self):
        # 1 beats 0 and 2, and 2 beats 0, each 3 to 2
        assert rules.scores(BALLOTS, "copeland").tolist() == [0.0, 2.0, 1.0]


class TestWinner:
    def test_breaks_ties_by_lowest_index_or_at_random(self):
        assert rules.winner(BALLOTS, "plurality") == 0
        picks = {rules.winner(BALLOTS, "plurality", rng=s) for s in range(30)}
        assert picks == {0, 1}

    def test_rejects_an_unknown_rule(self):
        with pytest.raises(ValueError, match="rule"):
            rules.winner(BALLOTS, "approval")

    @pytest.mark.parametrize("seed", range(5), ids=lambda s: f"seed {s}")
    def test_under_copeland_is_the_condorcet_winner(self, seed):
        rng = np.random.default_rng(seed)
        P = profiles.mallows(51, 4, rng, phi=0.6, center=[2, 0, 3, 1])
        cw = metrics.condorcet_winner(profiles.borda_utilities(P))
        assert cw >= 0 and rules.winner(P, "copeland") == cw


class TestBallotClasses:
    @pytest.mark.parametrize(
        ("rule", "size"), [("plurality", 4), ("veto", 4), ("borda", 24), ("copeland", 24)]
    )
    def test_count_for_four_alternatives(self, rule, size):
        assert rules.ballot_classes(rule, 4).size == size

    @pytest.mark.parametrize("rule", sorted(rules.RULES))
    def test_give_the_same_winner_as_the_ballots(self, rule):
        P = profiles.impartial_culture(30, 4, np.random.default_rng(1))
        bc = rules.ballot_classes(rule, 4)
        counts = np.bincount(bc.of(P), minlength=bc.size)
        assert bc.winner(counts) == rules.winner(P, rule)

    @pytest.mark.parametrize("rule", sorted(rules.RULES))
    def test_score_one_more_ballot_of_each_class(self, rule):
        bc = rules.ballot_classes(rule, 4)
        counts = np.random.default_rng(2).integers(0, 5, size=(3, bc.size))  # three count vectors
        plus = counts[:, None, :] + np.eye(bc.size, dtype=int)  # one more ballot of class b
        assert np.array_equal(bc.scores_with_one_more(counts), bc.scores(plus))

    def test_keep_the_closest_ranking_with_the_fewest_swaps(self):
        truthful = np.array([2, 0, 3, 1])
        plur = rules.ballot_classes("plurality", 4).closest(truthful)
        # move the new top (or bottom) to the front (or end), keep the rest in truthful order
        assert {tuple(r) for r in plur} == {(2, 0, 3, 1), (0, 2, 3, 1), (3, 2, 0, 1), (1, 2, 0, 3)}
        veto = rules.ballot_classes("veto", 4).closest(truthful)
        assert {tuple(r) for r in veto} == {(0, 3, 1, 2), (2, 3, 1, 0), (2, 0, 1, 3), (2, 0, 3, 1)}
        borda = rules.ballot_classes("borda", 4)  # one ranking per class
        assert sorted(map(tuple, borda.closest(truthful))) == sorted(map(tuple, borda.rankings))

    def test_under_plurality_are_the_candidates(self):
        bc = rules.ballot_classes("plurality", 4)
        assert bc.of(bc.rankings).tolist() == bc.rankings[:, 0].tolist()
        assert np.array_equal(bc.contributions, np.eye(4))
