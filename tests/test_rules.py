import numpy as np
import pytest

from wnv import metrics, profiles, rules

BALLOTS = np.array([[0, 1, 2], [0, 2, 1], [1, 2, 0], [2, 1, 0], [1, 2, 0]])


class TestScores:
    @pytest.mark.parametrize(
        "rule, expected",
        [("plurality", [2, 2, 1]), ("borda", [4, 6, 5]), ("veto", [2, 4, 4])],
        ids=["plurality", "borda", "veto"],
    )
    def test_of_a_positional_rule(self, rule, expected):
        assert rules.scores(BALLOTS, rule).tolist() == expected

    def test_of_copeland_count_pairwise_wins_and_half_ties(self):
        # 1 beats 0 and 2, and 2 beats 0, each 3 to 2
        assert rules.scores(BALLOTS, "copeland").tolist() == [0.0, 2.0, 1.0]


class TestWinner:
    def test_breaks_a_tie_by_the_lowest_index(self):
        assert rules.winner(BALLOTS, "plurality") == 0  # 0 and 1 tie on two votes

    def test_breaks_a_tie_at_random_with_an_rng(self):
        assert {rules.winner(BALLOTS, "plurality", rng=s) for s in range(30)} == {0, 1}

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

    class TestClosest:
        # truthful 2 > 0 > 3 > 1; move the new top (or bottom) to the front (or end), keep the
        # rest in truthful order
        TRUTHFUL = np.array([2, 0, 3, 1])

        def test_under_plurality_moves_one_candidate_to_the_top(self):
            closest = rules.ballot_classes("plurality", 4).closest(self.TRUTHFUL)
            assert {tuple(r) for r in closest} == {
                (2, 0, 3, 1),
                (0, 2, 3, 1),
                (3, 2, 0, 1),
                (1, 2, 0, 3),
            }

        def test_under_veto_moves_one_candidate_to_the_bottom(self):
            closest = rules.ballot_classes("veto", 4).closest(self.TRUTHFUL)
            assert {tuple(r) for r in closest} == {
                (0, 3, 1, 2),
                (2, 3, 1, 0),
                (2, 0, 1, 3),
                (2, 0, 3, 1),
            }

        def test_under_borda_is_each_classs_own_ranking(self):
            borda = rules.ballot_classes("borda", 4)  # one ranking per class
            assert sorted(map(tuple, borda.closest(self.TRUTHFUL))) == sorted(
                map(tuple, borda.rankings)
            )

    def test_under_plurality_are_the_candidates(self):
        bc = rules.ballot_classes("plurality", 4)
        assert bc.of(bc.rankings).tolist() == bc.rankings[:, 0].tolist()
        assert np.array_equal(bc.contributions, np.eye(4))
