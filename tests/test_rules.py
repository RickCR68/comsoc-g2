import numpy as np
import pytest

from wnv import profiles, rules, welfare

BALLOTS = np.array([[0, 1, 2], [0, 2, 1], [1, 2, 0], [2, 1, 0], [1, 2, 0]])


def test_scores():
    assert rules.scores(BALLOTS, "plurality").tolist() == [2, 2, 1]
    assert rules.scores(BALLOTS, "borda").tolist() == [4, 6, 5]
    assert rules.scores(BALLOTS, "veto").tolist() == [2, 4, 4]


def test_ties_lowest_index_or_random():
    assert rules.winner(BALLOTS, "plurality") == 0
    picks = {rules.winner(BALLOTS, "plurality", rng=s) for s in range(30)}
    assert picks == {0, 1}


def test_unknown_rule_raises():
    with pytest.raises(ValueError, match="rule"):
        rules.winner(BALLOTS, "approval")


def test_copeland_scores_count_pairwise_wins_and_half_ties():
    # 1 beats 0 and 2, and 2 beats 0, each 3 to 2
    assert rules.scores(BALLOTS, "copeland").tolist() == [0.0, 2.0, 1.0]


@pytest.mark.parametrize("seed", range(5))
def test_a_condorcet_winner_wins_under_copeland(seed):
    rng = np.random.default_rng(seed)
    P = profiles.mallows(51, 4, rng, phi=0.6, center=[2, 0, 3, 1])
    cw = welfare.condorcet_winner(welfare.borda_utilities(P))
    assert cw >= 0 and rules.winner(P, "copeland") == cw


@pytest.mark.parametrize(
    ("rule", "size"), [("plurality", 4), ("veto", 4), ("borda", 24), ("copeland", 24)]
)
def test_ballot_class_counts_for_four_alternatives(rule, size):
    assert rules.ballot_classes(rule, 4).size == size


@pytest.mark.parametrize("rule", sorted(rules.RULES))
def test_winner_from_class_counts_equals_winner_from_ballots(rule):
    P = profiles.impartial_culture(30, 4, np.random.default_rng(1))
    bc = rules.ballot_classes(rule, 4)
    counts = np.bincount(bc.of(P), minlength=bc.size)
    assert bc.winner(counts) == rules.winner(P, rule)


@pytest.mark.parametrize("rule", sorted(rules.RULES))
def test_scores_with_one_more_ballot_of_each_class(rule):
    bc = rules.ballot_classes(rule, 4)
    counts = np.random.default_rng(2).integers(0, 5, size=(3, bc.size))  # three count vectors
    plus = counts[:, None, :] + np.eye(bc.size, dtype=int)  # one more ballot of class b
    assert np.array_equal(bc.scores_with_one_more(counts), bc.scores(plus))


def test_closest_ballot_per_class_needs_fewest_swaps():
    truthful = np.array([2, 0, 3, 1])
    plur = rules.ballot_classes("plurality", 4).closest(truthful)
    # move the new top (or bottom) to the front (or end), keep the rest in truthful order
    assert {tuple(r) for r in plur} == {(2, 0, 3, 1), (0, 2, 3, 1), (3, 2, 0, 1), (1, 2, 0, 3)}
    veto = rules.ballot_classes("veto", 4).closest(truthful)
    assert {tuple(r) for r in veto} == {(0, 3, 1, 2), (2, 3, 1, 0), (2, 0, 1, 3), (2, 0, 3, 1)}
    borda = rules.ballot_classes("borda", 4)  # one ranking per class
    assert sorted(map(tuple, borda.closest(truthful))) == sorted(map(tuple, borda.rankings))


def test_plurality_classes_are_candidates():
    bc = rules.ballot_classes("plurality", 4)
    assert bc.of(bc.rankings).tolist() == bc.rankings[:, 0].tolist()
    assert np.array_equal(bc.contributions, np.eye(4))
