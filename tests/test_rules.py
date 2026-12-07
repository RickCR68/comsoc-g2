import numpy as np
import pytest

from wnv import rules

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
