"""Tie and near-tie probabilities of the T&L voter."""

import itertools
import math

import numpy as np
import pytest

from wnv.dynamics import ties


def brute_force(N, s):
    """Tie and near-tie probabilities by enumerating every count of N votes, with its multinomial probability."""
    m = len(s)
    tie_probs, near_tie_probs = np.zeros((m, m)), np.zeros((m, m))
    for c in itertools.product(range(N + 1), repeat=m):
        if sum(c) != N:
            continue
        c = np.array(c)
        p = math.factorial(N) / math.prod(math.factorial(k) for k in c) * np.prod(s**c)
        for i in range(m):
            for j in range(m):
                rest = np.delete(c, [i, j])
                if i != j and c[i] == c[j] and (rest < c[j]).all():
                    tie_probs[i, j] += p
                if i != j and c[i] == c[j] - 1 and (rest <= c[j] - 1).all():
                    near_tie_probs[i, j] += p
    return tie_probs, near_tie_probs


def matches_brute_force(n_others, shares):
    s = np.array(shares, float)
    expected = brute_force(n_others, s)
    return all(
        np.allclose(got, want)
        for got, want in zip(ties.tie_matrices(n_others, s), expected, strict=True)
    )


# (other voters, vote shares), one per path through `tie_matrices`
PATHS = {
    "m = 2: no other candidate": (3, [0.6, 0.4]),
    "m = 3: one other candidate": (5, [0.5, 0.3, 0.2]),
    "m = 4: two others, closed form": (5, [0.4, 0.3, 0.2, 0.1]),
    "m = 5: three others, one-step DP": (5, [0.3, 0.25, 0.2, 0.15, 0.1]),
    "m = 6: four others, three-step DP": (5, [0.25, 0.2, 0.2, 0.15, 0.1, 0.1]),
    "m = 5, 7 voters: DP with a cap of two": (7, [0.3, 0.25, 0.2, 0.15, 0.1]),
}

# 0 to 3 other voters; m = 2 with none is left out: the brute force counts a 0-0 tie, the code does not
FEW_VOTERS = {
    f"m = {len(shares)}, {n} other voter{'' if n == 1 else 's'}": (n, shares)
    for shares in ([0.6, 0.4], [0.5, 0.3, 0.2], [0.3, 0.25, 0.2, 0.15, 0.1])
    for n in range(4)
    if (len(shares), n) != (2, 0)
}


class TestTieMatrices:
    @pytest.mark.parametrize("n_others, shares", PATHS.values(), ids=PATHS.keys())
    def test_of_two_leaders_match_brute_force(self, n_others, shares):
        s = np.array(shares)
        tie_probs, _ = ties.tie_matrices(n_others, s)
        assert np.allclose(tie_probs, brute_force(n_others, s)[0])

    @pytest.mark.parametrize("n_others, shares", PATHS.values(), ids=PATHS.keys())
    def test_one_vote_behind_the_leader_match_brute_force(self, n_others, shares):
        s = np.array(shares)
        _, near_tie_probs = ties.tie_matrices(n_others, s)
        assert np.allclose(near_tie_probs, brute_force(n_others, s)[1])

    @pytest.mark.parametrize("n_others, shares", FEW_VOTERS.values(), ids=FEW_VOTERS.keys())
    def test_with_few_other_voters_match_brute_force(self, n_others, shares):
        assert matches_brute_force(n_others, shares)

    @pytest.mark.parametrize(
        "n_others, shares",
        [
            (1, [1, 0, 0]),
            (5, [0.5, 0, 0.5]),
            (4, [0, 0, 0.6, 0.4]),
            (1, [0.4, 0, 0.2, 0.2, 0.2]),
            (4, [0.5, 0.5, 0, 0, 0]),
            (5, np.array([4, 1, 0, 2, 2]) / 9),
            (4, np.array([0, 1, 0, 4, 4]) / 9),
            (2, np.array([5, 0, 0, 0, 3]) / 8),
        ],
        ids=[
            "m = 3, one voter",
            "m = 3",
            "m = 4",
            "m = 5, one voter",
            "m = 5, others at zero",
            "m = 5, one other at zero",
            "m = 5, a leader and an other at zero",
            "m = 5, three others at zero",
        ],
    )
    def test_with_shares_of_zero_match_brute_force(self, n_others, shares):
        assert matches_brute_force(n_others, shares)


class TestPollTies:
    def test_are_cached(self):
        tie_probs, _ = ties.poll_ties(59, (3, 1, 0, 2))
        assert ties.poll_ties(59, (3, 1, 0, 2))[0] is tie_probs

    def test_are_those_of_the_polls_smoothed_shares(self):
        tie_probs, near_tie_probs = ties.poll_ties(59, (3, 1, 0, 2))
        s = np.array([3, 1, 0, 2]) + 1.0
        expected_tie_probs, expected_near_tie_probs = ties.tie_matrices(59, s / s.sum())
        assert np.array_equal(tie_probs, expected_tie_probs) and np.array_equal(
            near_tie_probs, expected_near_tie_probs
        )
