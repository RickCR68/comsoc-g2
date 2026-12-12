"""Tie and near-tie probabilities of the T&L voter."""

import itertools

import numpy as np
import pytest

from wnv.dynamics import ties


def brute_force(N, s):
    """Tie and near-tie probabilities by enumerating every way N voters can vote."""
    m = len(s)
    tie_probs, near_tie_probs = np.zeros((m, m)), np.zeros((m, m))
    for votes in itertools.product(range(m), repeat=N):
        c = np.bincount(votes, minlength=m)
        p = np.prod(s[list(votes)])
        for i in range(m):
            for j in range(m):
                rest = np.delete(c, [i, j])
                if i != j and c[i] == c[j] and (rest < c[j]).all():
                    tie_probs[i, j] += p
                if i != j and c[i] == c[j] - 1 and (rest <= c[j] - 1).all():
                    near_tie_probs[i, j] += p
    return tie_probs, near_tie_probs


# m = 3, 4, 5: one other candidate, two (closed form) and three (the general case)
SHARES = {3: [0.5, 0.3, 0.2], 4: [0.4, 0.3, 0.2, 0.1], 5: [0.3, 0.25, 0.2, 0.15, 0.1]}


class TestTies:
    @pytest.mark.parametrize("m", sorted(SHARES), ids=[f"m = {m}" for m in sorted(SHARES)])
    def test_of_two_leaders_match_brute_force(self, m):
        s = np.array(SHARES[m])
        tie_probs, _ = ties.tie_matrices(5, s)
        assert np.allclose(tie_probs, brute_force(5, s)[0])

    @pytest.mark.parametrize("m", sorted(SHARES), ids=[f"m = {m}" for m in sorted(SHARES)])
    def test_one_vote_behind_the_leader_match_brute_force(self, m):
        s = np.array(SHARES[m])
        _, near_tie_probs = ties.tie_matrices(5, s)
        assert np.allclose(near_tie_probs, brute_force(5, s)[1])

    @pytest.mark.parametrize(
        "n_others, shares",
        [
            (1, [1, 0, 0]),
            (5, [0.5, 0, 0.5]),
            (4, [0, 0, 0.6, 0.4]),
            (1, [0.4, 0, 0.2, 0.2, 0.2]),
            (4, [0.5, 0.5, 0, 0, 0]),
        ],
        ids=["m = 3, one voter", "m = 3", "m = 4", "m = 5, one voter", "m = 5, others at zero"],
    )
    def test_with_shares_of_zero_match_brute_force(self, n_others, shares):
        s = np.array(shares, float)
        expected = brute_force(n_others, s)
        assert all(
            np.allclose(got, want)
            for got, want in zip(ties.tie_matrices(n_others, s), expected, strict=True)
        )

    def test_of_a_poll_are_cached(self):
        tie_probs, _ = ties.poll_ties(59, (3, 1, 0, 2))
        assert ties.poll_ties(59, (3, 1, 0, 2))[0] is tie_probs

    def test_of_a_poll_are_those_of_its_smoothed_shares(self):
        tie_probs, near_tie_probs = ties.poll_ties(59, (3, 1, 0, 2))
        s = np.array([3, 1, 0, 2]) + 1.0
        expected_tie_probs, expected_near_tie_probs = ties.tie_matrices(59, s / s.sum())
        assert np.array_equal(tie_probs, expected_tie_probs) and np.array_equal(
            near_tie_probs, expected_near_tie_probs
        )
