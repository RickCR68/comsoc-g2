"""Tie and near-tie probabilities of the T&L voter."""

import itertools

import numpy as np
import pytest
from scipy.stats import binom

from wnv import ties


def brute_force(N, s):
    """Tie and near-tie probabilities by enumerating every way N voters can vote."""
    m = len(s)
    T, P = np.zeros((m, m)), np.zeros((m, m))
    for votes in itertools.product(range(m), repeat=N):
        c = np.bincount(votes, minlength=m)
        p = np.prod(s[list(votes)])
        for i in range(m):
            for j in range(m):
                rest = np.delete(c, [i, j])
                if i != j and c[i] == c[j] and (rest < c[j]).all():
                    T[i, j] += p
                if i != j and c[i] == c[j] - 1 and (rest <= c[j] - 1).all():
                    P[i, j] += p
    return T, P


# m = 3, 4, 5: one other candidate, two (closed form) and three (the general case)
SHARES = {3: [0.5, 0.3, 0.2], 4: [0.4, 0.3, 0.2, 0.1], 5: [0.3, 0.25, 0.2, 0.15, 0.1]}


class TestTies:
    @pytest.mark.parametrize("m", sorted(SHARES), ids=lambda m: f"m = {m}")
    def test_of_two_leaders_match_brute_force(self, m):
        s = np.array(SHARES[m])
        T, _ = ties.tie_matrices(5, s)
        assert np.allclose(T, brute_force(5, s)[0])

    @pytest.mark.parametrize("m", sorted(SHARES), ids=lambda m: f"m = {m}")
    def test_one_vote_behind_the_leader_match_brute_force(self, m):
        s = np.array(SHARES[m])
        _, P = ties.tie_matrices(5, s)
        assert np.allclose(P, brute_force(5, s)[1])

    def test_use_a_binomial_cdf_that_matches_scipy_at_the_edges(self):
        n = np.arange(0, 40)
        for p in [0.0, 0.3, 1.0]:
            for k in [np.full_like(n, -1), n // 2, n, n + 2]:
                assert np.allclose(ties._binom_cdf(k, n, p), binom.cdf(k, n, p), rtol=0, atol=1e-13)

    def test_of_a_poll_are_cached(self):
        T, _ = ties.poll_ties(59, (3, 1, 0, 2))
        assert ties.poll_ties(59, (3, 1, 0, 2))[0] is T

    def test_of_a_poll_are_those_of_its_smoothed_shares(self):
        T, P = ties.poll_ties(59, (3, 1, 0, 2))
        s = np.array([3, 1, 0, 2]) + 1.0
        T0, P0 = ties.tie_matrices(59, s / s.sum())
        assert np.array_equal(T, T0) and np.array_equal(P, P0)
