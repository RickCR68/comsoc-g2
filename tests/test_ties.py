"""Tie and near-tie probabilities of the T&L voter."""

import itertools

import numpy as np
from scipy.stats import binom

from wnv import ties


class TestTies:
    def test_match_brute_force_enumeration(self):
        """Exact tie probabilities vs enumerating all outcomes of N = 6 voters, m = 3."""
        s = np.array([0.5, 0.3, 0.2])
        N, m = 6, 3
        T_bf = np.zeros((m, m))
        for votes in itertools.product(range(m), repeat=N):
            c = np.bincount(votes, minlength=m)
            p = np.prod(s[list(votes)])
            top = np.flatnonzero(c == c.max())
            if len(top) == 2:
                T_bf[top[0], top[1]] += p
                T_bf[top[1], top[0]] += p
        T, _ = ties.tie_matrices(N, s)
        assert np.allclose(T, T_bf)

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
