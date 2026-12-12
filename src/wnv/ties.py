"""Exact tie and near-tie probabilities for the Myerson-Weber voter (Myerson & Weber 1993).

Source:
    - ported from Tsang's D code (statistics.d, tierange.d) via the team's verified Python port.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import numpy.typing as npt
from scipy.special import bdtr, gammaln


def _p_all_at_most(r: int, cap: int, q: np.ndarray) -> float:
    """P(each count of a multinomial(r, q) is <= cap), q summing to 1 (small DP).

    - the caller ensures `0 <= r <= len(q) * cap`.
    """
    L = len(q)
    f = np.zeros(r + 1)
    f[r] = 1.0
    tail = float(np.sum(q))
    for t in range(L - 1):
        p = q[t] / tail if tail > 0 else 0.0
        g = np.zeros(r + 1)
        for v in np.nonzero(f)[0]:
            b = np.arange(0, min(cap, int(v)) + 1)
            with np.errstate(divide="ignore"):
                lp = (
                    gammaln(v + 1)
                    - gammaln(b + 1)
                    - gammaln(v - b + 1)
                    + b * np.log(p if p > 0 else 1e-300)
                    + (v - b) * np.log(1 - p if p < 1 else 1e-300)
                )
            if p == 0:
                lp = np.where(b == 0, 0.0, -np.inf)
            if p == 1:
                lp = np.where(b == v, 0.0, -np.inf)
            g[v - b] += f[v] * np.exp(lp)
        f = g
        tail -= q[t]
    return float(f[: cap + 1].sum())


def _pair_sum(n_others: int, vote_shares: np.ndarray, i: int, j: int, gap: int) -> float:
    """Sum over the leader's count k of P(i has k - gap, j has k, others below the cap)."""
    others = [z for z in range(len(vote_shares)) if z not in (i, j)]
    L = len(others)
    rest = float(vote_shares[others].sum())
    if L > 2:  # general case: DP for the others
        q = vote_shares[others] / rest if rest > 0 else vote_shares[others]
        total = 0.0
        for k in range(1, n_others + 1):
            a, r = k - gap, n_others - 2 * k + gap
            if r < 0 or a < 0:
                break
            if r > L * (k - 1):
                continue
            with np.errstate(divide="ignore"):
                lp = (
                    gammaln(n_others + 1)
                    - gammaln(a + 1)
                    - gammaln(k + 1)
                    - gammaln(r + 1)
                    + a * np.log(vote_shares[i])
                    + k * np.log(vote_shares[j])
                    + (r * np.log(rest) if r else 0.0)
                )
            if np.isfinite(lp):
                total += np.exp(lp) * _p_all_at_most(r, k - 1, q)
        return total
    # at most two other candidates: closed form, vectorised over k
    kk = np.arange(1, n_others + 1)
    aa, rr, cc = kk - gap, n_others - 2 * kk + gap, kk - 1
    ok = (rr >= 0) & (aa >= 0) & (rr <= L * cc)
    kv, av, rv, cv = kk[ok], aa[ok], rr[ok], cc[ok]
    if len(kv) == 0:
        return 0.0
    lp = (
        gammaln(n_others + 1)
        - gammaln(av + 1)
        - gammaln(kv + 1)
        - gammaln(rv + 1)
        + av * np.log(vote_shares[i])
        + kv * np.log(vote_shares[j])
    )
    if L == 0:
        lp, inner = np.where(rv == 0, lp, -np.inf), np.ones_like(lp)
    else:
        lp = lp + rv * np.log(rest)
        if L == 1:
            inner = (rv <= cv).astype(float)
        else:
            # P(cap >= count of the first other >= rv - cap), by `bdtr`, the binomial cdf
            q0 = vote_shares[others[0]] / rest
            lo = np.maximum(0, rv - cv) - 1
            below = np.where(lo < 0, 0.0, bdtr(np.maximum(lo, 0), rv, q0))
            inner = np.clip(bdtr(np.minimum(rv, cv), rv, q0) - below, 0.0, 1.0)
    return float(np.sum(np.exp(lp) * inner))


def tie_matrices(
    n_others: int, vote_shares: npt.ArrayLike, weighs_near_ties: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Exact tie and near-tie probabilities for the `n_others` other voters, who vote by `vote_shares`.

    - `tie_probs[i, j]`: `i` and `j` tie for first, everyone else strictly below (symmetric);
    - `near_tie_probs[u, w]`: underdog `u` is one vote behind the unique leader `w`.
    """
    vote_shares = np.asarray(vote_shares, float)
    m = len(vote_shares)
    tie_probs, near_tie_probs = np.zeros((m, m)), np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            if i < j:
                tie_probs[i, j] = tie_probs[j, i] = _pair_sum(n_others, vote_shares, i, j, 0)
            if weighs_near_ties:
                near_tie_probs[i, j] = _pair_sum(n_others, vote_shares, i, j, 1)
    return tie_probs, near_tie_probs


@cache
def poll_ties(
    n_others: int,
    counts: tuple[int, ...],
    poll_smoothing: float = 1.0,
    weighs_near_ties: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Tie matrices for a poll with these counts (memoised: the same polls recur constantly)."""
    smoothed_counts = np.asarray(counts, float) + poll_smoothing
    return tie_matrices(n_others, smoothed_counts / smoothed_counts.sum(), weighs_near_ties)
