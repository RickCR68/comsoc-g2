"""Exact tie and near-tie probabilities for the Myerson-Weber voter (Myerson & Weber 1993).

Source:
    - ported from Tsang's D code (statistics.d, tierange.d) via the team's verified Python port.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import numpy.typing as npt
from scipy.special import bdtr, gammaln, xlogy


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


def _p_all_at_most(n_votes: int, cap: int, shares: np.ndarray) -> float:
    """P(each count of a multinomial(n_votes, shares) is <= cap), shares summing to 1 (small DP).

    - the caller ensures `0 <= n_votes <= len(shares) * cap`.
    """
    p_left = np.zeros(n_votes + 1)  # the chance of each number of votes still to give out
    p_left[n_votes] = 1.0
    share_left = float(np.sum(shares))
    for candidate in range(len(shares) - 1):
        p_candidate = shares[candidate] / share_left if share_left > 0 else 0.0
        p_left_next = np.zeros(n_votes + 1)
        for left in np.nonzero(p_left)[0]:
            given = np.arange(0, min(cap, int(left)) + 1)
            with np.errstate(divide="ignore"):
                log_p = (
                    gammaln(left + 1)
                    - gammaln(given + 1)
                    - gammaln(left - given + 1)
                    + given * np.log(p_candidate if p_candidate > 0 else 1e-300)
                    + (left - given) * np.log(1 - p_candidate if p_candidate < 1 else 1e-300)
                )
            if p_candidate == 0:
                log_p = np.where(given == 0, 0.0, -np.inf)
            if p_candidate == 1:
                log_p = np.where(given == left, 0.0, -np.inf)
            p_left_next[left - given] += p_left[left] * np.exp(log_p)
        p_left = p_left_next
        share_left -= shares[candidate]
    return float(p_left[: cap + 1].sum())


def _pair_sum(n_others: int, vote_shares: np.ndarray, i: int, j: int, gap: int) -> float:
    """Sum over the leader's count k of P(i has k - gap, j has k, others below the cap)."""
    others = [c for c in range(len(vote_shares)) if c not in (i, j)]
    n_rest = len(others)
    rest_share = float(vote_shares[others].sum())
    if n_rest > 2:  # general case: DP for the others
        rest_shares = vote_shares[others] / rest_share if rest_share > 0 else vote_shares[others]
        total = 0.0
        for k in range(1, n_others + 1):
            i_votes, rest_votes = k - gap, n_others - 2 * k + gap
            if rest_votes < 0 or i_votes < 0:
                break
            if rest_votes > n_rest * (k - 1):
                continue
            log_p = (
                gammaln(n_others + 1)
                - gammaln(i_votes + 1)
                - gammaln(k + 1)
                - gammaln(rest_votes + 1)
                + xlogy(i_votes, vote_shares[i])
                + xlogy(k, vote_shares[j])
                + xlogy(rest_votes, rest_share)
            )
            if np.isfinite(log_p):
                total += np.exp(log_p) * _p_all_at_most(rest_votes, k - 1, rest_shares)
        return total
    # at most two other candidates: closed form, vectorised over the leader's count
    leads = np.arange(n_others + 1)  # 0 counts only with no others at all: a 0-0 tie for first
    i_counts, rest_counts, caps = leads - gap, n_others - 2 * leads + gap, leads - 1
    possible = (rest_counts >= 0) & (i_counts >= 0) & (rest_counts <= n_rest * caps)
    leads, i_counts, rest_counts, caps = (x[possible] for x in (leads, i_counts, rest_counts, caps))
    if len(leads) == 0:
        return 0.0
    log_p = (
        gammaln(n_others + 1)
        - gammaln(i_counts + 1)
        - gammaln(leads + 1)
        - gammaln(rest_counts + 1)
        + xlogy(i_counts, vote_shares[i])
        + xlogy(leads, vote_shares[j])
    )
    if n_rest == 0:
        log_p, p_rest_below = np.where(rest_counts == 0, log_p, -np.inf), np.ones_like(log_p)
    else:
        log_p = log_p + xlogy(rest_counts, rest_share)
        if n_rest == 1:
            p_rest_below = (rest_counts <= caps).astype(float)
        else:
            # P(cap >= count of the first other >= rest_counts - cap), by `bdtr`, the binomial cdf
            first_share = vote_shares[others[0]] / rest_share if rest_share > 0 else 0.0
            # with this many or fewer for the first other, the second has more than the cap
            too_few = np.maximum(0, rest_counts - caps) - 1
            p_too_few = np.where(
                too_few < 0, 0.0, bdtr(np.maximum(too_few, 0), rest_counts, first_share)
            )
            p_rest_below = np.clip(
                bdtr(np.minimum(rest_counts, caps), rest_counts, first_share) - p_too_few, 0.0, 1.0
            )
    return float(np.sum(np.exp(log_p) * p_rest_below))
