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
    # (i, j, gap): i has `gap` votes fewer than the leader j; ties are symmetric, so i < j
    cases = [(i, j, 0) for i in range(m) for j in range(i + 1, m)]
    if weighs_near_ties:
        cases += [(i, j, 1) for i in range(m) for j in range(m) if i != j]
    if not cases:
        return tie_probs, near_tie_probs
    if m > 4:  # more than two other alternatives: a DP for each case
        sums = [_pair_sum(n_others, vote_shares, i, j, gap) for i, j, gap in cases]
    else:
        sums = list(_closed_form_sums(n_others, vote_shares, cases))
    for (i, j, gap), total in zip(cases, sums, strict=True):
        if gap == 0:
            tie_probs[i, j] = tie_probs[j, i] = total
        else:
            near_tie_probs[i, j] = total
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


def _p_all_at_most(n_votes: np.ndarray, caps: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """P(each count of a multinomial(n_votes[r], shares) is <= caps[r]), for every row r at once (a DP).

    - `shares` sum to 1; the caller ensures `0 <= n_votes <= len(shares) * caps`;
    - each step gives one alternative up to its row's cap of the votes left, for every row and number of votes left at once;
    - each row adds its terms in the order a DP of that row alone would;
    - `gammaln` of the counts comes from a table of the same function.
    """
    rows = np.arange(len(n_votes))
    # the chance of each number of votes still to give out, per row
    p_left = np.zeros((len(n_votes), n_votes.max() + 1))
    p_left[rows, n_votes] = 1.0
    log_factorials = gammaln(np.arange(n_votes.max() + 2))  # gammaln(x + 1) = log_factorials[x + 1]
    share_left = float(np.sum(shares))
    for candidate in range(len(shares) - 1):
        p_candidate = shares[candidate] / share_left if share_left > 0 else 0.0
        # every (row, left, given): rows ascending, then the votes left, then the votes given
        row_of, lefts = np.nonzero(p_left)
        n_given = np.minimum(caps[row_of], lefts) + 1
        row, left = np.repeat(row_of, n_given), np.repeat(lefts, n_given)
        given = np.arange(len(left)) - np.repeat(np.cumsum(n_given) - n_given, n_given)
        with np.errstate(divide="ignore"):
            log_p = (
                log_factorials[left + 1]
                - log_factorials[given + 1]
                - log_factorials[left - given + 1]
                + given * np.log(p_candidate if p_candidate > 0 else 1e-300)
                + (left - given) * np.log(1 - p_candidate if p_candidate < 1 else 1e-300)
            )
        if p_candidate == 0:
            log_p = np.where(given == 0, 0.0, -np.inf)
        if p_candidate == 1:
            log_p = np.where(given == left, 0.0, -np.inf)
        p_left_next = np.zeros_like(p_left)
        # `add.at` adds in this order, so each count gets its terms in the order a loop over left would add them
        np.add.at(p_left_next, (row, left - given), p_left[row, left] * np.exp(log_p))
        p_left = p_left_next
        share_left -= shares[candidate]
    # the last alternative takes the rest, at most the cap; each row sums the slice it would alone (`sum` groups by length)
    return np.array([float(p_left[r, : min(caps[r], n_votes[r]) + 1].sum()) for r in rows])


def _pair_sum(n_others: int, vote_shares: np.ndarray, i: int, j: int, gap: int) -> float:
    """Sum over the leader's count k of P(i has k - gap, j has k, others below the cap), for more than two others (a DP)."""
    others = [c for c in range(len(vote_shares)) if c not in (i, j)]
    n_rest = len(others)
    rest_share = float(vote_shares[others].sum())
    rest_shares = vote_shares[others] / rest_share if rest_share > 0 else vote_shares[others]
    leads = np.arange(1, n_others + 1)
    i_votes, rest_votes = leads - gap, n_others - 2 * leads + gap
    possible = (rest_votes >= 0) & (i_votes >= 0) & (rest_votes <= n_rest * (leads - 1))
    leads, i_votes, rest_votes = leads[possible], i_votes[possible], rest_votes[possible]
    log_factorials = gammaln(np.arange(n_others + 2))  # gammaln(x + 1) = log_factorials[x + 1]
    log_p = (
        gammaln(n_others + 1)
        - log_factorials[i_votes + 1]
        - log_factorials[leads + 1]
        - log_factorials[rest_votes + 1]
        + xlogy(i_votes, vote_shares[i])
        + xlogy(leads, vote_shares[j])
        + xlogy(rest_votes, rest_share)
    )
    finite = np.isfinite(log_p)  # a share of zero rules some counts out
    if not finite.any():
        return 0.0
    p_below = _p_all_at_most(rest_votes[finite], leads[finite] - 1, rest_shares)
    total = 0.0
    # one by one, in the leader's count's order, as a loop over it adds them
    for term in np.exp(log_p[finite]) * p_below:
        total += term
    return total


def _closed_form_sums(
    n_others: int, vote_shares: np.ndarray, cases: list[tuple[int, int, int]]
) -> np.ndarray:
    """`_pair_sum` of every `(i, j, gap)` case, for at most two other alternatives: closed form.

    - vectorised over the cases' possible counts of the leader, case by case, so each sum adds its terms in the order one case alone would;
    - `gammaln` of the counts comes from a table of the same function.
    """
    n_rest = len(vote_shares) - 2
    i, j, gap = (np.array(x) for x in zip(*cases, strict=True))
    others = [[c for c in range(len(vote_shares)) if c not in (a, b)] for a, b, _ in cases]
    rest_share = np.array([float(vote_shares[o].sum()) for o in others])
    leads = np.arange(n_others + 1)  # 0 counts only with no others at all: a 0-0 tie for first
    rest_grid = n_others - 2 * leads + gap[:, None]
    possible = (rest_grid >= 0) & (leads >= gap[:, None]) & (rest_grid <= n_rest * (leads - 1))
    case, lead = np.nonzero(possible)  # case by case, the leader's count ascending
    i_counts, rest_counts, caps = lead - gap[case], n_others - 2 * lead + gap[case], lead - 1
    log_factorials = gammaln(np.arange(n_others + 2))  # gammaln(x + 1) = log_factorials[x + 1]
    log_p = (
        gammaln(n_others + 1)
        - log_factorials[i_counts + 1]
        - log_factorials[lead + 1]
        - log_factorials[rest_counts + 1]
        + xlogy(i_counts, vote_shares[i[case]])
        + xlogy(lead, vote_shares[j[case]])
    )
    if n_rest == 0:
        log_p, p_rest_below = np.where(rest_counts == 0, log_p, -np.inf), np.ones_like(log_p)
    else:
        log_p = log_p + xlogy(rest_counts, rest_share[case])
        if n_rest == 1:
            p_rest_below = (rest_counts <= caps).astype(float)
        else:
            # P(cap >= count of the first other >= rest_counts - cap), by `bdtr`, the binomial cdf
            first_other_share = vote_shares[[o[0] for o in others]]  # per case
            first_share = np.divide(
                first_other_share, rest_share, out=np.zeros_like(rest_share), where=rest_share > 0
            )[case]
            # with this many or fewer for the first other, the second has more than the cap
            too_few = np.maximum(0, rest_counts - caps) - 1
            p_too_few = np.where(
                too_few < 0, 0.0, bdtr(np.maximum(too_few, 0), rest_counts, first_share)
            )
            p_rest_below = np.clip(
                bdtr(np.minimum(rest_counts, caps), rest_counts, first_share) - p_too_few, 0.0, 1.0
            )
    terms = np.exp(log_p) * p_rest_below
    ends = np.cumsum(possible.sum(axis=1))[:-1]
    return np.array([float(np.sum(t)) for t in np.split(terms, ends)])
