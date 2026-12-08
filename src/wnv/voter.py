"""Voters: best responses to a poll of the ballots a voter has seen.

Every voter takes the same three steps: count the ballots she has seen, plus her own, into a
poll; score every ballot she could cast; and pick the best, falling back to a preferred ballot
when it is among the best. Voters differ only in how they score.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .ties import poll_ties


def poll(seen: npt.NDArray[np.int_], own: int, size: int, include_self: bool) -> np.ndarray:
    """Count of each ballot among those ``seen`` (-1 = never observed), plus her ``own``."""
    counts = np.bincount(seen[seen >= 0], minlength=size)
    if include_self:
        counts[own] += 1
    return counts


def choose(scores: npt.NDArray[np.float64], fallback: int) -> int:
    """The ``fallback`` ballot unless another scores strictly higher; then the first best."""
    best = fallback
    for b in range(len(scores)):
        if scores[b] > scores[best]:
            best = b
    return best


# ------------------------------------------------------------ Tsang & Larson's voter


def ratings(T: np.ndarray, P: np.ndarray, util: np.ndarray, ties: str) -> np.ndarray:
    """Prospective rating of every candidate (Myerson & Weber 1993), ``util[x] = u_x``.

    ``ties``: ``"none"`` (D default, ties only), ``"prob"`` / ``"lex"`` (thesis formulas for
    random / lexicographic tie-breaking, with near-ties), ``"prob_d"`` / ``"lex_d"`` (the D
    code's index conventions).
    """
    m = len(util)
    du = util[:, None] - util[None, :]
    lower = np.arange(m)[:, None] < np.arange(m)[None, :]
    if ties == "none":
        W = T
    elif ties == "prob":
        W = 0.5 * (T + P)
    elif ties == "lex":
        W = np.where(lower, P, T)
    elif ties in ("prob_d", "lex_d"):
        Pd = np.where(lower, P, P.T)
        W = 0.5 * (T + Pd) if ties == "prob_d" else np.where(lower, T, Pd)
    else:
        raise ValueError(ties)
    W = W.copy()
    np.fill_diagonal(W, 0.0)
    return np.asarray((W * du).sum(1), dtype=float)


def tl_vote(
    seen: npt.NDArray[np.int_],
    own: int,
    util: np.ndarray,
    truthful: int,
    *,
    n: int,
    include_self: bool,
    smoothing: float,
    ties: str,
) -> int:
    """Tsang & Larson's plurality voter: the poll, smoothed into vote probabilities for the
    other n - 1 voters, scored by prospective ratings; she keeps her truthful vote unless
    another candidate rates strictly higher."""
    counts = poll(seen, own, len(util), include_self)
    T, P = poll_ties(n - 1, tuple(int(c) for c in counts), smoothing, ties != "none")
    return choose(ratings(T, P, util, ties), truthful)
