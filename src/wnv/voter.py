"""Voters: best responses to a poll of the ballots a voter has seen.

Every voter takes the same three steps: count the ballots she has seen, optionally plus her
own, into a poll; score every ballot she could cast; and pick the best, falling back to a
preferred ballot when it is among the best. Voters differ only in how they score.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln

from .rules import BallotClasses
from .ties import poll_ties


def poll(seen: npt.NDArray[np.int_], own: int, size: int, include_self: bool) -> np.ndarray:
    """Count of each ballot among those ``seen`` (-1 = never observed), plus her ``own``."""
    counts = np.bincount(seen[seen >= 0], minlength=size)
    if include_self:
        counts[own] += 1
    return counts


def choose(
    scores: npt.NDArray[np.float64], fallback: int, threshold: float = 0.0, atol: float = 0.0
) -> int:
    """The ``fallback`` ballot unless another scores more than ``threshold`` higher; then the
    first best. Scores within ``atol`` of each other count as equal."""
    top = scores.max()
    if top <= scores[fallback] + threshold + atol:
        return fallback
    return int(np.flatnonzero(scores >= top - atol)[0])


ROUNDING = 1e-9
"""Our voter treats expected utilities closer than this share of her utility range as equal:
such differences are floating-point rounding, not a preference."""


# ------------------------------------------------------------------- our voter


def winner_utility(scores: np.ndarray, util: np.ndarray, tie_break: str) -> np.ndarray:
    """Utility of the winner for scores ``(..., m)``: lowest index wins ties (``"lex"``), or
    the expected utility of a uniformly random winner among the tied (``"random"``)."""
    if tie_break == "lex":
        return np.asarray(util[scores.argmax(axis=-1)], dtype=float)
    if tie_break == "random":
        best = scores == scores.max(axis=-1, keepdims=True)
        return np.asarray((best * util).sum(axis=-1) / best.sum(axis=-1), dtype=float)
    raise ValueError(f"unknown tie_break {tie_break!r}")


Scenarios = Callable[[int, np.ndarray], tuple[np.ndarray, np.ndarray]]
"""``(unseen, p) -> (counts (N, B), weights (N,))``: how the ``unseen`` voters may split over
the ballot classes when each votes class b with probability ``p[b]``, with probabilities."""


def sampled(samples: int, rng: np.random.Generator) -> Scenarios:
    """``samples`` random splits, equally weighted (the sampled best response)."""

    def scenarios(unseen: int, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return rng.multinomial(unseen, p, size=samples), np.full(samples, 1 / samples)

    return scenarios


MAX_SPLITS = 2_000_000
"""The exact best response refuses to enumerate more splits than this."""


def exact(unseen: int, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every split of the ``unseen`` voters, with its multinomial probability."""
    B = len(p)
    slots = unseen + B - 1
    splits = math.comb(slots, B - 1)
    if splits > MAX_SPLITS:
        raise ValueError(
            f"exact best response: too many splits of {unseen} voters over {B} ballot classes; "
            "use the sampled voter"
        )
    # stars and bars: B - 1 bars among the slots, the voters between them
    bars = itertools.chain.from_iterable(itertools.combinations(range(slots), B - 1))
    bars_at = np.fromiter(bars, dtype=int, count=splits * (B - 1)).reshape(splits, B - 1)
    edges = np.column_stack([np.full(splits, -1), bars_at, np.full(splits, slots)])
    counts = np.diff(edges, axis=1) - 1
    log_pmf = gammaln(unseen + 1) - gammaln(counts + 1).sum(axis=1) + counts @ np.log(p)
    return counts, np.exp(log_pmf)


def best_response(
    seen: npt.NDArray[np.int_],
    own: int,
    util: np.ndarray,
    classes: BallotClasses,
    *,
    n: int,
    include_self: bool,
    smoothing: float,
    switch_threshold: float,
    tie_break: str,
    scenarios: Scenarios,
) -> int:
    """Our voter: the voters she has not seen vote independently by the smoothed poll
    ``(c_b + kappa / B) / (|c| + kappa)``, ``kappa = smoothing * m`` (under plurality the
    paper's +``smoothing`` per candidate; her own ballot in ``c`` if ``include_self``); she
    casts the ballot class with the highest expected utility of the winner over the
    ``scenarios`` for them, and keeps her current one unless another beats it by more than
    ``switch_threshold`` times her utility range."""
    B = classes.size
    counts = poll(seen, own, B, include_self)
    observed = np.bincount(seen[seen >= 0], minlength=B)
    kappa = smoothing * len(util)
    p = (counts + kappa / B) / (counts.sum() + kappa)
    split, weights = scenarios(n - 1 - int(observed.sum()), p)
    eu = weights @ winner_utility(classes.scores_with_one_more(observed + split), util, tie_break)
    span = np.ptp(util)
    return choose(eu, own, switch_threshold * span, atol=ROUNDING * span)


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
    switch_threshold: float,
    ties: str,
) -> int:
    """Tsang & Larson's plurality voter: the poll, smoothed into vote probabilities for the
    other n - 1 voters, scored by prospective ratings; she keeps her truthful vote unless
    another candidate rates more than ``switch_threshold`` times her utility range higher."""
    counts = poll(seen, own, len(util), include_self)
    T, P = poll_ties(n - 1, tuple(int(c) for c in counts), smoothing, ties != "none")
    return choose(ratings(T, P, util, ties), truthful, switch_threshold * np.ptp(util))
