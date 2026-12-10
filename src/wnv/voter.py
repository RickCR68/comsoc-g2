"""Voters: how one voter picks her ballot at her turn.

Every voter takes the same three steps:
    - `poll`: count the ballots she has seen, optionally plus her own;
    - score every ballot she could cast;
    - `choose`: pick the best, keeping a fallback ballot when it is among the best.

Two voters, which differ only in how they score:
    - `tl_vote`: Tsang & Larson's voter, scoring candidates by prospective ratings (plurality only);
    - `best_response`: ours, scoring ballot classes by the expected utility of the winner;
        - `sampled` or `exact` gives the splits of the voters she has not seen.

Terms:
    - `seen`: the last ballot she observed of each out-neighbour, -1 if never;
    - her view: the ballots she has seen and the poll she builds from them.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from typing import Literal, assert_never

import numpy as np
import numpy.typing as npt
from scipy.special import gammaln

from .rules import BallotClasses
from .ties import poll_ties

TieBreak = Literal["lex", "random"]  # how the election breaks ties; the voters know it
Ties = Literal["none", "lex", "prob", "prob_d", "lex_d"]  # the T&L voter's tie formula (`ratings`)


def poll(seen: npt.NDArray[np.int_], own: int, size: int, include_self: bool) -> np.ndarray:
    """Count of each ballot among those `seen`, plus her `own` with `include_self`."""
    counts = np.bincount(seen[seen >= 0], minlength=size)
    if include_self:
        counts[own] += 1
    return counts


def choose(
    scores: npt.NDArray[np.float64], fallback: int, threshold: float = 0.0, atol: float = 0.0
) -> int:
    """The `fallback` ballot, unless another scores more than `threshold` higher.

    - otherwise the first best ballot;
    - scores within `atol` of each other count as equal.
    """
    top = scores.max()
    if top <= scores[fallback] + threshold + atol:
        return fallback
    return int(np.flatnonzero(scores >= top - atol)[0])


# our voter treats expected utilities closer than this share of her utility range as equal:
# such differences are floating-point rounding, not a preference
ROUNDING = 1e-9


def win_shares(scores: np.ndarray, tie_break: TieBreak) -> np.ndarray:
    """Each alternative's chance to win, for scores of shape `(..., m)`.

    - `"lex"`: the lowest index wins a tie;
    - `"random"`: each tied alternative wins with equal chance.
    """
    best = scores == scores.max(axis=-1, keepdims=True)
    match tie_break:
        case "lex":
            return np.asarray(best & (best.cumsum(axis=-1) == 1), dtype=float)
        case "random":
            return np.asarray(best / best.sum(axis=-1, keepdims=True), dtype=float)
        case _:
            assert_never(tie_break)


# `(unseen, p) -> (counts (N, B), weights (N,))`: N ways the `unseen` voters may split over the
# B ballot classes when each votes class b with probability `p[b]`, and the weight of each way
Scenarios = Callable[[int, np.ndarray], tuple[np.ndarray, np.ndarray]]


def sampled(samples: int, rng: np.random.Generator) -> Scenarios:
    """`samples` random splits, equally weighted (the sampled best response)."""

    def scenarios(unseen: int, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return rng.multinomial(unseen, p, size=samples), np.full(samples, 1 / samples)

    return scenarios


MAX_SPLITS = 2_000_000  # the exact best response refuses to enumerate more splits than this


def exact(unseen: int, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every split of the `unseen` voters, with its multinomial probability.

    - the exact best response; `sampled` is the sampled one.
    """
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
    include_self: bool,
    smoothing: float,
    switch_threshold: float,
    outcomes: Outcomes,
) -> int:
    """Our voter: the ballot class with the highest expected utility of the winner.

    - the voters she has not seen vote independently by her smoothed poll `c`;
        - class b with probability `(c_b + kappa / B) / (|c| + kappa)`, `kappa = smoothing * m`;
        - under plurality this is the paper's +`smoothing` per candidate;
    - `outcomes` gives the chance of each winner for each ballot class she could cast;
    - she keeps her current ballot unless another beats it;
        - by more than `switch_threshold` times her utility range.
    """
    B = classes.size
    counts = poll(seen, own, B, include_self)
    observed = poll(seen, own, B, include_self=False)
    kappa = smoothing * len(util)
    p = (counts + kappa / B) / (counts.sum() + kappa)
    span = np.ptp(util)
    return choose(outcomes(observed, p) @ util, own, switch_threshold * span, atol=ROUNDING * span)


def outcome_matrix(
    observed: np.ndarray,
    p: np.ndarray,
    classes: BallotClasses,
    unseen: int,
    tie_break: TieBreak,
    scenarios: Scenarios,
) -> np.ndarray:
    """`(B, m)`: the chance each alternative wins if she casts ballot class b.

    - the `observed` voters vote as she saw;
    - the `unseen` voters vote by `p`, split as `scenarios` gives.
    """
    split, weights = scenarios(unseen, p)
    shares = win_shares(classes.scores_with_one_more(observed + split), tie_break)
    return np.asarray(np.tensordot(weights, shares, axes=1), dtype=float)


# `(observed, p) -> Q`: the outcome matrix of her view
Outcomes = Callable[[np.ndarray, np.ndarray], np.ndarray]


def outcomes(classes: BallotClasses, n: int, tie_break: TieBreak, scenarios: Scenarios) -> Outcomes:
    """The outcome matrix of each view among `n` voters, computed afresh every time."""

    def view(observed: np.ndarray, p: np.ndarray) -> np.ndarray:
        unseen = n - 1 - int(observed.sum())
        return outcome_matrix(observed, p, classes, unseen, tie_break, scenarios)

    return view


def memoised(outcomes: Outcomes) -> Outcomes:
    """``outcomes``, computed once per view and then reused."""
    memo: dict[tuple[bytes, bytes], np.ndarray] = {}

    def view(observed: np.ndarray, p: np.ndarray) -> np.ndarray:
        key = (observed.tobytes(), p.tobytes())
        if key not in memo:
            memo[key] = outcomes(observed, p)
        return memo[key]

    return view


def ratings(T: np.ndarray, P: np.ndarray, util: np.ndarray, ties: Ties) -> np.ndarray:
    """Prospective rating of every candidate (Myerson & Weber 1993).

    - `T` and `P`: tie and near-tie probabilities, from `ties.poll_ties`;
    - `ties` picks the formula:
        - `"none"`: ties only (the D code's default);
        - `"prob"`, `"lex"`: the thesis's formulas, with near-ties;
            - for random or lexicographic tie-breaking;
        - `"prob_d"`, `"lex_d"`: the D code's index conventions;
            - the reference port's Table 1 runs these.
    """
    m = len(util)
    du = util[:, None] - util[None, :]
    lower = np.arange(m)[:, None] < np.arange(m)[None, :]
    match ties:
        case "none":
            W = T
        case "prob":
            W = 0.5 * (T + P)
        case "lex":
            W = np.where(lower, P, T)
        case "prob_d":
            W = 0.5 * (T + np.where(lower, P, P.T))
        case "lex_d":
            W = np.where(lower, T, P.T)
        case _:
            assert_never(ties)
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
    ties: Ties,
) -> int:
    """Tsang & Larson's plurality voter: the candidate with the highest prospective rating.

    - her poll, smoothed, gives the vote probabilities of the other n - 1 voters;
    - she keeps her truthful vote unless another candidate beats it;
        - by more than `switch_threshold` times her utility range.
    """
    counts = poll(seen, own, len(util), include_self)
    T, P = poll_ties(n - 1, tuple(int(c) for c in counts), smoothing, ties != "none")
    return choose(ratings(T, P, util, ties), truthful, switch_threshold * np.ptp(util))
