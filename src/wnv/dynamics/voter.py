"""Voters: how one voter picks her ballot at her turn.

Every voter takes the same three steps:
    - `poll`: count the ballots she has seen, optionally plus her own;
    - score every ballot she could cast;
    - `choose`: pick the best, keeping a fallback ballot when it is among the best.

Two voters, which differ only in how they score:
    - `tl_vote`: Tsang & Larson's voter, scoring alternatives by prospective ratings (plurality only);
    - `best_response`: ours, scoring ballot classes by the expected utility of the winner;
        - `sampled` or `exact` gives the splits of the voters she has not seen;
    - both take the settings they share as one `VoterSettings`;
    - `LastViewMemo` lets a voter who draws nothing for a repeated view reuse her last vote.

Terms:
    - `seen_ballots`: the last ballot she observed of each out-neighbour, -1 if never;
    - her view: the ballots she has seen and the poll she builds from them.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, assert_never

import numpy as np
import numpy.typing as npt
from scipy.stats import multinomial

from ..scenario.rules import BallotClasses, TieBreak, win_shares
from .ties import poll_ties

# `tl`: Tsang & Larson's voter (plurality only); `sampled`, `exact`: our best response, with
# sampled or exact splits of the voters she has not seen
VoterType = Literal["tl", "sampled", "exact"]
# the sampled voter draws new splits at every vote, or once per view (the same information
# gives the same vote)
Resample = Literal["per_turn", "per_information"]


@dataclass(frozen=True)
class VoterSettings:
    """The settings every voter shares, taken from the trial's `Settings`.

    - one record, so a new voter (truth-biased, or a mixed population) takes them the same way.
    """

    n: int  # voters in the election, herself included
    counts_own_ballot: bool  # count her own current ballot in her poll
    # +`poll_smoothing` per alternative for the `tl` voter; ours spreads `poll_smoothing * m`
    # over the ballot classes
    poll_smoothing: float
    # she switches only for a gain above this share of her utility range (0: any gain)
    switch_threshold: float
    tie_break: TieBreak  # the election's tie-break, which both voters know


def poll(
    seen_ballots: npt.NDArray[np.int_], own_ballot: int, size: int, counts_own_ballot: bool
) -> np.ndarray:
    """Count of each ballot among `seen_ballots`, plus her `own_ballot` with `counts_own_ballot`."""
    counts = np.bincount(seen_ballots[seen_ballots >= 0], minlength=size)
    if counts_own_ballot:
        counts[own_ballot] += 1
    return counts


def choose(
    scores: npt.NDArray[np.float64],
    fallback: int,
    threshold: float = 0.0,
    atol: float = 0.0,
    cost: npt.NDArray[np.int_] | None = None,
) -> int:
    """The `fallback` ballot, unless another scores more than `threshold` higher.

    - otherwise the best ballot with the lowest `cost`, the first among equal costs;
    - scores within `atol` of each other count as equal.
    """
    top = scores.max()
    if top <= scores[fallback] + threshold + atol:
        return fallback
    best = np.flatnonzero(scores >= top - atol)
    if cost is not None:
        best = best[cost[best] == cost[best].min()]
    return int(best[0])


# our voter treats expected utilities closer than this share of her utility range as equal:
# such differences are floating-point rounding, not a preference
ROUNDING = 1e-9


# `(unseen, p) -> (counts (N, n_classes), scenario_weights (N,))`: N ways the `unseen` voters may split over the
# ballot classes when each votes class b with probability `p[b]`, and the weight of each way
Scenarios = Callable[[int, np.ndarray], tuple[np.ndarray, np.ndarray]]


def sampled(
    unseen: int, p: np.ndarray, *, scenario_count: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """`scenario_count` random splits of the `unseen` voters, equally weighted.

    - the sampled best response; bind `scenario_count` and `rng` to use it as `Scenarios`.
    """
    return rng.multinomial(unseen, p, size=scenario_count), np.full(
        scenario_count, 1 / scenario_count
    )


MAX_SPLITS = 2_000_000  # the exact best response refuses to enumerate more splits than this


def exact(unseen: int, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every split of the `unseen` voters, with its multinomial probability.

    - the exact best response; `sampled` is the sampled one.
    """
    n_classes = len(p)
    slots = unseen + n_classes - 1
    splits = math.comb(slots, n_classes - 1)
    if splits > MAX_SPLITS:
        raise ValueError(
            f"exact best response: too many splits of {unseen} voters over {n_classes} ballot classes; "
            "use the sampled voter"
        )
    # stars and bars: n_classes - 1 bars among the slots, the voters between them
    bars = itertools.chain.from_iterable(itertools.combinations(range(slots), n_classes - 1))
    bars_at = np.fromiter(bars, dtype=int, count=splits * (n_classes - 1)).reshape(
        splits, n_classes - 1
    )
    edges = np.column_stack([np.full(splits, -1), bars_at, np.full(splits, slots)])
    counts = np.diff(edges, axis=1) - 1
    return counts, np.asarray(multinomial.pmf(counts, unseen, p), dtype=float)


def best_response(
    seen_ballots: npt.NDArray[np.int_],
    own_ballot: int,
    own_utilities: np.ndarray,
    classes: BallotClasses,
    *,
    voter_settings: VoterSettings,
    scenarios: Scenarios,
    memo: dict[tuple[bytes, bytes], np.ndarray] | None,
    cost: npt.NDArray[np.int_],
) -> int:
    """Our voter: the ballot class with the highest expected utility of the winner.

    - the voters she has not seen vote independently by her smoothed poll `c`;
        - class b with probability `(c_b + prior_votes / n_classes) / (|c| + prior_votes)`, `prior_votes = voter_settings.poll_smoothing * m` (the smoothing α times m);
        - under plurality this is the paper's +`poll_smoothing` per alternative;
    - `outcome_matrix` gives the chance of each winner for each ballot class she could cast;
        - `memo`, if given, keeps it per view, so the same view gives the same vote;
    - she keeps her current ballot unless another beats it;
        - by more than `voter_settings.switch_threshold` times her utility range;
        - among equally good ballots, the one with the lowest `cost`: the fewest swaps from her truthful ranking (the draft).
    """
    n_classes = classes.size
    # her poll is evidence of how the unseen voters vote, and may include her own ballot; the
    # ballots she has seen are certain in the count, which never holds her own: she is choosing it
    poll_counts = poll(seen_ballots, own_ballot, n_classes, voter_settings.counts_own_ballot)
    seen_counts = poll(seen_ballots, own_ballot, n_classes, counts_own_ballot=False)
    prior_votes = voter_settings.poll_smoothing * len(own_utilities)
    p = (poll_counts + prior_votes / n_classes) / (poll_counts.sum() + prior_votes)
    unseen = voter_settings.n - 1 - int(seen_counts.sum())
    if memo is None:
        win_probs = outcome_matrix(
            seen_counts, p, classes, unseen, voter_settings.tie_break, scenarios
        )
    else:
        key = (seen_counts.tobytes(), p.tobytes())
        if key not in memo:
            memo[key] = outcome_matrix(
                seen_counts, p, classes, unseen, voter_settings.tie_break, scenarios
            )
        win_probs = memo[key]
    span = np.ptp(own_utilities)
    threshold = voter_settings.switch_threshold * span
    return choose(win_probs @ own_utilities, own_ballot, threshold, atol=ROUNDING * span, cost=cost)


def outcome_matrix(
    observed: np.ndarray,
    p: np.ndarray,
    classes: BallotClasses,
    unseen: int,
    tie_break: TieBreak,
    scenarios: Scenarios,
) -> np.ndarray:
    """`(n_classes, m)`: the chance each alternative wins if she casts ballot class b.

    - the `observed` voters vote as she saw;
    - the `unseen` voters vote by `p`, split as `scenarios` gives.
    """
    split, scenario_weights = scenarios(unseen, p)
    shares = win_shares(classes.scores_with_one_more(observed + split), tie_break)
    return np.asarray(np.tensordot(scenario_weights, shares, axes=1), dtype=float)


def tl_vote(
    seen_ballots: npt.NDArray[np.int_],
    own_ballot: int,
    own_utilities: np.ndarray,
    truthful: int,
    *,
    voter_settings: VoterSettings,
    weighs_near_ties: bool,
) -> int:
    """Tsang & Larson's plurality voter: the alternative with the highest prospective rating.

    - her poll, smoothed, gives the vote probabilities of the other n - 1 voters;
    - she keeps her truthful vote unless another alternative beats it;
        - by more than `voter_settings.switch_threshold` times her utility range.
    """
    counts = poll(seen_ballots, own_ballot, len(own_utilities), voter_settings.counts_own_ballot)
    tie_probs, near_tie_probs = poll_ties(
        voter_settings.n - 1,
        tuple(int(c) for c in counts),
        voter_settings.poll_smoothing,
        weighs_near_ties,
    )
    rating = _ratings(
        tie_probs, near_tie_probs, own_utilities, voter_settings.tie_break, weighs_near_ties
    )
    return choose(rating, truthful, voter_settings.switch_threshold * np.ptp(own_utilities))


@dataclass
class LastViewMemo:
    """A voter's `vote` that reuses her last vote when her view repeats it.

    - the same seen ballots and own ballot give the same vote, so it is not computed again;
        - at low weights and in the quiet rounds most turns repeat her last view;
    - only for a vote that draws nothing for a view it has seen: `tl_vote`, and `best_response` with a `memo`.
    """

    vote: Callable[[npt.NDArray[np.int_], int], int]
    last_view: tuple[bytes, int] | None = None
    last_vote: int = -1

    def __call__(self, seen_ballots: npt.NDArray[np.int_], own_ballot: int) -> int:
        view = (seen_ballots.tobytes(), own_ballot)
        if view != self.last_view:
            self.last_view, self.last_vote = view, self.vote(seen_ballots, own_ballot)
        return self.last_vote


def _ratings(
    tie_probs: np.ndarray,
    near_tie_probs: np.ndarray,
    own_utilities: np.ndarray,
    tie_break: TieBreak,
    weighs_near_ties: bool,
) -> np.ndarray:
    """Prospective rating of every alternative (Myerson & Weber 1993).

    - `tie_probs` and `near_tie_probs`: tie and near-tie probabilities, from `ties.poll_ties`;
    - with `weighs_near_ties`, the thesis's formula for the election's `tie_break` (thesis §5.1.2);
    - without, ties only (the D code's default).
    """
    m = len(own_utilities)
    utility_gaps = own_utilities[:, None] - own_utilities[None, :]
    if not weighs_near_ties:
        pivot_probs = tie_probs
    else:
        match tie_break:
            case "lex":
                pivot_probs = np.where(
                    np.arange(m)[:, None] < np.arange(m)[None, :], near_tie_probs, tie_probs
                )
            case "random":
                pivot_probs = 0.5 * (tie_probs + near_tie_probs)
            case _:
                assert_never(tie_break)
    return np.asarray((pivot_probs * utility_gaps).sum(1), dtype=float)
