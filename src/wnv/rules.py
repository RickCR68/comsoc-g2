"""Voting rules on ranked ballots: plurality, Borda, veto (antiplurality) and Copeland.

Every rule adds up one contribution per ballot (a score per position, or for Copeland the
pairwise comparisons) and turns the total into a score per alternative. Ballots with the same
contribution form a ballot class: a voter's choice among classes is all that matters to the
rule. Ties go to the lowest index (Tsang & Larson 2016), or uniformly at random given ``rng``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np
import numpy.typing as npt

from .profiles import positions
from .types import Profile, RNGLike

Scores = npt.NDArray[np.float64]


def _plurality(m: int) -> Scores:
    return (np.arange(m) < 1).astype(float)


def _borda(m: int) -> Scores:
    return np.arange(m - 1, -1, -1, dtype=float)


def _veto(m: int) -> Scores:
    return (np.arange(m) < m - 1).astype(float)


def _positional(score_of_position: Callable[[int], Scores]) -> Callable[[Profile], Scores]:
    def contribution(ballots: Profile) -> Scores:
        return score_of_position(ballots.shape[1])[positions(ballots)]

    return contribution


def _pairwise(ballots: Profile) -> Scores:
    """``(n, m * m)``: entry ``(a, b)`` is 1 if the ballot puts a above b."""
    pos = positions(ballots)
    above = (pos[:, :, None] < pos[:, None, :]).astype(float)
    return above.reshape(len(ballots), -1)


def _copeland(total: Scores) -> Scores:
    """1 per pairwise majority win and 1/2 per pairwise tie (for any leading axes)."""
    m = int(np.sqrt(total.shape[-1]))
    N = total.reshape(*total.shape[:-1], m, m)
    NT = np.swapaxes(N, -1, -2)
    return np.asarray((N > NT).sum(axis=-1) + 0.5 * ((N == NT).sum(axis=-1) - 1), dtype=float)


def _identity(total: Scores) -> Scores:
    return total


@dataclass(frozen=True)
class _Rule:
    contribution: Callable[[Profile], Scores]
    """``(n, d)`` contribution of every ballot to the rule's total."""
    finish: Callable[[Scores], Scores]
    """Total ``(d,)`` -> score of every alternative."""


RULES: dict[str, _Rule] = {
    "plurality": _Rule(_positional(_plurality), _identity),
    "borda": _Rule(_positional(_borda), _identity),
    "veto": _Rule(_positional(_veto), _identity),
    "copeland": _Rule(_pairwise, _copeland),
}


def _rule(rule: str) -> _Rule:
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from {sorted(RULES)}")
    return RULES[rule]


def _pick(s: Scores, rng: RNGLike) -> int:
    best = np.flatnonzero(s == s.max())
    return int(best[0]) if rng is None else int(np.random.default_rng(rng).choice(best))


def scores(ballots: Profile, rule: str = "plurality") -> Scores:
    """Score of every alternative."""
    r = _rule(rule)
    return r.finish(r.contribution(ballots).sum(axis=0))


def winner(ballots: Profile, rule: str = "plurality", rng: RNGLike = None) -> int:
    """Winner under ``rule``; lowest index on ties unless ``rng`` is given."""
    return _pick(scores(ballots, rule), rng)


# ------------------------------------------------------------------ ballot classes


@dataclass(frozen=True)
class BallotClasses:
    """The ballot classes of one rule for ``m`` alternatives."""

    rule: str
    rankings: Profile
    """All ``m!`` rankings, in lexicographic order."""
    class_of: dict[tuple[int, ...], int]
    """Class of each ranking."""
    contributions: Scores
    """``(B, d)``: what one ballot of each class adds to the total."""

    @property
    def size(self) -> int:
        return len(self.contributions)

    def of(self, ballots: Profile) -> npt.NDArray[np.int_]:
        """Class of each ballot (rankings, one per row)."""
        return np.array([self.class_of[tuple(b)] for b in ballots.tolist()], dtype=int)

    def scores(self, counts: npt.ArrayLike) -> Scores:
        """Score of every alternative when class b holds ``counts[..., b]`` ballots."""
        return _rule(self.rule).finish(np.asarray(counts, dtype=float) @ self.contributions)

    def scores_with_one_more(self, counts: npt.ArrayLike) -> Scores:
        """``(..., B, m)``: the scores when one more ballot of class b is added to ``counts``."""
        totals = np.asarray(counts, dtype=float) @ self.contributions
        return _rule(self.rule).finish(totals[..., None, :] + self.contributions)

    def winner(self, counts: npt.ArrayLike, rng: RNGLike = None) -> int:
        """Winner when class b holds ``counts[b]`` ballots."""
        return _pick(self.scores(counts), rng)

    def closest(self, truthful: npt.ArrayLike) -> Profile:
        """``(B, m)``: per class, its ranking with the fewest swaps from ``truthful``
        (the first in lexicographic order among equals)."""
        pos = np.argsort(np.asarray(truthful))
        ranks = pos[self.rankings]  # each ranking, as positions in the truthful ranking
        order = np.argsort(_inversions(ranks), kind="stable")  # fewest swaps first
        _, first = np.unique(self.of(self.rankings)[order], return_index=True)
        closest: Profile = self.rankings[order[first]]
        return closest


def _inversions(ranks: npt.NDArray[np.int_]) -> npt.NDArray[np.int_]:
    m = ranks.shape[1]
    upper = np.triu(np.ones((m, m), dtype=bool), 1)
    return np.asarray((ranks[:, :, None] > ranks[:, None, :])[:, upper].sum(axis=1), dtype=int)


@cache
def ballot_classes(rule: str, m: int) -> BallotClasses:
    """Group all ``m!`` rankings by their contribution under ``rule``.

    Classes are numbered in the order their first ranking appears in lexicographic order, so
    under plurality class a is "a on top" and a ballot class is simply a candidate.
    """
    rankings = np.array(list(itertools.permutations(range(m))), dtype=int)
    contrib = _rule(rule).contribution(rankings)
    _, first, of_unique = np.unique(contrib, axis=0, return_index=True, return_inverse=True)
    renumber = np.argsort(np.argsort(first))  # unique row -> class by first appearance
    of_ranking = renumber[of_unique.ravel()]
    class_of = {tuple(r): int(c) for r, c in zip(rankings.tolist(), of_ranking, strict=True)}
    return BallotClasses(rule, rankings, class_of, contrib[np.sort(first)])
