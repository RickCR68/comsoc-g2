"""Voting rules on ranked ballots: plurality, Borda, veto (antiplurality) and Copeland.

Every rule adds up one contribution per ballot (a score per position, or for Copeland the
pairwise comparisons) and turns the total into a score per alternative. Ballots with the same
contribution form a ballot class: a voter's choice among classes is all that matters to the
rule. Ties go to the lowest index (Tsang & Larson 2016), or uniformly at random given ``rng``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import cache
from typing import Literal, assert_never, get_args

import numpy as np
import numpy.typing as npt

from .profiles import positions, swap_distances
from .types import Profile, RNGLike

Rule = Literal["plurality", "borda", "veto", "copeland"]
# how the election breaks a tie for first: the lowest index, or uniformly among the tied
TieBreak = Literal["lex", "random"]
Scores = npt.NDArray[np.float64]


def scores(ballots: Profile, rule: Rule = "plurality") -> Scores:
    """Score of every alternative."""
    classes = ballot_classes(rule, ballots.shape[1])
    return classes.scores(classes.count(classes.of(ballots)))


def winner(ballots: Profile, rule: Rule = "plurality", rng: RNGLike = None) -> int:
    """Winner under ``rule``; lowest index on ties unless ``rng`` is given."""
    classes = ballot_classes(rule, ballots.shape[1])
    return classes.winner(classes.count(classes.of(ballots)), rng)


def win_shares(scores: np.ndarray, tie_break: TieBreak) -> np.ndarray:
    """``(..., m)``: each alternative's chance to win for scores ``(..., m)``: the lowest index
    wins ties (``"lex"``), or a uniformly random one among the tied (``"random"``)."""
    best = scores == scores.max(axis=-1, keepdims=True)
    match tie_break:
        case "lex":
            return np.asarray(best & (best.cumsum(axis=-1) == 1), dtype=float)
        case "random":
            return np.asarray(best / best.sum(axis=-1, keepdims=True), dtype=float)
        case _:
            assert_never(tie_break)


# ------------------------------------------------------------------ ballot classes


@dataclass(frozen=True)
class BallotClasses:
    """The ballot classes of one rule for ``m`` alternatives."""

    rule: Rule
    class_of: dict[tuple[int, ...], int]
    """Class of each ranking."""
    contributions: Scores
    """``(B, d)``: what one ballot of each class adds to the total."""
    swaps_of: dict[tuple[int, ...], npt.NDArray[np.int_]]
    """``(B,)`` per ranking: the fewest swaps from it to a ranking of each class."""

    @property
    def size(self) -> int:
        return len(self.contributions)

    def of(self, ballots: Profile) -> npt.NDArray[np.int_]:
        """Class of each ballot (rankings, one per row)."""
        return np.array([self.class_of[tuple(b)] for b in ballots.tolist()], dtype=int)

    def swaps(self, rankings: Profile) -> npt.NDArray[np.int_]:
        """``(n, B)``: the fewest adjacent swaps from each ranking to a ranking of each class."""
        return np.array([self.swaps_of[tuple(r)] for r in rankings.tolist()], dtype=int)

    def count(self, ballots: npt.ArrayLike) -> npt.NDArray[np.int_]:
        """``(B,)``: how many of the ballots (class indices) are in each class."""
        return np.bincount(np.asarray(ballots), minlength=self.size)

    def tally(self, totals: Scores) -> Scores:
        """Score of every alternative from totals of contributions (for any leading axes)."""
        match self.rule:
            case "plurality" | "borda" | "veto":
                return totals
            case "copeland":
                return copeland(totals)
            case _:
                assert_never(self.rule)

    def scores(self, counts: npt.ArrayLike) -> Scores:
        """Score of every alternative when class b holds ``counts[..., b]`` ballots."""
        return self.tally(np.asarray(counts, dtype=float) @ self.contributions)

    def scores_with_one_more(self, counts: npt.ArrayLike) -> Scores:
        """``(..., B, m)``: the scores when one more ballot of class b is added to ``counts``."""
        totals = np.asarray(counts, dtype=float) @ self.contributions
        return self.tally(totals[..., None, :] + self.contributions)

    def winner(self, counts: npt.ArrayLike, rng: RNGLike = None) -> int:
        """Winner when class b holds ``counts[b]`` ballots."""
        s = self.scores(counts)
        best = np.flatnonzero(s == s.max())
        return int(best[0]) if rng is None else int(np.random.default_rng(rng).choice(best))


@cache
def ballot_classes(rule: Rule, m: int) -> BallotClasses:
    """Group all ``m!`` rankings by their contribution under ``rule``.

    Classes are numbered in the order their first ranking appears in lexicographic order, so
    under plurality class a is "a on top" and a ballot class is simply a candidate. Also the
    fewest swaps from every ranking to each class, built once here.
    """
    if rule not in get_args(Rule):
        raise ValueError(f"unknown rule {rule!r}; choose from {get_args(Rule)}")
    rankings = np.array(list(itertools.permutations(range(m))), dtype=int)
    contrib = contributions(rankings, rule)
    _, first, of_unique = np.unique(contrib, axis=0, return_index=True, return_inverse=True)
    renumber = np.argsort(np.argsort(first))  # unique row -> class by first appearance
    of_ranking = renumber[of_unique.ravel()]
    class_of = {tuple(r): int(c) for r, c in zip(rankings.tolist(), of_ranking, strict=True)}
    d = swap_distances(rankings, rankings)
    fewest = np.stack([d[:, of_ranking == b].min(axis=1) for b in range(len(first))], axis=1)
    swaps_of = {tuple(r): row for r, row in zip(rankings.tolist(), fewest, strict=True)}
    return BallotClasses(rule, class_of, contrib[np.sort(first)], swaps_of)


def contributions(ballots: Profile, rule: Rule) -> Scores:
    """``(n, d)``: what each ballot adds to the rule's total (a score per position, or for
    Copeland the pairwise comparisons)."""
    m = ballots.shape[1]
    match rule:
        case "plurality":
            per_position = (np.arange(m) < 1).astype(float)
        case "borda":
            per_position = np.arange(m - 1, -1, -1, dtype=float)
        case "veto":
            per_position = (np.arange(m) < m - 1).astype(float)
        case "copeland":
            return pairwise(ballots)
        case _:
            assert_never(rule)
    contribution: Scores = per_position[positions(ballots)]
    return contribution


def pairwise(ballots: Profile) -> Scores:
    """``(n, m * m)``: entry ``(a, b)`` is 1 if the ballot puts a above b."""
    pos = positions(ballots)
    above = (pos[:, :, None] < pos[:, None, :]).astype(float)
    return above.reshape(len(ballots), -1)


def copeland(total: Scores) -> Scores:
    """1 per pairwise majority win and 1/2 per pairwise tie (for any leading axes)."""
    m = int(np.sqrt(total.shape[-1]))
    N = total.reshape(*total.shape[:-1], m, m)
    NT = np.swapaxes(N, -1, -2)
    return np.asarray((N > NT).sum(axis=-1) + 0.5 * ((N == NT).sum(axis=-1) - 1), dtype=float)
