"""Voting rules on ranked ballots: plurality, Borda, veto (antiplurality) and Copeland.

How a rule counts:
    - every ballot adds a contribution to a total: a score per position, or for Copeland the pairwise comparisons;
    - the rule turns the total into a score per alternative;
    - the winner has the highest score; by `TieBreak`, a tie goes to the lowest index (Tsang & Larson 2016) or to a uniform draw from `rng`.

Ballot classes:
    - ballots with the same contribution form a ballot class;
    - a voter's choice among classes is all that matters to the rule;
    - every count goes through the classes: rankings are first counted per class.

Adding a rule:
    - add its name to `Rule` and a case to `contributions`;
    - if its total is not yet the scores, a case to `BallotClasses.tally`;
    - add it to docs/MODEL.md.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import cache
from typing import Literal, assert_never, get_args

import numpy as np
import numpy.typing as npt

from ..types import Profile, RNGLike
from .profiles import pairwise_order, positions, swap_distances

Rule = Literal["plurality", "borda", "veto", "copeland"]
# how the election breaks a tie for first: the lowest index, or uniformly among the tied
TieBreak = Literal["lex", "random"]
Scores = npt.NDArray[np.float64]  # one score per alternative, or a total of contributions


def scores(rankings: Profile, rule: Rule = "plurality") -> Scores:
    """Score of every alternative."""
    classes = ballot_classes(rule, rankings.shape[1])
    return classes.scores(classes.count(classes.of(rankings)))


def winner(
    rankings: Profile, rule: Rule = "plurality", tie_break: TieBreak = "lex", rng: RNGLike = None
) -> int:
    """Winner under `rule`, breaking a tie for first by `tie_break` (a random one draws from `rng`)."""
    classes = ballot_classes(rule, rankings.shape[1])
    return classes.winner(classes.count(classes.of(rankings)), tie_break, rng)


def win_shares(scores: np.ndarray, tie_break: TieBreak) -> np.ndarray:
    """Each alternative's chance to win, for scores of shape `(..., m)`.

    - `"lex"`: the lowest index wins a tie;
    - `"random"`: each tied alternative wins with equal chance.
    """
    match tie_break:
        case "lex":  # `argmax` gives the first of the tied
            winners = scores.argmax(axis=-1)[..., None]
            return np.asarray(winners == np.arange(scores.shape[-1]), dtype=float)
        case "random":
            best = scores == scores.max(axis=-1, keepdims=True)
            return np.asarray(best / best.sum(axis=-1, keepdims=True), dtype=float)
        case _:
            assert_never(tie_break)


@dataclass(frozen=True)
class BallotClasses:
    """The ballot classes of one rule for `m` alternatives."""

    rule: Rule
    class_of: dict[tuple[int, ...], int]  # class of each ranking
    contributions: Scores  # (n_classes, d): what one ballot of each class adds to the total
    # (n_classes,) per ranking: the fewest swaps from it to a ranking of each class
    swaps_of: dict[tuple[int, ...], npt.NDArray[np.int_]]

    @property
    def size(self) -> int:
        return len(self.contributions)

    def of(self, rankings: Profile) -> npt.NDArray[np.int_]:
        """Class of each ranking."""
        return np.array([self.class_of[tuple(r)] for r in rankings.tolist()], dtype=int)

    def count(self, ballots: npt.ArrayLike) -> npt.NDArray[np.int_]:
        """(n_classes,): how many of the ballots (class indices) are in each class."""
        return np.bincount(np.asarray(ballots), minlength=self.size)

    def swaps(self, rankings: Profile) -> npt.NDArray[np.int_]:
        """(n, n_classes): the fewest adjacent swaps from each ranking to a ranking of each class."""
        return np.array([self.swaps_of[tuple(r)] for r in rankings.tolist()], dtype=int)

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
        """Score of every alternative when class b holds `counts[..., b]` ballots."""
        return self.tally(np.asarray(counts, dtype=float) @ self.contributions)

    def scores_with_one_more(self, counts: npt.ArrayLike) -> Scores:
        """(..., n_classes, m): the scores when one more ballot of class b is added to `counts`."""
        totals = np.asarray(counts, dtype=float) @ self.contributions
        return self.tally(totals[..., None, :] + self.contributions)

    def winner(
        self, counts: npt.ArrayLike, tie_break: TieBreak = "lex", rng: RNGLike = None
    ) -> int:
        """Winner when class b holds `counts[b]` ballots, breaking a tie for first by `tie_break`.

        - `"lex"`: the lowest index; `"random"`: a uniform draw from `rng`, which it then needs.
        """
        s = self.scores(counts)
        best = np.flatnonzero(s == s.max())
        match tie_break:
            case "lex":
                return int(best[0])
            case "random":
                if rng is None:
                    raise ValueError("a random tie-break needs an rng")
                return int(np.random.default_rng(rng).choice(best))
            case _:
                assert_never(tie_break)


@cache
def ballot_classes(rule: Rule, m: int) -> BallotClasses:
    """Group all m! rankings by their contribution under `rule`.

    - classes are numbered in the order their first ranking appears in lexicographic order;
        - so under plurality class a is "a on top", and a ballot class is simply an alternative;
    - also the fewest swaps from every ranking to each class, built once here.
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


def contributions(rankings: Profile, rule: Rule) -> Scores:
    """(n, d): what each ranking adds to the rule's total.

    - positional rules: the score of each alternative's position, so d = m;
    - Copeland: its `pairwise_order` as 0 or 1, so d = m * m.
    """
    m = rankings.shape[1]
    match rule:
        case "plurality":
            per_position = (np.arange(m) < 1).astype(float)
        case "borda":
            per_position = np.arange(m - 1, -1, -1, dtype=float)
        case "veto":
            per_position = (np.arange(m) < m - 1).astype(float)
        case "copeland":
            return pairwise_order(rankings).reshape(len(rankings), -1).astype(float)
        case _:
            assert_never(rule)
    contribution: Scores = per_position[positions(rankings)]
    return contribution


def copeland(totals: Scores) -> Scores:
    """Copeland scores from summed pairwise comparisons (for any leading axes).

    - 1 per pairwise majority win and 1/2 per pairwise tie.
    """
    m = int(np.sqrt(totals.shape[-1]))
    N = totals.reshape(*totals.shape[:-1], m, m)
    NT = np.swapaxes(N, -1, -2)
    return np.asarray((N > NT).sum(axis=-1) + 0.5 * ((N == NT).sum(axis=-1) - 1), dtype=float)
