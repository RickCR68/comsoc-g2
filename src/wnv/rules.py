"""Positional scoring rules on ranked ballots, as benchmarks on the true preferences.

Ties go to the lowest index (the paper's convention), or uniformly at random given ``rng``.
"""

from __future__ import annotations

from collections.abc import Callable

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


RULES: dict[str, Callable[[int], Scores]] = {
    "plurality": _plurality,
    "borda": _borda,
    "veto": _veto,
}
"""Score of each position ``0..m-1`` (best first), per rule."""


def scores(ballots: Profile, rule: str = "plurality") -> Scores:
    """Total score of every alternative."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; choose from {sorted(RULES)}")
    return RULES[rule](ballots.shape[1])[positions(ballots)].sum(axis=0)


def winner(ballots: Profile, rule: str = "plurality", rng: RNGLike = None) -> int:
    """Winner under ``rule``; lowest index on ties unless ``rng`` is given."""
    s = scores(ballots, rule)
    best = np.flatnonzero(s == s.max())
    return int(best[0]) if rng is None else int(np.random.default_rng(rng).choice(best))
