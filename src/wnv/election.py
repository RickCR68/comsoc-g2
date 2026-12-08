"""One iterative election on an observation network.

Voters hold integer ballots. Each round, voter i observes neighbour j's current ballot with
probability ``W[i, j]`` and remembers the last ballot of j she saw; then she may change her own.
The election knows nothing about preferences: the caller's ``vote`` function does.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .types import WeightMatrix

Ballots = npt.NDArray[np.int_]

Vote = Callable[[int, Ballots, int], int]
"""``vote(i, seen, own)``: voter i's new ballot, given the ballots she last saw of her
out-neighbours (-1 = never observed) and her own current ballot."""

Stop = Callable[[int, int], bool]
"""``stop(changes, rounds)``: end the election after a round with ``changes`` ballot changes."""


@dataclass
class Election:
    """The course of one election."""

    history: Ballots
    """``(rounds + 1, n)``: the starting ballots, then the ballots after each round."""
    updates: int
    converged: bool

    @property
    def rounds(self) -> int:
        return len(self.history) - 1

    @property
    def ballots(self) -> Ballots:
        last: Ballots = self.history[-1]
        return last


@dataclass
class Adaptive:
    """Stop after ``patience`` quiet rounds; double it after a near false alarm."""

    patience: int
    max_patience: int
    burn_in: int
    quiet: int = 0

    def __call__(self, changes: int, rounds: int) -> bool:
        if changes == 0:
            self.quiet += 1
        else:
            if rounds > self.burn_in and self.quiet >= max(1, self.patience // 2):
                self.patience = min(self.max_patience, 2 * self.patience)
            self.quiet = 0
        return self.quiet >= self.patience and rounds >= self.burn_in


def run_election(
    W: WeightMatrix,
    start: Ballots,
    vote: Vote,
    rng: np.random.Generator,
    *,
    update: str = "sequential",
    order: Ballots | None = None,
    max_rounds: int,
    stop: Stop,
) -> Election:
    """Run rounds until ``stop`` or ``max_rounds``.

    ``update``: ``"simultaneous"`` (everyone observes the start-of-round ballots, then all vote)
    or ``"sequential"`` (one voter at a time in ``order``, default index order, each voter
    observing at her own turn, so later voters may see earlier changes in the same round).
    """
    if update not in ("simultaneous", "sequential"):
        raise ValueError(f"unknown update {update!r}")
    n = len(start)
    turns = np.arange(n) if order is None else order
    out = [np.flatnonzero(W[i] > 0) for i in range(n)]
    ballots = start.copy()
    known = np.full((n, n), -1)  # known[i, j]: the last ballot of j that i observed
    history, updates = [ballots.copy()], 0
    for t in range(max_rounds):
        if update == "simultaneous":
            known = np.where(rng.random((n, n)) < W, ballots[None, :], known)
            nxt = np.array([vote(i, known[i, out[i]], int(ballots[i])) for i in range(n)])
            changes = int((nxt != ballots).sum())
            ballots = nxt
        else:
            changes = 0
            for i in turns:
                known[i] = np.where(rng.random(n) < W[i], ballots, known[i])
                b = vote(i, known[i, out[i]], int(ballots[i]))
                changes += int(b != ballots[i])
                ballots[i] = b
        updates += changes
        history.append(ballots.copy())
        if stop(changes, t + 1):
            return Election(np.array(history), updates, converged=True)
    return Election(np.array(history), updates, converged=False)
