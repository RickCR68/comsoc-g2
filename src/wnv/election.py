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
    converged: bool

    @property
    def rounds(self) -> int:
        return len(self.history) - 1

    @property
    def ballots(self) -> Ballots:
        last: Ballots = self.history[-1]
        return last

    @property
    def changed(self) -> npt.NDArray[np.bool_]:
        """``(rounds, n)``: whether voter i changed her ballot in round t + 1."""
        return np.asarray(self.history[1:] != self.history[:-1])

    @property
    def updates(self) -> int:
        """Ballot changes in all rounds."""
        return int(self.changed.sum())

    @property
    def strategic(self) -> npt.NDArray[np.bool_]:
        """``(rounds, n)``: whether voter i changed to a ballot other than her starting one in
        round t + 1."""
        return np.asarray(self.changed & (self.history[1:] != self.history[0]))

    @property
    def strategic_changes(self) -> int:
        return int(self.strategic.sum())

    @property
    def last_change(self) -> int:
        """The last round with a ballot change; 0 if nobody ever changed."""
        rounds = np.flatnonzero(self.changed.any(axis=1))
        return int(rounds[-1]) + 1 if len(rounds) else 0


@dataclass
class Quiet:
    """Stop after ``needed`` rounds in a row without a ballot change."""

    needed: int
    quiet: int = 0

    def __call__(self, changes: int, rounds: int) -> bool:
        self.quiet = self.quiet + 1 if changes == 0 else 0
        return self.quiet >= self.needed


@dataclass
class Adaptive:
    """Stop after ``patience`` quiet rounds; double it after a near false alarm."""

    patience: int = 5
    max_patience: int = 100
    burn_in: int = 5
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
    history = [ballots.copy()]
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
        history.append(ballots.copy())
        if stop(changes, t + 1):
            return Election(np.array(history), converged=True)
    return Election(np.array(history), converged=False)
