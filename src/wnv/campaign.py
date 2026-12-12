"""One campaign on an observation network: rounds of observing and voting before the election.

Each round:
    - voter i observes neighbour j's current ballot with probability `observation_weights[i, j]` and remembers the last ballot of j she saw;
    - then she may change her own ballot (an integer).

The campaign knows nothing about preferences: the caller's `vote` function does.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from .types import WeightMatrix

Ballots = npt.NDArray[np.int_]
# `sequential`: one voter at a time, each observing at her turn; `simultaneous`: everyone
# observes the start-of-round ballots, then all vote
Update = Literal["sequential", "simultaneous"]

# `vote(i, seen_ballots, own_ballot)`: voter i's new ballot, given the ballots she last saw of her
# out-neighbours (-1 = never observed) and her own current ballot
Vote = Callable[[int, Ballots, int], int]


@dataclass
class Campaign:
    """The course of one campaign."""

    # (rounds + 1, n): the starting ballots, then the ballots after each round
    history: Ballots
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
        """`(rounds, n)`: whether voter i changed her ballot in round t + 1."""
        return np.asarray(self.history[1:] != self.history[:-1])

    @property
    def updates(self) -> int:
        """Ballot changes in all rounds."""
        return int(self.changed.sum())

    @property
    def strategic(self) -> npt.NDArray[np.bool_]:
        """`(rounds, n)`: whether voter i changed to a ballot other than her starting one in round t + 1."""
        return np.asarray(self.changed & (self.history[1:] != self.history[0]))

    @property
    def strategic_changes(self) -> int:
        return int(self.strategic.sum())

    @property
    def last_change(self) -> int:
        """The last round with a ballot change; 0 if nobody ever changed."""
        rounds = np.flatnonzero(self.changed.any(axis=1))
        return int(rounds[-1]) + 1 if len(rounds) else 0


def run_campaign(
    observation_weights: WeightMatrix,
    start: Ballots,
    vote: Vote,
    rng: np.random.Generator,
    *,
    update: Update = "sequential",
    turn_order: Ballots | None = None,
    max_rounds: int,
    quiet_rounds: int,
) -> Campaign:
    """Run rounds until `quiet_rounds` rounds in a row without a ballot change, or `max_rounds`.

    - turns follow `turn_order` (default: index order); under `sequential`, later voters may see earlier changes in the same round.
    """
    if update not in get_args(Update):
        raise ValueError(f"unknown update {update!r}")
    n = len(start)
    if turn_order is None:
        turn_order = np.arange(n)
    out_neighbours = [np.flatnonzero(observation_weights[i] > 0) for i in range(n)]
    ballots = start.copy()
    seen_ballots = np.full((n, n), -1)  # seen_ballots[i, j]: the last ballot of j that i observed
    history = [ballots.copy()]
    quiet = 0
    for _ in range(max_rounds):
        shown_ballots = history[-1] if update == "simultaneous" else ballots
        for i in turn_order:
            seen_ballots[i] = np.where(
                rng.random(n) < observation_weights[i], shown_ballots, seen_ballots[i]
            )
            ballots[i] = vote(i, seen_ballots[i, out_neighbours[i]], int(ballots[i]))
        quiet = 0 if (ballots != history[-1]).any() else quiet + 1
        history.append(ballots.copy())
        if quiet == quiet_rounds:
            return Campaign(np.array(history), converged=True)
    return Campaign(np.array(history), converged=False)
