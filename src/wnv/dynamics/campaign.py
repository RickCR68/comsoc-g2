"""One campaign on an observation network: rounds of observing and voting before the election.

Each round:
    - voter i observes neighbour j's current ballot with probability `observation_weights[i, j]` and remembers the last ballot of j she saw;
    - then she may change her own ballot (an integer).

It ends after a settled round: nobody changed, and every voter's last view of each neighbour is that neighbour's current ballot.
    - for a voter whose vote depends only on her view and own ballot, nothing can change after it;
    - with every weight 1 it is the first quiet round, Tsang & Larson's stop.

The campaign knows nothing about preferences: the caller's vote functions, one per voter, do.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from ..types import WeightMatrix

Ballots = npt.NDArray[np.int_]
# `sequential`: one voter at a time, each observing at her turn; `simultaneous`: everyone
# observes the start-of-round ballots, then all vote
Update = Literal["sequential", "simultaneous"]

# `vote(seen_ballots, own_ballot)`: a voter's new ballot, given the ballots she last saw of her
# out-neighbours (-1 = never observed) and her own current ballot
Vote = Callable[[Ballots, int], int]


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
    votes: Sequence[Vote],
    rng: np.random.Generator,
    *,
    update: Update = "sequential",
    turn_order: Ballots | None = None,
    max_rounds: int,
) -> Campaign:
    """Run rounds until a settled round (`converged`), or `max_rounds`.

    - `votes[i]` is voter i's vote function;
    - turns follow `turn_order` (default: index order); under `sequential`, later voters may see earlier changes in the same round.
    """
    n = len(start)
    if turn_order is None:
        turn_order = np.arange(n)
    out_neighbours = [np.flatnonzero(observation_weights[i] > 0) for i in range(n)]
    ballots = start.copy()
    seen_ballots = np.full((n, n), -1)  # seen_ballots[i, j]: the last ballot of j that i observed
    history = [ballots.copy()]
    weights_in_turn_order = observation_weights[turn_order]
    observer, observed_voter = np.nonzero(observation_weights)  # every edge i -> j
    for _ in range(max_rounds):
        shown_ballots = history[-1] if update == "simultaneous" else ballots
        # the whole round's draws at once: row k holds the numbers the k-th turn would draw
        observed = rng.random((n, n)) < weights_in_turn_order
        for i, observes in zip(turn_order, observed, strict=True):
            np.copyto(seen_ballots[i], shown_ballots, where=observes)
            ballots[i] = votes[i](seen_ballots[i, out_neighbours[i]], int(ballots[i]))
        quiet = (ballots == history[-1]).all()
        history.append(ballots.copy())
        if quiet and (seen_ballots[observer, observed_voter] == ballots[observed_voter]).all():
            return Campaign(np.array(history), converged=True)
    return Campaign(np.array(history), converged=False)
