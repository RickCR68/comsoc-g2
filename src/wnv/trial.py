"""Tsang & Larson (AAMAS 2016): their setup, one trial, and replication runs.

Ported from Tsang's D code via the team's verified Python port (``tl_repro``), keeping the
random-number order so the tests can require identical trials; the voter is
:func:`voter.tl_vote`. Each turn a voter observes each neighbour with probability ``W[i, j]``;
with every weight 1 (the default) this is the paper.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from typing import Any, assert_never

import numpy as np

from . import campaign, graphs, metrics, profiles, rules, voter, weights
from .settings import OPTIONS as OPTIONS  # noqa: PLC0414
from .settings import Settings as Settings  # noqa: PLC0414
from .settings import baseline as baseline  # noqa: PLC0414


@dataclass(frozen=True)
class Trial(metrics.CampaignMeasures):
    """Outcome of one trial: the paper's measures, the course of the campaign and our outcome
    measures."""

    updates: int
    strategic_changes: int  # ballot changes to a ballot other than the voter's truthful one
    rounds: int
    last_change: int  # the last round with a ballot change (0: nobody changed)
    converged: bool
    # strategic changes whose voter prefers the final winner to her sincere replay's (`None`
    # without `Settings.replay`)
    replays_helped: int | None
    replays_hurt: int | None  # strategic changes whose voter prefers her replay's winner
    outcomes: dict[str, Any]  # `metrics.winner_measures` of both winners
    # the trial's inputs and course, with `run_trial(..., keep=True)` (else empty)
    extra: dict[str, Any]


@dataclass(frozen=True)
class Setup:
    """Everything a campaign of the trial needs apart from its random draws."""

    st: Settings
    W: np.ndarray
    U: np.ndarray
    rankings: np.ndarray  # her truthful ranking
    truthful: np.ndarray  # her truthful ballot class
    classes: rules.BallotClasses
    welfare_U: np.ndarray


def run_trial(st: Settings, rng: np.random.Generator, keep: bool = False) -> Trial:
    """Run one trial; in its campaign voter i observes neighbour j with probability ``W[i, j]``
    each turn."""
    U, spatial = electorate(st, rng)  # every voter acts on the electorate's utilities
    G = graphs.make_graph(
        st.topology, st.n, st.mean_out_degree, rng, spatial=spatial, **st.topology_params
    )
    truthful_rankings = profiles.from_utilities(U)
    W = weights.make_weights(
        st.weighting, G, rng, rankings=truthful_rankings, **st.weighting_params
    )
    classes = rules.ballot_classes(st.rule, st.m)
    truthful = classes.of(truthful_rankings)
    match st.outcome_utility:  # the utilities every welfare measure uses
        case "paper":
            welfare_U = U
        case "borda":
            welfare_U = profiles.rank_utilities(truthful_rankings)
        case _:
            assert_never(st.outcome_utility)
    setup = Setup(st, W, U, truthful_rankings, truthful, classes, welfare_U)

    start = copy.deepcopy(rng) if st.replay else None
    run, measured = play(setup, rng)
    helped, hurt = (
        _replays(setup, start, run, measured.winner_final) if start is not None else (None, None)
    )
    extra = {"setup": setup, "graph": G, "spatial": spatial, "history": run.history} if keep else {}
    return Trial(
        **asdict(measured),
        updates=run.updates,
        strategic_changes=run.strategic_changes,
        rounds=run.rounds,
        last_change=run.last_change,
        converged=run.converged,
        replays_helped=helped,
        replays_hurt=hurt,
        outcomes=metrics.winner_measures(
            welfare_U, measured.winner_truthful, measured.winner_final
        ),
        extra=extra,
    )


def play(
    setup: Setup, rng: np.random.Generator, sincere: tuple[int, int] | None = None
) -> tuple[campaign.Campaign, metrics.CampaignMeasures]:
    """One campaign, the elections on its truthful and final ballots, and their measures;
    ``sincere = (voter, round)`` forces her truthful ballot in that round."""
    st, truthful, classes = setup.st, setup.truthful, setup.classes
    # fixed child streams: the voter's, the turn order's and the tie-break's draws don't depend on
    # the other settings, and the campaign's own draws (from `rng`) on none of them
    voter_rng, turn_order_rng, tie_rng = rng.spawn(3)
    vote = vote_function(setup, voter_rng)
    if sincere is not None:
        who, turn = sincere
        vote = _SincereAt(vote, who, turn, int(truthful[who]))
    run = campaign.run_campaign(
        setup.W,
        truthful,
        vote,
        rng,
        update=st.update,
        turn_order=turn_order(st, turn_order_rng),
        max_rounds=st.max_rounds,
        quiet_rounds=st.quiet_rounds,
    )
    ties = None if st.tie_break == "lex" else tie_rng
    start, final = classes.count(truthful), classes.count(run.ballots)
    return run, metrics.campaign_measures(
        setup.welfare_U,
        truthful,
        run.ballots,
        scores_truthful=classes.scores(start),
        scores_final=classes.scores(final),
        winner_truthful=classes.winner(start, ties),
        winner_final=classes.winner(final, ties),
    )


def electorate(
    st: Settings, rng: np.random.Generator
) -> tuple[np.ndarray, profiles.Spatial | None]:
    """The voters, drawn before the graph as in the D code: their utilities, shaped by
    ``utility_exponent`` (by default the paper's ``-d**2``, or normalised Borda for other
    cultures), and, for the spatial culture, the positions."""
    exponent = st.utility_exponent
    if st.culture == "tl_spatial":
        sp = profiles.tl_spatial(st.n, st.m, rng)
        return sp.utilities(2.0 if exponent is None else exponent), sp
    rankings = profiles.make_profile(st.culture, st.n, st.m, rng, **st.culture_params)
    return profiles.rank_utilities(rankings, 1.0 if exponent is None else exponent), None


def vote_function(setup: Setup, rng: np.random.Generator) -> campaign.Vote:
    """The voter of ``setup.st``, as ``run_campaign`` calls it; ``rng`` is the voter's own
    stream (the sampled voter draws from it)."""
    st, U, classes = setup.st, setup.U, setup.classes
    voter_settings = voter.VoterSettings(
        n=st.n,
        counts_own_ballot=st.counts_own_ballot,
        poll_smoothing=st.poll_smoothing,
        switch_threshold=st.switch_threshold,
        tie_break=st.tie_break,
    )
    scenarios: voter.Scenarios
    memo: dict[tuple[bytes, bytes], np.ndarray] | None
    match st.voter_type:
        case "tl":
            ballots = [
                partial(
                    voter.tl_vote,
                    own_utilities=U[i],
                    voter_settings=voter_settings,
                    truthful=int(setup.truthful[i]),
                    weighs_near_ties=st.weighs_near_ties,
                )
                for i in range(st.n)
            ]
            return partial(_ballot_of, ballots=ballots)
        case "sampled":
            scenarios = partial(voter.sampled, scenario_count=st.scenario_count, rng=rng)
            memo = {} if st.resample == "per_information" else None
        case "exact":
            # the exact voter's outcomes depend only on the view, so they are always reused
            scenarios, memo = voter.exact, {}
        case _:
            assert_never(st.voter_type)
    swaps = classes.swaps(setup.rankings)  # her cost of each ballot
    ballots = [
        partial(
            voter.best_response,
            own_utilities=U[i],
            voter_settings=voter_settings,
            classes=classes,
            scenarios=scenarios,
            memo=memo,
            cost=swaps[i],
        )
        for i in range(st.n)
    ]
    return partial(_ballot_of, ballots=ballots)


def turn_order(st: Settings, rng: np.random.Generator) -> np.ndarray:
    """The sequential turn order; a random one is drawn from ``rng``."""
    match st.turn_order:
        case "index":
            return np.arange(st.n)
        case "random":
            return rng.permutation(st.n)
        case _:
            assert_never(st.turn_order)


@dataclass
class _SincereAt:
    """``vote``, except that voter ``who`` casts ``ballot`` at her ``turn``-th turn (1-based);
    she is still asked, so the voter's own random draws stay as in the actual campaign."""

    vote: campaign.Vote
    who: int
    turn: int
    ballot: int
    turns_taken: int = 0  # her turns so far

    def __call__(self, i: int, seen_ballots: campaign.Ballots, own_ballot: int) -> int:
        b = self.vote(i, seen_ballots, own_ballot)
        if i != self.who:
            return b
        self.turns_taken += 1
        return self.ballot if self.turns_taken == self.turn else b


def _replays(
    setup: Setup, start: np.random.Generator, run: campaign.Campaign, winner: int
) -> tuple[int, int]:
    """``(helped, hurt)``: replay every strategic change of ``run`` from the same random state
    ``start``, with that voter sincere at that turn, and compare her utility of the winners."""
    helped = hurt = 0
    for t, i in np.argwhere(run.strategic):
        _, replay = play(setup, copy.deepcopy(start), sincere=(int(i), int(t) + 1))
        own_utilities = setup.U[i]
        helped += int(own_utilities[winner] > own_utilities[replay.winner_final])
        hurt += int(own_utilities[winner] < own_utilities[replay.winner_final])
    return helped, hurt


def _ballot_of(
    i: int,
    seen_ballots: campaign.Ballots,
    own_ballot: int,
    *,
    ballots: Sequence[Callable[[campaign.Ballots, int], int]],
) -> int:
    """Voter i's new ballot from her own ballot function, in the form ``run_campaign`` calls."""
    return ballots[i](seen_ballots, own_ballot)
