"""One trial of the model: electorate, weighted network, campaign, election, measures.

The defaults are Tsang & Larson (AAMAS 2016):
    - ported from Tsang's D code via the team's verified Python port (`tl_repro`);
    - the random-number order is kept, so the tests can require identical trials;
    - the voter is `voter.tl_vote`.

Weights:
    - each turn a voter observes each neighbour with probability `observation_weights[i, j]`;
    - with every weight 1 (the default) this is the paper.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from typing import Any, assert_never

import numpy as np

from ..dynamics import campaign, voter
from ..scenario import graphs, profiles, rules, weights
from . import metrics

# re-exported, so callers write `trial.Settings` (the `as` form is how mypy sees a re-export)
from .settings import OPTIONS as OPTIONS  # noqa: PLC0414
from .settings import Settings as Settings  # noqa: PLC0414
from .settings import baseline as baseline  # noqa: PLC0414


@dataclass(frozen=True)
class Trial(metrics.CampaignMeasures):
    """Outcome of one trial: the paper's measures, the course of the campaign and our outcome measures."""

    updates: int
    strategic_changes: int  # ballot changes to a ballot other than the voter's truthful one
    rounds: int
    last_change: int  # the last round with a ballot change (0: nobody changed)
    converged: bool
    # strategic changes whose voter prefers the final winner to her sincere replay's (`None`
    # without `Settings.replay`)
    replays_helped: int | None
    replays_hurt: int | None  # strategic changes whose voter prefers her replay's winner
    winner_measures: dict[str, Any]  # `metrics.winner_measures` of both winners
    # the trial's inputs and course, with `run_trial(..., keep=True)` (else empty)
    extra: dict[str, Any]


@dataclass(frozen=True)
class Setup:
    """Everything a campaign of the trial needs apart from its random draws."""

    trial_settings: Settings
    observation_weights: np.ndarray
    utilities: np.ndarray
    rankings: np.ndarray  # her truthful ranking
    truthful: np.ndarray  # her truthful ballot class
    classes: rules.BallotClasses
    welfare_utilities: np.ndarray


def run_trial(trial_settings: Settings, rng: np.random.Generator, keep: bool = False) -> Trial:
    """Run one trial; in its campaign, voter i observes neighbour j with probability `observation_weights[i, j]` each turn."""
    # every voter acts on the electorate's utilities
    utilities, spatial = electorate(trial_settings, rng)
    network = graphs.make_graph(
        trial_settings.topology,
        trial_settings.n,
        trial_settings.mean_out_degree,
        rng,
        spatial=spatial,
        **trial_settings.topology_params,
    )
    truthful_rankings = profiles.from_utilities(utilities)
    observation_weights = weights.make_weights(
        trial_settings.weighting,
        network,
        rng,
        rankings=truthful_rankings,
        **trial_settings.weighting_params,
    )
    classes = rules.ballot_classes(trial_settings.rule, trial_settings.m)
    truthful = classes.of(truthful_rankings)
    match trial_settings.outcome_utility:  # the utilities every welfare measure uses
        case "paper":
            welfare_utilities = utilities
        case "borda":
            welfare_utilities = profiles.rank_utilities(truthful_rankings)
        case _:
            assert_never(trial_settings.outcome_utility)
    setup = Setup(
        trial_settings,
        observation_weights,
        utilities,
        truthful_rankings,
        truthful,
        classes,
        welfare_utilities,
    )

    start = copy.deepcopy(rng) if trial_settings.replay else None
    run, measured = play(setup, rng)
    helped, hurt = (
        _replays(setup, start, run, measured.winner_final) if start is not None else (None, None)
    )
    extra = (
        {
            "setup": setup,
            "graph": network,
            "spatial": spatial,
            "history": run.history,
        }
        if keep
        else {}
    )
    return Trial(
        **asdict(measured),
        updates=run.updates,
        strategic_changes=run.strategic_changes,
        rounds=run.rounds,
        last_change=run.last_change,
        converged=run.converged,
        replays_helped=helped,
        replays_hurt=hurt,
        winner_measures=metrics.winner_measures(
            welfare_utilities, measured.winner_truthful, measured.winner_final
        ),
        extra=extra,
    )


def play(
    setup: Setup, rng: np.random.Generator, sincere: tuple[int, int] | None = None
) -> tuple[campaign.Campaign, metrics.CampaignMeasures]:
    """One campaign, the elections on its truthful and final ballots, and their metrics.

    - `sincere = (voter, round)` forces her truthful ballot in that round.
    """
    trial_settings, truthful, classes = setup.trial_settings, setup.truthful, setup.classes
    # fixed child streams: the voter's, the turn order's and the tie-break's draws don't depend on
    # the other settings, and the campaign's own draws (from `rng`) on none of them
    voter_rng, turn_order_rng, tie_rng = rng.spawn(3)
    vote = vote_function(setup, voter_rng)
    if sincere is not None:
        who, turn = sincere
        vote = _SincereAt(vote, who, turn, int(truthful[who]))
    run = campaign.run_campaign(
        setup.observation_weights,
        truthful,
        vote,
        rng,
        update=trial_settings.update,
        turn_order=turn_order(trial_settings, turn_order_rng),
        max_rounds=trial_settings.max_rounds,
        quiet_rounds=trial_settings.quiet_rounds,
    )
    ties = None if trial_settings.tie_break == "lex" else tie_rng
    start, final = classes.count(truthful), classes.count(run.ballots)
    return run, metrics.campaign_measures(
        setup.welfare_utilities,
        truthful,
        run.ballots,
        scores_truthful=classes.scores(start),
        scores_final=classes.scores(final),
        winner_truthful=classes.winner(start, ties),
        winner_final=classes.winner(final, ties),
    )


def electorate(
    trial_settings: Settings, rng: np.random.Generator
) -> tuple[np.ndarray, profiles.Spatial | None]:
    """The voters, drawn before the graph as in the D code.

    - their utilities, shaped by `utility_exponent`: by default the paper's `-d**2`, or normalised Borda for other cultures;
    - the spatial positions (spatial culture only).
    """
    if trial_settings.culture == "tl_spatial":
        sp = profiles.tl_spatial(trial_settings.n, trial_settings.m, rng)
        exponent = trial_settings.utility_exponent
        return sp.utilities(2.0 if exponent is None else exponent), sp
    rankings = profiles.make_profile(
        trial_settings.culture,
        trial_settings.n,
        trial_settings.m,
        rng,
        **trial_settings.culture_params,
    )
    exponent = trial_settings.utility_exponent
    return profiles.rank_utilities(rankings, 1.0 if exponent is None else exponent), None


def vote_function(setup: Setup, rng: np.random.Generator) -> campaign.Vote:
    """The voter of `setup.trial_settings`, as `run_campaign` calls it.

    - `rng`: the voter's own stream (the sampled voter draws from it).
    """
    trial_settings, utilities, classes = setup.trial_settings, setup.utilities, setup.classes
    voter_settings = voter.VoterSettings(
        n=trial_settings.n,
        counts_own_ballot=trial_settings.counts_own_ballot,
        poll_smoothing=trial_settings.poll_smoothing,
        switch_threshold=trial_settings.switch_threshold,
        tie_break=trial_settings.tie_break,
    )
    scenarios: voter.Scenarios
    memo: dict[tuple[bytes, bytes], np.ndarray] | None
    match trial_settings.voter_type:
        case "tl":
            ballots = [
                partial(
                    voter.tl_vote,
                    own_utilities=utilities[i],
                    voter_settings=voter_settings,
                    truthful=int(setup.truthful[i]),
                    weighs_near_ties=trial_settings.weighs_near_ties,
                )
                for i in range(trial_settings.n)
            ]
            return partial(_ballot_of, ballots=ballots)
        case "sampled":
            scenarios = partial(
                voter.sampled, scenario_count=trial_settings.scenario_count, rng=rng
            )
            memo = {} if trial_settings.resample == "per_information" else None
        case "exact":
            # the exact voter's outcomes depend only on the view, so they are always reused
            scenarios, memo = voter.exact, {}
        case _:
            assert_never(trial_settings.voter_type)
    swaps = classes.swaps(setup.rankings)  # her cost of each ballot
    ballots = [
        partial(
            voter.best_response,
            own_utilities=utilities[i],
            voter_settings=voter_settings,
            classes=classes,
            scenarios=scenarios,
            memo=memo,
            cost=swaps[i],
        )
        for i in range(trial_settings.n)
    ]
    return partial(_ballot_of, ballots=ballots)


def turn_order(trial_settings: Settings, rng: np.random.Generator) -> np.ndarray:
    """The sequential turn order; a random one is drawn from `rng`."""
    match trial_settings.turn_order:
        case "index":
            return np.arange(trial_settings.n)
        case "random":
            return rng.permutation(trial_settings.n)
        case _:
            assert_never(trial_settings.turn_order)


@dataclass
class _SincereAt:
    """`vote`, except that voter `who` casts `ballot` at her `turn`-th turn (1-based).

    - she is still asked, so the voter's own random draws stay as in the actual campaign.
    """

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
    """`(helped, hurt)`: how many strategic changes of `run` helped or hurt their voter.

    - each is replayed from the same random state `start`, with that voter sincere at that turn;
    - she compares her utility of the two winners.
    """
    helped = hurt = 0
    for t, i in np.argwhere(run.strategic):
        _, replay = play(setup, copy.deepcopy(start), sincere=(int(i), int(t) + 1))
        own_utilities = setup.utilities[i]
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
    """Voter i's new ballot from her own ballot function, in the form `run_campaign` calls."""
    return ballots[i](seen_ballots, own_ballot)
