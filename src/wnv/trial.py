"""One trial of the model: electorate, weighted network, iterative election, measures.

The defaults are Tsang & Larson (AAMAS 2016), ported from Tsang's D code via the team's
verified Python port (``tl_repro``), keeping the random-number order so the tests can require
identical trials; the voter is :func:`voter.tl_vote`. Each turn a voter observes each neighbour
with probability ``W[i, j]``; with every weight 1 (the default) this is the paper.
"""

from __future__ import annotations

import copy
from collections.abc import Collection
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Any, assert_never, get_args

import numpy as np

from . import election, graphs, metrics, profiles, rules, voter, weights
from .voter import TieBreak, Voter  # the field `Settings.voter` hides the module there

PAPER_TABLE1: dict[tuple[str, str], tuple[float, float, float, float]] = {
    ("ER", "seq/lex"): (0.268, 57.9, 1.2312, 1.0795),
    ("ER", "seq/prob"): (0.267, 57.2, 1.2287, 1.0776),
    ("ER", "sim/lex"): (0.277, 78.6, 1.2523, 1.0689),
    ("BA", "seq/lex"): (0.243, 44.9, 1.2128, 1.0866),
    ("BA", "seq/prob"): (0.235, 43.3, 1.2133, 1.1002),
    ("BA", "sim/lex"): (0.252, 68.6, 1.2149, 1.0885),
}
"""The paper's Table 1 (m = 4): share strategic, updates, PoH, PoS."""


@dataclass(frozen=True)
class Settings:
    """One cell of the design; unknown option values are rejected when it is created, and it
    cannot change afterwards (use ``dataclasses.replace``)."""

    n: int = 169
    m: int = 4
    culture: profiles.Culture = "tl_spatial"
    """``"tl_spatial"`` (the paper's voters and candidates on ``0..99``) or a
    ``profiles.make_profile`` culture, whose voters get utilities from their rankings."""
    culture_params: dict[str, Any] = field(default_factory=dict)
    gamma: float | None = None
    """Utility shape: ``-d**gamma`` for ``tl_spatial`` (d the distance in position units) and
    ``1 - (position / (m - 1))**gamma`` for other cultures. ``None``: the culture's own, 2 for
    ``tl_spatial`` (the paper's -d**2) and 1 for the others (normalised Borda)."""
    rule: str = "plurality"
    """Voting rule of the election (``rules.RULES``); ballots are its ballot classes."""
    topology: graphs.Topology = "tl_er"
    degree: float = 8
    graph_params: dict[str, Any] = field(default_factory=dict)
    """Extra generator parameters, e.g. the paper's exact ones from ``graphs.PAPER_PARAMS``;
    without them the generator derives its parameters from ``degree``."""
    weighting: weights.Scheme = "constant"
    weight_params: dict[str, Any] = field(default_factory=lambda: {"p": 1.0})
    """Scheme and parameters for ``weights.make_weights``; weight 1 everywhere is the paper."""
    update: str = "sequential"
    """``"sequential"`` (one voter at a time) or ``"simultaneous"``."""
    order: str = "index"
    """Sequential turn order: ``"index"`` (the paper) or ``"random"`` (drawn once per run)."""
    voter: Voter = "tl"
    """``"tl"`` (Tsang & Larson's voter, plurality only), or our best response, ``"sampled"``
    or ``"exact"`` (the fields below up to ``tie_break``)."""
    samples: int = 100
    """Sampled profiles per vote of the sampled voter."""
    resample: str = "per_turn"
    """The sampled voter draws new profiles at every vote (``"per_turn"``), or once per view,
    so the same information always gives the same vote (``"per_information"``)."""
    tie_break: TieBreak = "lex"
    """How the election breaks a tie for first: ``"lex"`` (lowest index, the paper) or
    ``"random"`` (uniformly among the tied); both voters know it."""
    near_ties: bool = True
    """The ``"tl"`` voter also weighs near ties, by the thesis's formula for ``tie_break``;
    ``False`` weighs ties only, as the D code does by default."""
    include_self: bool = True
    """Count the voter's own current ballot in her poll (both voters; the paper does)."""
    smoothing: float = 1.0
    """Poll smoothing: +``smoothing`` per candidate (the paper); our voter spreads
    ``smoothing * m`` over the ballot classes."""
    switch_threshold: float = 0.0
    """A voter switches only for a gain above this share of her utility range (0: any gain,
    the paper)."""
    stopping: str = "paper"
    """``"paper"``: stop after ``quiet_rounds`` rounds in a row without changes (at most
    ``max_rounds``). ``"adaptive"``: :class:`election.Adaptive` (at most
    ``ADAPTIVE_MAX_ROUNDS``), for weighted runs, where a quiet round can be a false alarm."""
    quiet_rounds: int = 1
    """1 in the paper; more lets late observations of earlier changes still count."""
    max_rounds: int = 25
    outcome_utility: str = "paper"
    """Utilities of every welfare measure (PoH, PoS, regret, Condorcet): ``"paper"`` (the
    voters' own, so they follow ``gamma``) or ``"borda"`` (normalised Borda utilities of the
    true rankings)."""
    replay: bool = False
    """Replay every strategic change with that voter sincere at that turn (one more election
    per change)."""

    def __post_init__(self) -> None:
        for name, allowed in OPTIONS.items():
            value = getattr(self, name)
            if value not in allowed:
                raise ValueError(f"unknown {name} {value!r}; choose from {sorted(allowed)}")
        if self.gamma is not None and self.gamma <= 0:
            raise ValueError("gamma must be positive")


def baseline(**changes: Any) -> Settings:
    """Our model's main setup, with ``changes`` to any field: 100 voters on a small-world graph
    with 600 links, every weight 0.5, our sampled best response reusing its samples per view,
    a random turn order, and a stop after 20 rounds in a row without changes (at most 300)."""
    setup: dict[str, Any] = {
        "n": 100,
        "topology": "ws",
        "degree": 6,
        "weight_params": {"p": 0.5},
        "voter": "sampled",
        "resample": "per_information",
        "order": "random",
        "quiet_rounds": 20,
        "max_rounds": 300,
    }
    return Settings(**(setup | changes))


@dataclass(frozen=True)
class Trial(metrics.PaperMetrics):
    """Outcome of one trial: the paper's measures, the course of the election and our outcome
    measures."""

    updates: int
    strategic_changes: int
    """Ballot changes to a ballot other than the voter's truthful one."""
    rounds: int
    last_change: int
    """The last round with a ballot change (0: nobody changed)."""
    converged: bool
    replays_helped: int | None = None
    """Strategic changes whose voter prefers the final winner to her sincere replay's (``None``
    without ``Settings.replay``)."""
    replays_hurt: int | None = None
    """Strategic changes whose voter prefers her sincere replay's winner."""
    outcomes: dict[str, Any] = field(default_factory=dict)
    """:func:`metrics.compare` of the truthful and final winners."""
    extra: dict[str, Any] = field(default_factory=dict)
    """The trial's inputs and course, with ``run_trial(..., keep=True)``."""


# -------------------------------------------------------------------- stopping


ADAPTIVE_MAX_ROUNDS = 200
"""Round cap of the adaptive stopping rule."""


def _stopping(st: Settings) -> tuple[int, election.Stop]:
    """Round cap and stop test for ``st.stopping``."""
    if st.stopping == "paper":
        return st.max_rounds, election.Quiet(st.quiet_rounds)
    return ADAPTIVE_MAX_ROUNDS, election.Adaptive()


# ------------------------------------------------------------------ one trial


def turn_order(st: Settings, rng: np.random.Generator) -> np.ndarray:
    """The sequential turn order; a random one comes from a child stream, so the draws of the
    election itself are the same in either order."""
    if st.order == "index":
        return np.arange(st.n)
    return rng.spawn(1)[0].permutation(st.n)


def _electorate(
    st: Settings, rng: np.random.Generator
) -> tuple[np.ndarray, profiles.Spatial | None]:
    """The voters, drawn before the graph as in the D code: their utilities, shaped by
    ``st.gamma``, and the spatial positions (spatial culture only)."""
    if st.culture == "tl_spatial":
        sp = profiles.tl_spatial(st.n, st.m, rng)
        return sp.utilities(2.0 if st.gamma is None else st.gamma), sp
    profile = profiles.make_profile(st.culture, st.n, st.m, rng, **st.culture_params)
    return profiles.rank_utilities(profile, 1.0 if st.gamma is None else st.gamma), None


def _welfare_utilities(kind: str, U: np.ndarray) -> np.ndarray:
    """The utilities every welfare measure uses (``Settings.outcome_utility``)."""
    if kind == "paper":
        return U
    return profiles.rank_utilities(profiles.from_utilities(U))


def _tie_rng(st: Settings, rng: np.random.Generator) -> np.random.Generator | None:
    """``None`` (lowest index wins ties) or a child stream for random tie-breaking."""
    if st.tie_break == "lex":
        return None
    return rng.spawn(1)[0]


def _vote_function(setup: Setup, rng: np.random.Generator) -> election.Vote:
    """The voter of ``setup.st``, as ``run_election`` calls it."""
    st, U, classes = setup.st, setup.U, setup.classes
    scenarios: voter.Scenarios
    memo: dict[tuple[bytes, bytes], np.ndarray] | None
    match st.voter:
        case "tl":
            if st.rule != "plurality":
                raise ValueError(f"the T&L voter needs rule 'plurality', not {st.rule!r}")
            return lambda i, seen, own: voter.tl_vote(
                seen,
                own,
                U[i],
                int(setup.truthful[i]),
                n=st.n,
                include_self=st.include_self,
                smoothing=st.smoothing,
                switch_threshold=st.switch_threshold,
                tie_break=st.tie_break,
                near_ties=st.near_ties,
            )
        case "sampled":
            # a child stream: the observation draws stay the same whichever voter runs
            scenarios = partial(voter.sampled, samples=st.samples, rng=rng.spawn(1)[0])
            memo = {} if st.resample == "per_information" else None
        case "exact":
            # the exact voter's outcomes depend only on the view, so they are always reused
            scenarios, memo = voter.exact, {}
        case _:
            assert_never(st.voter)
    return lambda i, seen, own: voter.best_response(
        seen,
        own,
        U[i],
        classes,
        n=st.n,
        tie_break=st.tie_break,
        scenarios=scenarios,
        memo=memo,
        include_self=st.include_self,
        smoothing=st.smoothing,
        switch_threshold=st.switch_threshold,
    )


OPTIONS: dict[str, Collection[str]] = {
    "culture": get_args(profiles.Culture),
    "rule": rules.RULES,
    "topology": get_args(graphs.Topology),
    "weighting": get_args(weights.Scheme),
    "update": ("sequential", "simultaneous"),
    "order": ("index", "random"),
    "voter": get_args(Voter),
    "resample": ("per_turn", "per_information"),
    "tie_break": get_args(TieBreak),
    "stopping": ("paper", "adaptive"),
    "outcome_utility": ("paper", "borda"),
}
"""The values each named option of :class:`Settings` accepts."""


@dataclass(frozen=True)
class Setup:
    """Everything an election of the trial needs apart from its random draws."""

    st: Settings
    W: np.ndarray
    U: np.ndarray
    truthful: np.ndarray
    classes: rules.BallotClasses
    welfare_U: np.ndarray


def _sincere_at(vote: election.Vote, who: int, turn: int, ballot: int) -> election.Vote:
    """``vote``, except that voter ``who`` casts ``ballot`` at her ``turn``-th turn (1-based).
    She is still asked, so the voter's own random draws stay as in the actual election."""
    turns = 0

    def forced(i: int, seen: election.Ballots, own: int) -> int:
        nonlocal turns
        b = vote(i, seen, own)
        if i != who:
            return b
        turns += 1
        return ballot if turns == turn else b

    return forced


def play(
    setup: Setup, rng: np.random.Generator, sincere: tuple[int, int] | None = None
) -> tuple[election.Election, metrics.PaperMetrics]:
    """One election and its metrics; ``sincere = (voter, round)`` forces her truthful ballot
    in that round."""
    st, truthful, classes = setup.st, setup.truthful, setup.classes
    vote = _vote_function(setup, rng)
    if sincere is not None:
        who, turn = sincere
        vote = _sincere_at(vote, who, turn, int(truthful[who]))
    max_rounds, stop = _stopping(st)
    run = election.run_election(
        setup.W,
        truthful,
        vote,
        rng,
        update=st.update,
        order=turn_order(st, rng),
        max_rounds=max_rounds,
        stop=stop,
    )
    tie_rng = _tie_rng(st, rng)
    return run, metrics.paper(setup.welfare_U, classes, truthful, run.ballots, tie_rng)


def _replays(
    setup: Setup, start: np.random.Generator, run: election.Election, winner: int
) -> tuple[int, int]:
    """``(helped, hurt)``: replay every strategic change of ``run`` from the same random state
    ``start``, with that voter sincere at that turn, and compare her utility of the winners."""
    helped = hurt = 0
    for t, i in np.argwhere(run.strategic):
        _, replay = play(setup, copy.deepcopy(start), sincere=(int(i), int(t) + 1))
        u = setup.U[i]
        helped += int(u[winner] > u[replay.winner_final])
        hurt += int(u[winner] < u[replay.winner_final])
    return helped, hurt


def run_trial(st: Settings, rng: np.random.Generator, keep: bool = False) -> Trial:
    """Run one election; each turn voter i observes neighbour j with probability ``W[i, j]``."""
    U, spatial = _electorate(st, rng)
    by_position: dict[str, Any] = (
        {} if spatial is None else {"positions": spatial.voters, "span": spatial.span}
    )
    G = graphs.make_graph(st.topology, st.n, st.degree, rng, **by_position, **st.graph_params)
    truthful_rankings = profiles.from_utilities(U)
    W = weights.make_weights(st.weighting, G, rng, **st.weight_params)
    classes = rules.ballot_classes(st.rule, st.m)
    truthful = classes.of(truthful_rankings)
    welfare_U = _welfare_utilities(st.outcome_utility, U)
    setup = Setup(st, W, U, truthful, classes, welfare_U)

    start = copy.deepcopy(rng) if st.replay else None
    run, measured = play(setup, rng)
    helped, hurt = (
        _replays(setup, start, run, measured.winner_final) if start is not None else (None, None)
    )
    extra = (
        {
            "graph": G,
            "W": W,
            "spatial": spatial,
            "U": U,
            "welfare_U": welfare_U,
            "truthful": truthful,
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
        outcomes=metrics.compare(welfare_U, measured.winner_truthful, measured.winner_final),
        extra=extra,
    )
