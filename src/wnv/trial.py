"""One trial of the model: electorate, weighted network, iterative election, measures.

The defaults are Tsang & Larson (AAMAS 2016), ported from Tsang's D code via the team's verified Python port (``tl_repro``), keeping the
random-number order so the tests can require identical trials; the voter is
:func:`voter.tl_vote`. Each turn a voter observes each neighbour with probability ``W[i, j]``;
with every weight 1 (the default) this is the paper.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Collection
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from . import election, graphs, profiles, rules, voter, weights, welfare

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
    culture: str = "tl_spatial"
    """``"tl_spatial"`` (the paper's voters and candidates on ``[0, span)``) or a
    ``profiles.make_profile`` culture, whose voters get Borda utilities."""
    culture_params: dict[str, Any] = field(default_factory=dict)
    rule: str = "plurality"
    """Voting rule of the election (``rules.RULES``); ballots are its ballot classes."""
    topology: str = "tl_er"
    degree: float = 8
    graph_params: dict[str, Any] = field(default_factory=dict)
    """Extra generator parameters, e.g. the paper's exact ones from ``graphs.PAPER_PARAMS``;
    without them the generator derives its parameters from ``degree``."""
    weighting: str = "constant"
    weight_params: dict[str, Any] = field(default_factory=lambda: {"p": 1.0})
    """Scheme and parameters for ``weights.make_weights``; weight 1 everywhere is the paper."""
    update: str = "sequential"
    """``"sequential"`` (one voter at a time) or ``"simultaneous"``."""
    order: str = "index"
    """Sequential turn order: ``"index"`` (the paper) or ``"random"`` (drawn once per run)."""
    voter: str = "tl"
    """``"tl"`` (Tsang & Larson's voter, plurality only), or our best response, ``"sampled"``
    or ``"exact"`` (the fields below up to ``tie_break``)."""
    gamma: float = 1.0
    """Utilities ``1 - delta**gamma`` for the sampled voter (1: Borda; 2 with spatial voters:
    the paper's quadratic utilities, rescaled)."""
    samples: int = 100
    """Sampled profiles per vote of the sampled voter."""
    resample: str = "per_turn"
    """The sampled voter draws new profiles at every vote (``"per_turn"``), or once per view,
    so the same information always gives the same vote (``"per_information"``)."""
    tie_break: str = "lex"
    """Ties in the election, known to the voters: ``"lex"`` (lowest index) or ``"random"``."""
    ties: str = "lex"
    """The T&L voter's tie formula (see :func:`voter.ratings`)."""
    include_self: bool = True
    """Count the voter's own current ballot in her poll (both voters; the paper does)."""
    smoothing: float = 1.0
    """Poll smoothing: +``smoothing`` per candidate (the paper); our voter spreads
    ``smoothing * m`` over the ballot classes."""
    switch_threshold: float = 0.0
    """A voter switches only for a gain above this share of her utility range (0: any gain,
    the paper)."""
    span: int = 100
    stopping: str = "paper"
    """``"paper"``: stop after ``quiet_rounds`` rounds in a row without changes (at most
    ``max_rounds``). ``"adaptive"``: for weighted runs, where a quiet round can be a false
    alarm."""
    quiet_rounds: int = 1
    """1 in the paper; more lets late observations of earlier changes still count."""
    max_rounds: int = 25
    adaptive_max_rounds: int = 200
    patience: int = 5
    max_patience: int = 100
    burn_in: int = 5
    outcome_utility: str = "paper"
    """Utilities of every welfare measure (PoH, PoS, regret, Condorcet): ``"paper"`` (the
    electorate's: -distance**2, or Borda for ordinal cultures) or ``"borda"`` (Borda utilities
    of the true rankings)."""
    replay: bool = False
    """Replay every strategic change with that voter sincere at that turn (one more election
    per change)."""

    def __post_init__(self) -> None:
        for name, allowed in OPTIONS.items():
            value = getattr(self, name)
            if value not in allowed:
                raise ValueError(f"unknown {name} {value!r}; choose from {sorted(allowed)}")
        if self.voter == "tl" and self.rule != "plurality":
            raise ValueError(f"the T&L voter needs rule 'plurality', not {self.rule!r}")


@dataclass
class Trial:
    """Outcome of one trial: the paper's metrics, the winners and the outcome measures."""

    frac_strategic: float
    updates: int
    strategic_changes: int
    """Ballot changes to a ballot other than the voter's truthful one."""
    rounds: int
    last_change: int
    """The last round with a ballot change (0: nobody changed)."""
    converged: bool
    poh: float
    pos: float
    sf_ratio: float
    winner_truthful: int
    winner_final: int
    winner_optimal: int
    margin_truthful: float
    """Winner's score minus the runner-up's, on the truthful ballots (plurality: votes)."""
    margin_final: float
    """The same on the final ballots."""
    replays_helped: int | None = None
    """Strategic changes whose voter prefers the final winner to her sincere replay's (``None``
    without ``Settings.replay``)."""
    replays_hurt: int | None = None
    """Strategic changes whose voter prefers her sincere replay's winner."""
    outcomes: dict[str, Any] = field(default_factory=dict)
    """:func:`welfare.compare` of the truthful and final winners."""
    extra: dict[str, Any] = field(default_factory=dict)


# -------------------------------------------------------------------- stopping


def _stopping(st: Settings) -> tuple[int, election.Stop]:
    """Round cap and stop test for ``st.stopping``."""
    if st.stopping == "paper":
        return st.max_rounds, election.Quiet(st.quiet_rounds)
    return st.adaptive_max_rounds, election.Adaptive(st.patience, st.max_patience, st.burn_in)


# ------------------------------------------------------------------ one trial


def _turn_order(st: Settings, rng: np.random.Generator) -> np.ndarray:
    """The sequential turn order; a random one comes from a child stream, so the draws of the
    election itself are the same in either order."""
    if st.order == "index":
        return np.arange(st.n)
    return rng.spawn(1)[0].permutation(st.n)


@dataclass
class _Electorate:
    """The voters' preferences and, for the spatial culture, everyone's position."""

    paper_utilities: np.ndarray
    """``-distance**2``, or Borda utilities for other cultures: the T&L voter's utilities, and
    the ones every welfare measure uses."""
    distances: np.ndarray
    """``delta`` in ``[0, 1]`` of every voter to every alternative, for ``1 - delta**gamma``."""
    spatial: profiles.Spatial | None = None

    def positions_for(self, topology: str) -> np.ndarray:
        if self.spatial is None:
            raise ValueError(f"topology {topology!r} needs the spatial culture's positions")
        return self.spatial.voters


def _electorate(st: Settings, rng: np.random.Generator) -> _Electorate:
    """Draw the voters before the graph, as in the D code."""
    if st.culture == "tl_spatial":
        sp = profiles.tl_spatial(st.n, st.m, rng, st.span)
        U = -((sp.voters[:, None] - sp.candidates[None, :]) ** 2).astype(float)
        return _Electorate(U, sp.distances, sp)
    profile = profiles.make_profile(st.culture, st.n, st.m, rng, **st.culture_params)
    return _Electorate(welfare.borda_utilities(profile), profiles.rank_distances(profile))


def _welfare_utilities(kind: str, voters: _Electorate) -> np.ndarray:
    """The utilities every welfare measure uses (``Settings.outcome_utility``)."""
    if kind == "paper":
        return voters.paper_utilities
    return welfare.borda_utilities(profiles.from_utilities(voters.paper_utilities))


def _tie_rng(st: Settings, rng: np.random.Generator) -> np.random.Generator | None:
    """``None`` (lowest index wins ties) or a child stream for random tie-breaking."""
    if st.tie_break == "lex":
        return None
    return rng.spawn(1)[0]


@dataclass(frozen=True)
class _Metrics:
    """The paper's metrics of one election, with the winners and their margins."""

    frac_strategic: float
    poh: float
    pos: float
    sf_ratio: float
    winner_truthful: int
    winner_final: int
    winner_optimal: int
    margin_truthful: float
    margin_final: float


def _paper_metrics(
    U: np.ndarray,
    classes: rules.BallotClasses,
    truthful: np.ndarray,
    ballots: np.ndarray,
    tie_rng: np.random.Generator | None,
) -> _Metrics:
    """Share strategic, PoH, PoS, SF ratio, the winners and their margins."""
    w_opt = int(np.argmax(welfare.social_welfare(U)))
    start = np.bincount(truthful, minlength=classes.size)
    w_truth = classes.winner(start, tie_rng)
    final = np.bincount(ballots, minlength=classes.size)
    w_game = classes.winner(final, tie_rng)
    srt = np.sort(classes.scores(final))[::-1]
    return _Metrics(
        frac_strategic=float((ballots != truthful).mean()),
        poh=welfare.price_of_honesty(U, w_truth, w_game),
        pos=welfare.price_of_stability(U, w_game),
        sf_ratio=float(srt[2] / srt[1]) if len(srt) >= 3 and srt[1] > 0 else float("nan"),
        winner_truthful=w_truth,
        winner_final=w_game,
        winner_optimal=w_opt,
        margin_truthful=_margin(classes.scores(start)),
        margin_final=_margin(srt),
    )


def _margin(scores: np.ndarray) -> float:
    top = np.sort(scores)[::-1]
    return float(top[0] - top[1])


def _tl_vote(setup: _Setup, rng: np.random.Generator) -> election.Vote:
    st, U = setup.st, setup.U
    return lambda i, seen, own: voter.tl_vote(
        seen,
        own,
        U[i],
        int(setup.truthful[i]),
        n=st.n,
        include_self=st.include_self,
        smoothing=st.smoothing,
        switch_threshold=st.switch_threshold,
        ties=st.ties,
    )


def _best_response(setup: _Setup, outcomes: voter.Outcomes) -> election.Vote:
    st, U, classes = setup.st, setup.U, setup.classes
    return lambda i, seen, own: voter.best_response(
        seen,
        own,
        U[i],
        classes,
        include_self=st.include_self,
        smoothing=st.smoothing,
        switch_threshold=st.switch_threshold,
        outcomes=outcomes,
    )


def _sampled_vote(setup: _Setup, rng: np.random.Generator) -> election.Vote:
    st = setup.st
    # a child stream: the observation draws stay the same whichever voter runs
    scenarios = voter.sampled(st.samples, rng.spawn(1)[0])
    outcomes = voter.outcomes(setup.classes, st.n, st.tie_break, scenarios)
    if st.resample == "per_information":
        outcomes = voter.memoised(outcomes)
    return _best_response(setup, outcomes)


def _exact_vote(setup: _Setup, rng: np.random.Generator) -> election.Vote:
    st = setup.st
    # its outcomes depend only on the view, so they are always reused
    outcomes = voter.memoised(voter.outcomes(setup.classes, st.n, st.tie_break, voter.exact))
    return _best_response(setup, outcomes)


@dataclass(frozen=True)
class _Voter:
    utilities: Callable[[Settings, _Electorate], np.ndarray]
    """The utilities she acts on."""
    vote: Callable[[_Setup, np.random.Generator], election.Vote]
    """Her vote, as ``run_election`` calls it, from the trial's setup and random stream."""


def _paper_utilities(st: Settings, voters: _Electorate) -> np.ndarray:
    return voters.paper_utilities


def _gamma_utilities(st: Settings, voters: _Electorate) -> np.ndarray:
    return welfare.utilities(voters.distances, st.gamma)


VOTERS: dict[str, _Voter] = {
    "tl": _Voter(_paper_utilities, _tl_vote),
    "sampled": _Voter(_gamma_utilities, _sampled_vote),
    "exact": _Voter(_gamma_utilities, _exact_vote),
}
"""The voters: Tsang & Larson's (the paper's utilities, plurality only) and our best response,
sampled or exact (utilities ``1 - delta**gamma``)."""


def _voter(st: Settings) -> _Voter:
    return VOTERS[st.voter]


OPTIONS: dict[str, Collection[str]] = {
    "culture": profiles.CULTURES,
    "rule": rules.RULES,
    "topology": graphs.TOPOLOGIES,
    "weighting": weights.SCHEMES,
    "update": ("sequential", "simultaneous"),
    "order": ("index", "random"),
    "voter": VOTERS,
    "resample": ("per_turn", "per_information"),
    "tie_break": ("lex", "random"),
    "ties": ("none", "lex", "prob", "prob_d"),
    "stopping": ("paper", "adaptive"),
    "outcome_utility": ("paper", "borda"),
}
"""The values each named option of :class:`Settings` accepts."""


@dataclass(frozen=True)
class _Setup:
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


def _play(
    setup: _Setup, rng: np.random.Generator, sincere: tuple[int, int] | None = None
) -> tuple[election.Election, _Metrics]:
    """One election and its metrics; ``sincere = (voter, round)`` forces her truthful ballot
    in that round."""
    st, truthful, classes = setup.st, setup.truthful, setup.classes
    vote = _voter(st).vote(setup, rng)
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
        order=_turn_order(st, rng),
        max_rounds=max_rounds,
        stop=stop,
    )
    tie_rng = _tie_rng(st, rng)
    return run, _paper_metrics(setup.welfare_U, classes, truthful, run.ballots, tie_rng)


def _replays(
    setup: _Setup, start: np.random.Generator, run: election.Election, winner: int
) -> tuple[int, int]:
    """``(helped, hurt)``: replay every strategic change of ``run`` from the same random state
    ``start``, with that voter sincere at that turn, and compare her utility of the winners."""
    helped = hurt = 0
    for t, i in np.argwhere(run.strategic):
        _, replay = _play(setup, copy.deepcopy(start), sincere=(int(i), int(t) + 1))
        u = setup.U[i]
        helped += int(u[winner] > u[replay.winner_final])
        hurt += int(u[winner] < u[replay.winner_final])
    return helped, hurt


def run_trial(st: Settings, rng: np.random.Generator, keep: bool = False) -> Trial:
    """Run one election; each turn voter i observes neighbour j with probability ``W[i, j]``."""
    voters = _electorate(st, rng)
    U = _voter(st).utilities(st, voters)
    by_position = (
        {"positions": voters.positions_for(st.topology), "span": st.span}
        if st.topology in graphs.NEEDS_POSITIONS
        else {}
    )
    G = graphs.make_graph(st.topology, st.n, st.degree, rng, **by_position, **st.graph_params)
    truthful_rankings = profiles.from_utilities(U)
    by_profile = {"profile": truthful_rankings} if st.weighting in weights.NEEDS_PROFILE else {}
    W = weights.make_weights(st.weighting, G, rng, **by_profile, **st.weight_params)
    classes = rules.ballot_classes(st.rule, st.m)
    truthful = classes.of(truthful_rankings)
    welfare_U = _welfare_utilities(st.outcome_utility, voters)
    setup = _Setup(st, W, U, truthful, classes, welfare_U)

    start = copy.deepcopy(rng) if st.replay else None
    run, metrics = _play(setup, rng)
    outcomes = welfare.compare(
        welfare_U,
        metrics.winner_truthful,
        metrics.winner_final,
    )
    res = Trial(
        updates=run.updates,
        strategic_changes=run.strategic_changes,
        rounds=run.rounds,
        last_change=run.last_change,
        converged=run.converged,
        outcomes=outcomes,
        **asdict(metrics),
    )
    if start is not None:
        res.replays_helped, res.replays_hurt = _replays(setup, start, run, res.winner_final)
    if keep:
        res.extra = {
            "graph": G,
            "W": W,
            "spatial": voters.spatial,
            "U": U,
            "welfare_U": welfare_U,
            "truthful": truthful,
            "history": run.history,
        }
    return res
