"""Tsang & Larson (AAMAS 2016): their setup, one trial, and replication runs.

Ported from Tsang's D code via the team's verified Python port (``tl_repro``), keeping the
random-number order so the tests can require identical trials; the voter is
:func:`voter.tl_vote`. Each turn a voter observes each neighbour with probability ``W[i, j]``;
with every weight 1 (the default) this is the paper.
"""

from __future__ import annotations

import copy
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import batch, election, graphs, profiles, rules, voter, weights, welfare

PAPER_TABLE1: dict[tuple[str, str], tuple[float, float, float, float]] = {
    ("ER", "seq/lex"): (0.268, 57.9, 1.2312, 1.0795),
    ("ER", "seq/prob"): (0.267, 57.2, 1.2287, 1.0776),
    ("ER", "sim/lex"): (0.277, 78.6, 1.2523, 1.0689),
    ("BA", "seq/lex"): (0.243, 44.9, 1.2128, 1.0866),
    ("BA", "seq/prob"): (0.235, 43.3, 1.2133, 1.1002),
    ("BA", "sim/lex"): (0.252, 68.6, 1.2149, 1.0885),
}
"""The paper's Table 1 (m = 4): share strategic, updates, PoH, PoS."""


@dataclass
class Settings:
    """One cell of the design."""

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
    update: str = "sequential"  # or "simultaneous"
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
    electorate's: -distance**2, or Borda for ordinal cultures), ``"borda"`` (Borda utilities of
    the true rankings) or ``"voter"`` (the utilities the voter acts on)."""
    replay: bool = False
    """Replay every strategic change with that voter sincere at that turn (one more election
    per change)."""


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
    if st.stopping == "adaptive":
        return st.adaptive_max_rounds, election.Adaptive(st.patience, st.max_patience, st.burn_in)
    raise ValueError(f"unknown stopping rule {st.stopping!r}")


# ------------------------------------------------------------------ one trial


def _turn_order(st: Settings, rng: np.random.Generator) -> np.ndarray:
    """The sequential turn order; a random one comes from a child stream, so the draws of the
    election itself are the same in either order."""
    if st.order == "index":
        return np.arange(st.n)
    if st.order == "random":
        return rng.spawn(1)[0].permutation(st.n)
    raise ValueError(f"unknown order {st.order!r}")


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


def _utilities(st: Settings, voters: _Electorate) -> np.ndarray:
    """The T&L voter keeps the paper's utilities; ours has ``1 - delta**gamma``."""
    if st.voter == "tl":
        return voters.paper_utilities
    return welfare.utilities(voters.distances, st.gamma)


def _welfare_utilities(kind: str, voters: _Electorate, U: np.ndarray) -> np.ndarray:
    """The utilities every welfare measure uses (``Settings.outcome_utility``)."""
    if kind == "paper":
        return voters.paper_utilities
    if kind == "borda":
        return welfare.borda_utilities(profiles.from_utilities(voters.paper_utilities))
    if kind == "voter":
        return U
    raise ValueError(f"unknown outcome utility {kind!r}")


def _tie_rng(st: Settings, rng: np.random.Generator) -> np.random.Generator | None:
    """``None`` (lowest index wins ties) or a child stream for random tie-breaking."""
    if st.tie_break == "lex":
        return None
    if st.tie_break == "random":
        return rng.spawn(1)[0]
    raise ValueError(f"unknown tie_break {st.tie_break!r}")


def _paper_metrics(
    U: np.ndarray,
    classes: rules.BallotClasses,
    truthful: np.ndarray,
    ballots: np.ndarray,
    tie_rng: np.random.Generator | None,
) -> dict[str, Any]:
    """Share strategic, PoH, PoS, SF ratio, the winners and their margins."""
    w_opt = int(np.argmax(welfare.social_welfare(U)))
    start = np.bincount(truthful, minlength=classes.size)
    w_truth = classes.winner(start, tie_rng)
    final = np.bincount(ballots, minlength=classes.size)
    w_game = classes.winner(final, tie_rng)
    srt = np.sort(classes.scores(final))[::-1]
    return {
        "frac_strategic": float((ballots != truthful).mean()),
        "poh": welfare.price_of_honesty(U, w_truth, w_game),
        "pos": welfare.price_of_stability(U, w_game),
        "sf_ratio": float(srt[2] / srt[1]) if len(srt) >= 3 and srt[1] > 0 else float("nan"),
        "winner_truthful": w_truth,
        "winner_final": w_game,
        "winner_optimal": w_opt,
        "margin_truthful": _margin(classes.scores(start)),
        "margin_final": _margin(srt),
    }


def _margin(scores: np.ndarray) -> float:
    top = np.sort(scores)[::-1]
    return float(top[0] - top[1])


def _vote_function(
    st: Settings,
    U: np.ndarray,
    truthful: np.ndarray,
    classes: rules.BallotClasses,
    rng: np.random.Generator,
) -> election.Vote:
    """The voter of ``st``, as ``run_election`` calls it."""
    if st.voter == "tl":
        if st.rule != "plurality":
            raise ValueError(f"the T&L voter needs rule 'plurality', not {st.rule!r}")
        return lambda i, seen, own: voter.tl_vote(
            seen,
            own,
            U[i],
            int(truthful[i]),
            n=st.n,
            include_self=st.include_self,
            smoothing=st.smoothing,
            switch_threshold=st.switch_threshold,
            ties=st.ties,
        )
    if st.voter in ("sampled", "exact"):
        if st.resample not in ("per_turn", "per_information"):
            raise ValueError(f"unknown resample {st.resample!r}")
        # the sampled voter draws from a child stream: the observation draws stay voter-independent
        scenarios = (
            voter.exact if st.voter == "exact" else voter.sampled(st.samples, rng.spawn(1)[0])
        )
        # the exact voter's outcomes depend only on the view, so they are always reused
        reuse = st.voter == "exact" or st.resample == "per_information"
        memo: dict[tuple[bytes, bytes], np.ndarray] | None = {} if reuse else None
        return lambda i, seen, own: voter.best_response(
            seen,
            own,
            U[i],
            classes,
            n=st.n,
            include_self=st.include_self,
            smoothing=st.smoothing,
            switch_threshold=st.switch_threshold,
            tie_break=st.tie_break,
            scenarios=scenarios,
            memo=memo,
        )
    raise ValueError(f"unknown voter {st.voter!r}")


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
) -> tuple[election.Election, dict[str, Any]]:
    """One election and its metrics; ``sincere = (voter, round)`` forces her truthful ballot
    in that round."""
    st, truthful, classes = setup.st, setup.truthful, setup.classes
    vote = _vote_function(st, setup.U, truthful, classes, rng)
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
        helped += int(u[winner] > u[replay["winner_final"]])
        hurt += int(u[winner] < u[replay["winner_final"]])
    return helped, hurt


def run_trial(st: Settings, rng: np.random.Generator, keep: bool = False) -> Trial:
    """Run one election; each turn voter i observes neighbour j with probability ``W[i, j]``."""
    voters = _electorate(st, rng)
    U = _utilities(st, voters)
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
    welfare_U = _welfare_utilities(st.outcome_utility, voters, U)
    setup = _Setup(st, W, U, truthful, classes, welfare_U)

    start = copy.deepcopy(rng) if st.replay else None
    run, metrics = _play(setup, rng)
    outcomes = welfare.compare(
        welfare_U,
        metrics["winner_truthful"],
        metrics["winner_final"],
    )
    res = Trial(
        updates=run.updates,
        strategic_changes=run.strategic_changes,
        rounds=run.rounds,
        last_change=run.last_change,
        converged=run.converged,
        outcomes=outcomes,
        **metrics,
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


# ------------------------------------------------------------------ many trials


def _seed(label: str, rep: int) -> np.random.Generator:
    h = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little")
    return np.random.default_rng(np.random.SeedSequence([h, rep]))


def _work(job: tuple[str, Settings, int]) -> dict[str, Any]:
    label, st, rep = job
    r = run_trial(st, _seed(label, rep))
    fields = {k: v for k, v in r.__dict__.items() if k not in ("outcomes", "extra")}
    return {"label": label, "rep": rep, **asdict(st), **fields, **r.outcomes}


def run_cells(
    cells: list[tuple[str, Settings]],
    reps: int,
    workers: int = 1,
    checkpoint: str | Path | None = None,
    progress: bool = False,
) -> list[dict[str, Any]]:
    """Run ``reps`` trials of every ``(label, Settings)`` cell; one dict per trial.

    Seeds depend only on (label, repetition), so results do not depend on ``workers``. With a
    ``checkpoint`` file every finished trial is saved there, and trials already in it are read
    back instead of rerun, so an interrupted batch resumes with the same numbers. ``progress``
    prints the number of trials done and an estimate of the time left.
    """
    jobs = [(lab, st, r) for lab, st in cells for r in range(reps)]
    keys = [batch.job_key(lab, asdict(st), r) for lab, st, r in jobs]
    saved = batch.Checkpoint(checkpoint) if checkpoint is not None else None
    rows: dict[str, dict[str, Any]] = dict(saved.done) if saved else {}
    todo = [(k, job) for k, job in zip(keys, jobs, strict=True) if k not in rows]
    bar = batch.Progress(len(todo)) if progress and todo else None

    def finish(key: str, row: dict[str, Any]) -> None:
        rows[key] = saved.add(key, row) if saved else row
        if bar:
            bar.step()

    if workers <= 1:
        for key, job in todo:
            finish(key, _work(job))
    else:
        with ProcessPoolExecutor(workers) as pool:
            futures = {pool.submit(_work, job): key for key, job in todo}
            for future in as_completed(futures):
                finish(futures[future], future.result())
    return [rows[k] for k in keys]
