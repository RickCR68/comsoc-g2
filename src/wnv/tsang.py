"""Tsang & Larson (AAMAS 2016): the paper's voter, one election, and replication runs.

Ported from Tsang's D code via the team's verified Python port (``tl_repro``), keeping the
random-number order so the tests can require identical trials. Each turn a voter observes each
neighbour with probability ``W[i, j]``; with every weight 1 (the default) this is the paper.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from . import graphs, profiles, weights, welfare
from .ties import poll_ties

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
    topology: str = "tl_er"
    degree: float = 8
    graph_params: dict[str, Any] = field(default_factory=dict)
    """Extra generator parameters, e.g. the paper's exact ones from ``graphs.PAPER_PARAMS``;
    without them the generator derives its parameters from ``degree``."""
    weighting: str = "constant"
    weight_params: dict[str, Any] = field(default_factory=lambda: {"p": 1.0})
    """Scheme and parameters for ``weights.make_weights``; weight 1 everywhere is the paper."""
    update: str = "sequential"  # or "simultaneous"
    ties: str = "lex"
    include_self: bool = True
    smoothing: float = 1.0
    span: int = 100
    stopping: str = "paper"
    """``"paper"``: stop at the first round without changes (at most ``max_rounds``).
    ``"adaptive"``: for weighted runs, where a quiet round can be a false alarm."""
    max_rounds: int = 25
    adaptive_max_rounds: int = 200
    patience: int = 5
    max_patience: int = 100
    burn_in: int = 5
    outcome_utility: str = "paper"
    """Utilities for the outcome measures: ``"paper"`` (-distance**2) or ``"borda"``."""


@dataclass
class Trial:
    """Outcome of one trial: the paper's metrics, the winners and the outcome measures."""

    frac_strategic: float
    updates: int
    rounds: int
    converged: bool
    poh: float
    pos: float
    sf_ratio: float
    winner_truthful: int
    winner_final: int
    winner_optimal: int
    outcomes: dict[str, Any] = field(default_factory=dict)
    """:func:`welfare.compare` of the truthful and final winners."""
    extra: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------- the voter


def ratings(T: np.ndarray, P: np.ndarray, util: np.ndarray, ties: str) -> np.ndarray:
    """Prospective rating of every candidate (Myerson & Weber 1993), ``util[x] = u_x``.

    ``ties``: ``"none"`` (D default, ties only), ``"prob"`` / ``"lex"`` (thesis formulas for
    random / lexicographic tie-breaking, with near-ties), ``"prob_d"`` / ``"lex_d"`` (the D
    code's index conventions).
    """
    m = len(util)
    du = util[:, None] - util[None, :]
    lower = np.arange(m)[:, None] < np.arange(m)[None, :]
    if ties == "none":
        W = T
    elif ties == "prob":
        W = 0.5 * (T + P)
    elif ties == "lex":
        W = np.where(lower, P, T)
    elif ties in ("prob_d", "lex_d"):
        Pd = np.where(lower, P, P.T)
        W = 0.5 * (T + Pd) if ties == "prob_d" else np.where(lower, T, Pd)
    else:
        raise ValueError(ties)
    W = W.copy()
    np.fill_diagonal(W, 0.0)
    return np.asarray((W * du).sum(1), dtype=float)


def paper_vote(seen: np.ndarray, own: int, util: np.ndarray, truthful: int, st: Settings) -> int:
    """The paper's best response to the ballots ``seen`` (-1 = never observed) and its own.

    The poll is smoothed into vote probabilities for the other n - 1 voters; the voter keeps
    its truthful vote unless another candidate has a strictly higher rating.
    """
    m = len(util)
    counts = np.bincount(seen[seen >= 0], minlength=m)
    if st.include_self:
        counts[own] += 1
    T, P = poll_ties(st.n - 1, tuple(int(c) for c in counts), st.smoothing, st.ties != "none")
    R = ratings(T, P, util, st.ties)
    best = truthful
    for c in range(m):
        if R[c] > R[best]:
            best = c
    return best


# -------------------------------------------------------------------- stopping


@dataclass
class _Adaptive:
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


def _stopping(st: Settings) -> tuple[int, Callable[[int, int], bool]]:
    """Round cap and stop test for ``st.stopping``."""
    if st.stopping == "paper":
        return st.max_rounds, lambda changes, rounds: changes == 0
    if st.stopping == "adaptive":
        return st.adaptive_max_rounds, _Adaptive(st.patience, st.max_patience, st.burn_in)
    raise ValueError(f"unknown stopping rule {st.stopping!r}")


# ------------------------------------------------------------------ one trial


def _outcome_utilities(U: np.ndarray, kind: str) -> np.ndarray:
    """The paper's utilities, or Borda utilities of the rankings they induce."""
    if kind == "paper":
        return U
    if kind == "borda":
        return welfare.borda_utilities(profiles.from_utilities(U))
    raise ValueError(f"unknown outcome utility {kind!r}")


def _paper_metrics(U: np.ndarray, truthful: np.ndarray, ballots: np.ndarray) -> dict[str, Any]:
    """Share strategic, PoH, PoS, SF ratio and the winners (lowest index wins ties)."""
    m = U.shape[1]
    w_opt = int(np.argmax(welfare.social_welfare(U)))
    w_truth = int(np.argmax(np.bincount(truthful, minlength=m)))
    w_game = int(np.argmax(np.bincount(ballots, minlength=m)))
    srt = np.sort(np.bincount(ballots, minlength=m))[::-1]
    return {
        "frac_strategic": float((ballots != truthful).mean()),
        "poh": welfare.price_of_honesty(U, w_truth, w_game),
        "pos": welfare.price_of_stability(U, w_game),
        "sf_ratio": float(srt[2] / srt[1]) if m >= 3 and srt[1] > 0 else float("nan"),
        "winner_truthful": w_truth,
        "winner_final": w_game,
        "winner_optimal": w_opt,
    }


def run_trial(st: Settings, rng: np.random.Generator, keep: bool = False) -> Trial:
    """Run one election; each turn voter i observes neighbour j with probability ``W[i, j]``."""
    n, m = st.n, st.m
    candidates = rng.integers(0, st.span, size=m)  # D order: candidates, voters, graph
    positions = rng.integers(0, st.span, size=n)
    by_position = (
        {"positions": positions, "span": st.span} if st.topology in graphs.NEEDS_POSITIONS else {}
    )
    G = graphs.make_graph(st.topology, n, st.degree, rng, **by_position, **st.graph_params)
    U = -((positions[:, None] - candidates[None, :]) ** 2).astype(float)
    by_profile = (
        {"profile": profiles.from_utilities(U)} if st.weighting in weights.NEEDS_PROFILE else {}
    )
    W = weights.make_weights(st.weighting, G, rng, **by_profile, **st.weight_params)
    out = [np.array(sorted(G.successors(i)), dtype=int) for i in range(n)]

    truthful = np.argmax(U, axis=1)
    ballots = truthful.copy()
    known = np.full((n, n), -1)  # known[i, j]: the last ballot of j that i observed

    def vote(i: int) -> int:
        return paper_vote(known[i, out[i]], int(ballots[i]), U[i], int(truthful[i]), st)

    max_rounds, stop = _stopping(st)
    updates, rounds, converged = 0, 0, False
    history = [ballots.copy()]
    for t in range(max_rounds):
        if st.update == "simultaneous":  # everyone observes the same state, then all vote
            known = np.where(rng.random((n, n)) < W, ballots[None, :], known)
            nxt = np.array([vote(i) for i in range(n)])
            changes = int((nxt != ballots).sum())
            ballots = nxt
        else:  # in index order, each voter observing at its own turn
            changes = 0
            for i in range(n):
                known[i] = np.where(rng.random(n) < W[i], ballots, known[i])
                b = vote(i)
                changes += int(b != ballots[i])
                ballots[i] = b
        rounds, updates = t + 1, updates + changes
        history.append(ballots.copy())
        if stop(changes, rounds):
            converged = True
            break

    metrics = _paper_metrics(U, truthful, ballots)
    outcomes = welfare.compare(
        _outcome_utilities(U, st.outcome_utility),
        metrics["winner_truthful"],
        metrics["winner_final"],
    )
    res = Trial(updates=updates, rounds=rounds, converged=converged, outcomes=outcomes, **metrics)
    if keep:
        res.extra = {
            "graph": G,
            "W": W,
            "positions": positions,
            "candidates": candidates,
            "U": U,
            "truthful": truthful,
            "history": np.array(history),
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
    cells: list[tuple[str, Settings]], reps: int, workers: int = 1
) -> list[dict[str, Any]]:
    """Run ``reps`` trials of every ``(label, Settings)`` cell; one dict per trial.

    Seeds depend only on (label, repetition), so results do not depend on ``workers``.
    """
    jobs = [(lab, st, r) for lab, st in cells for r in range(reps)]
    if workers <= 1:
        return [_work(job) for job in jobs]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_work, jobs, chunksize=max(1, len(jobs) // (8 * workers))))
