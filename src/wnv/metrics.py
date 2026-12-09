"""Outcome measures: welfare, regret and Condorcet efficiency of a winner.

Everything starts from ``U``, an ``(n, m)`` utility matrix (``U[i, a]`` = utility of voter i for
alternative a): the paper's ``-distance**2``, or ``profiles.borda_utilities`` of a profile.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from .rules import BallotClasses
from .types import Utilities


def social_welfare(U: Utilities) -> npt.NDArray[np.float64]:
    """Utilitarian welfare ``SW(a) = sum_i U[i, a]`` of every alternative."""
    return U.sum(axis=0)


# --------------------------------------------------------------------- welfare


def regret(U: Utilities, w: int) -> float:
    """Average utility lost by electing ``w`` instead of the welfare optimum."""
    sw = social_welfare(U)
    return float((sw.max() - sw[w]) / U.shape[0])


def voter_regrets(U: Utilities, w: int) -> npt.NDArray[np.float64]:
    """Each voter's loss from ``w`` compared with their favourite (0 = favourite won)."""
    return U.max(axis=1) - U[:, w]


def _ratio(better: float, worse: float) -> float:
    """``worse / better`` for negative utilities, ``better / worse`` for positive; else NaN."""
    if better < 0 and worse < 0:
        return worse / better
    if better > 0 and worse > 0:
        return better / worse
    return float("nan")


def price_of_honesty(U: Utilities, w_truthful: int, w_final: int) -> float:
    """``SW(truthful) / SW(final)`` (Tsang & Larson 2016); above 1 when strategy helped."""
    sw = social_welfare(U)
    return _ratio(float(sw[w_final]), float(sw[w_truthful]))


def price_of_stability(U: Utilities, w_final: int) -> float:
    """``SW(final) / SW(optimal)`` (Tsang & Larson 2016); 1 = optimal, above 1 worse."""
    sw = social_welfare(U)
    return _ratio(float(sw.max()), float(sw[w_final]))


# ------------------------------------------------------------------- Condorcet


def majority_matrix(U: Utilities) -> npt.NDArray[np.int_]:
    """``M[a, b]`` = number of voters strictly preferring ``a`` to ``b``."""
    return (U[:, :, None] > U[:, None, :]).sum(axis=0)


def condorcet_winner(U: Utilities) -> int:
    """The alternative beating every other by a strict majority, or -1."""
    M = majority_matrix(U)
    winners = np.flatnonzero((M > M.T).sum(axis=1) == U.shape[1] - 1)
    return int(winners[0]) if len(winners) else -1


def weak_condorcet_winners(U: Utilities) -> npt.NDArray[np.int_]:
    """Alternatives that no other beats by a strict majority (pairwise ties allowed)."""
    M = majority_matrix(U)
    return np.flatnonzero(~(M.T > M).any(axis=1))


# ------------------------------------------------------- one election, many runs


def compare(U: Utilities, w_truthful: int, w_final: int) -> dict[str, Any]:
    """Regret and Condorcet measures of the truthful and final winners, and who lost."""
    cw, weak = condorcet_winner(U), weak_condorcet_winners(U)
    out: dict[str, Any] = {"cw_exists": cw >= 0, "weak_cw_exists": len(weak) > 0}
    for name, w in (("truthful", w_truthful), ("final", w_final)):
        out[f"{name}_regret"] = regret(U, w)
        out[f"{name}_worst_voter_regret"] = float(voter_regrets(U, w).max())
        out[f"{name}_is_cw"] = w == cw
        out[f"{name}_is_weak_cw"] = bool(np.isin(w, weak))
    delta = U[:, w_final] - U[:, w_truthful]
    out["share_worse"] = float((delta < 0).mean())
    out["share_better"] = float((delta > 0).mean())
    out["max_loss"] = float(max(0.0, -delta.min()))
    return out


def margin(scores: npt.ArrayLike) -> float:
    """The winner's score minus the runner-up's."""
    top = np.sort(np.asarray(scores, dtype=float))[::-1]
    return float(top[0] - top[1])


def sf_ratio(scores: npt.ArrayLike) -> float:
    """Third-placed over second-placed score (Duverger: 0 is a two-party outcome); nan for fewer
    than three alternatives or a second with no support."""
    top = np.sort(np.asarray(scores, dtype=float))[::-1]
    return float(top[2] / top[1]) if len(top) >= 3 and top[1] > 0 else float("nan")


@dataclass(frozen=True)
class PaperMetrics:
    """The measures Tsang & Larson report, with the winners and the draft's margins."""

    frac_strategic: float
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


def paper(
    U: Utilities,
    classes: BallotClasses,
    truthful: npt.ArrayLike,
    ballots: npt.ArrayLike,
    tie_rng: np.random.Generator | None = None,
) -> PaperMetrics:
    """The paper's measures of the final ballot classes against the truthful ones; ties go to the
    lowest index, or are drawn from ``tie_rng``."""
    truthful, ballots = np.asarray(truthful), np.asarray(ballots)
    start = np.bincount(truthful, minlength=classes.size)
    final = np.bincount(ballots, minlength=classes.size)
    w_truth = classes.winner(start, tie_rng)
    w_final = classes.winner(final, tie_rng)
    return PaperMetrics(
        frac_strategic=float((ballots != truthful).mean()),
        poh=price_of_honesty(U, w_truth, w_final),
        pos=price_of_stability(U, w_final),
        sf_ratio=sf_ratio(classes.scores(final)),
        winner_truthful=w_truth,
        winner_final=w_final,
        winner_optimal=int(np.argmax(social_welfare(U))),
        margin_truthful=margin(classes.scores(start)),
        margin_final=margin(classes.scores(final)),
    )


def cvar(x: npt.ArrayLike, alpha: float = 0.95) -> float:
    """Mean of the worst ``1 - alpha`` share of ``x``: a steadier worst case than the max."""
    x = np.sort(np.asarray(x, dtype=float))
    k = max(1, int(np.ceil(round((1 - alpha) * len(x), 9))))
    return float(x[-k:].mean())


def summarise(runs: pd.DataFrame, outcome: str = "final") -> dict[str, float]:
    """Expected and worst-case regret and Condorcet efficiency over runs of :func:`compare`."""
    r = runs[f"{outcome}_regret"]
    cw, weak = runs["cw_exists"].astype(bool), runs["weak_cw_exists"].astype(bool)
    return {
        "expected_regret": float(r.mean()),
        "regret_se": float(r.sem()),
        "worst_regret": float(r.max()),
        "regret_cvar95": cvar(r),
        "mean_worst_voter_regret": float(runs[f"{outcome}_worst_voter_regret"].mean()),
        "condorcet_efficiency": float(runs.loc[cw, f"{outcome}_is_cw"].mean()),
        "weak_condorcet_efficiency": float(runs.loc[weak, f"{outcome}_is_weak_cw"].mean()),
        "p_condorcet_winner": float(cw.mean()),
        "runs": len(runs),
    }
