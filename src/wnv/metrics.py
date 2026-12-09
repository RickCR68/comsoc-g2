"""Outcome measures: welfare, regret and Condorcet efficiency of a winner.

Everything starts from ``U``, an ``(n, m)`` utility matrix (``U[i, a]`` = utility of voter i for
alternative a): the paper's ``-distance**2``, or :func:`borda_utilities` of a profile.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from .profiles import positions
from .types import Profile

Utilities = npt.NDArray[np.float64]

# ------------------------------------------------------------------- utilities


def utilities(distances: npt.NDArray[np.float64], gamma: float = 1.0) -> Utilities:
    """``u = 1 - distance ** gamma`` for distances in ``[0, 1]``: from
    ``profiles.rank_distances`` (``gamma = 1`` is Borda) or ``profiles.Spatial.distances``
    (``gamma = 2`` is Tsang & Larson's quadratic utility)."""
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    return np.asarray(1.0 - distances**gamma, dtype=float)


def borda_utilities(profile: Profile) -> Utilities:
    """Normalised Borda utilities ``(m - 1 - position) / (m - 1)``: favourite 1, last 0."""
    m = profile.shape[1]
    return np.asarray((m - 1 - positions(profile)) / (m - 1), dtype=float)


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
