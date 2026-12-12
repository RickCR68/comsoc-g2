"""Measures over many trials: expected and worst-case regret and Condorcet efficiency.

Input:
    - the rows of `batch.run_cells`, one per trial, with the `metrics.winner_measures` columns.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd


def cvar(x: npt.ArrayLike, alpha: float = 0.95) -> float:
    """Mean of the worst `1 - alpha` share of `x`: a steadier worst case than the max."""
    x = np.sort(np.asarray(x, dtype=float))
    k = max(1, int(np.ceil(round((1 - alpha) * len(x), 9))))
    return float(x[-k:].mean())


def summarise(runs: pd.DataFrame, outcome: str = "final") -> dict[str, float]:
    """Expected and worst-case regret and Condorcet efficiency over runs of `winner_measures`."""
    r = runs[f"{outcome}_regret"]
    has_condorcet, has_weak_condorcet = (
        runs["cw_exists"].astype(bool),
        runs["weak_cw_exists"].astype(bool),
    )
    return {
        "expected_regret": float(r.mean()),
        "regret_se": float(r.sem()),
        "worst_regret": float(r.max()),
        "regret_cvar95": cvar(r),
        "mean_worst_voter_regret": float(runs[f"{outcome}_worst_voter_regret"].mean()),
        "condorcet_efficiency": float(runs.loc[has_condorcet, f"{outcome}_is_cw"].mean()),
        "weak_condorcet_efficiency": float(
            runs.loc[has_weak_condorcet, f"{outcome}_is_weak_cw"].mean()
        ),
        "p_condorcet_winner": float(has_condorcet.mean()),
        "runs": len(runs),
    }
