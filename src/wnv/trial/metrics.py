"""Outcome measures: welfare, regret and Condorcet efficiency of a winner.

Everything starts from `utilities`:
    - an (n, m) utility matrix, `utilities[i, a]` the utility of voter i for alternative a;
    - the paper's `-distance**2`, or `profiles.rank_utilities` of a profile.

In order:
    - welfare: social welfare, regret, and the paper's prices of honesty and stability;
    - Condorcet: the majority matrix and the (weak) Condorcet winners;
    - one trial: `winner_measures` (our outcome measures of the two winners), `campaign_measures` (the paper's measures, the draft's margins and the effective number of candidates);
    - many trials: `summarise`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from ..types import Utilities


def social_welfare(utilities: Utilities) -> npt.NDArray[np.float64]:
    """Utilitarian welfare `SW(a) = sum_i utilities[i, a]` of every alternative."""
    return utilities.sum(axis=0)


def regret(utilities: Utilities, winner: int) -> float:
    """Average utility lost by electing `winner` instead of the welfare optimum."""
    welfare = social_welfare(utilities)
    return float((welfare.max() - welfare[winner]) / utilities.shape[0])


def voter_regrets(utilities: Utilities, winner: int) -> npt.NDArray[np.float64]:
    """Each voter's loss from `winner` compared with her favourite (0 = favourite won)."""
    return utilities.max(axis=1) - utilities[:, winner]


def welfare_ratio(better: float, worse: float) -> float:
    """How many times better `better` is than `worse`, for welfare of either sign.

    - negative welfare (the paper's `-distance**2`): `worse / better`;
    - positive welfare (Borda utilities): `better / worse`;
    - nan when the signs differ or one is zero.
    """
    if better < 0 and worse < 0:
        return worse / better
    if better > 0 and worse > 0:
        return better / worse
    return float("nan")


def price_of_honesty(utilities: Utilities, winner_truthful: int, winner_final: int) -> float:
    """How many times better the final winner's welfare is than the truthful one's.

    - `SW(truthful) / SW(final)` for the paper's negative utilities (Tsang & Larson 2016), inverted for positive ones;
    - above 1 when strategy helped.
    """
    welfare = social_welfare(utilities)
    return welfare_ratio(float(welfare[winner_final]), float(welfare[winner_truthful]))


def price_of_stability(utilities: Utilities, winner_final: int) -> float:
    """How many times better the optimal welfare is than the final winner's.

    - `SW(final) / SW(optimal)` for the paper's negative utilities (Tsang & Larson 2016), inverted for positive ones;
    - 1 when the final winner is optimal, above 1 when worse.
    """
    welfare = social_welfare(utilities)
    return welfare_ratio(float(welfare.max()), float(welfare[winner_final]))


def majority_matrix(utilities: Utilities) -> npt.NDArray[np.int_]:
    """`majority[a, b]`: the number of voters strictly preferring `a` to `b`."""
    return (utilities[:, :, None] > utilities[:, None, :]).sum(axis=0)


def condorcet_winner(utilities: Utilities) -> int:
    """The alternative beating every other by a strict majority, or -1."""
    majority = majority_matrix(utilities)
    winners = np.flatnonzero((majority > majority.T).sum(axis=1) == utilities.shape[1] - 1)
    return int(winners[0]) if len(winners) else -1


def weak_condorcet_winners(utilities: Utilities) -> npt.NDArray[np.int_]:
    """Alternatives that no other beats by a strict majority (pairwise ties allowed)."""
    majority = majority_matrix(utilities)
    return np.flatnonzero(~(majority.T > majority).any(axis=1))


def winner_measures(
    utilities: Utilities, winner_truthful: int, winner_final: int
) -> dict[str, Any]:
    """Regret and Condorcet measures of the truthful and final winners, and who lost."""
    condorcet_winner_index = condorcet_winner(utilities)
    weak_condorcet_winner_indices = weak_condorcet_winners(utilities)
    out: dict[str, Any] = {
        "cw_exists": condorcet_winner_index >= 0,
        "weak_cw_exists": len(weak_condorcet_winner_indices) > 0,
    }
    for name, winner in (("truthful", winner_truthful), ("final", winner_final)):
        out[f"{name}_regret"] = regret(utilities, winner)
        out[f"{name}_worst_voter_regret"] = float(voter_regrets(utilities, winner).max())
        out[f"{name}_is_cw"] = winner == condorcet_winner_index
        out[f"{name}_is_weak_cw"] = bool(np.isin(winner, weak_condorcet_winner_indices))
    delta = utilities[:, winner_final] - utilities[:, winner_truthful]
    out["share_worse"] = float((delta < 0).mean())
    out["share_better"] = float((delta > 0).mean())
    out["max_loss"] = float(max(0.0, -delta.min()))
    return out


def margin(scores: npt.ArrayLike) -> float:
    """The winner's score minus the runner-up's."""
    top = np.sort(np.asarray(scores, dtype=float))[::-1]
    return float(top[0] - top[1])


def sf_ratio(scores: npt.ArrayLike) -> float:
    """Third-placed over second-placed score (Duverger: 0 is a two-party outcome).

    - nan for fewer than three alternatives or a second with no support.
    """
    top = np.sort(np.asarray(scores, dtype=float))[::-1]
    return float(top[2] / top[1]) if len(top) >= 3 and top[1] > 0 else float("nan")


def effective_candidates(scores: npt.ArrayLike) -> float:
    """Effective number of candidates: `1 / sum(share**2)` over the score shares (Laakso & Taagepera 1979).

    - 1 when one candidate holds every point, m when all score the same;
    - falls when the field narrows to a few candidates (Duverger), rises when scores even out.
    """
    s = np.asarray(scores, dtype=float)
    share = s / s.sum()
    return float(1 / (share**2).sum())


@dataclass(frozen=True)
class CampaignMeasures:
    """How the campaign changed the election: the measures Tsang & Larson report, with the winners, the draft's margins and the effective number of candidates."""

    frac_strategic: float
    poh: float
    pos: float
    sf_ratio: float
    winner_truthful: int
    winner_final: int
    winner_optimal: int
    # winner's score minus the runner-up's, on the truthful ballots (plurality: votes)
    margin_truthful: float
    margin_final: float  # the same on the final ballots
    effective_truthful: float  # effective number of candidates on the truthful ballots
    effective_final: float  # the same on the final ballots


def campaign_measures(
    utilities: Utilities,
    truthful: npt.ArrayLike,
    ballots: npt.ArrayLike,
    scores_truthful: npt.ArrayLike,
    scores_final: npt.ArrayLike,
    winner_truthful: int,
    winner_final: int,
) -> CampaignMeasures:
    """The paper's measures of the final ballots against the truthful ones.

    - the election's scores and winners come from the caller, so ties are broken there.
    """
    truthful, ballots = np.asarray(truthful), np.asarray(ballots)
    return CampaignMeasures(
        frac_strategic=float((ballots != truthful).mean()),
        poh=price_of_honesty(utilities, winner_truthful, winner_final),
        pos=price_of_stability(utilities, winner_final),
        sf_ratio=sf_ratio(scores_final),
        winner_truthful=winner_truthful,
        winner_final=winner_final,
        winner_optimal=int(np.argmax(social_welfare(utilities))),
        margin_truthful=margin(scores_truthful),
        margin_final=margin(scores_final),
        effective_truthful=effective_candidates(scores_truthful),
        effective_final=effective_candidates(scores_final),
    )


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
