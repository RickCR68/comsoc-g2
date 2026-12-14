"""Voting profiles, drawn by culture name with `make_profile`.

A profile holds the voters' true rankings:
    - an (n, m) array of alternatives, best first;
    - row i is voter i's ranking.

Three cultures:
    - `tl_spatial`: Tsang & Larson's voters and alternatives (their candidates) at integer positions;
    - `ic`: impartial culture, every ranking equally likely;
    - `mallows`: rankings around a centre, with dispersion `phi` or `norm_phi`.

Also here:
    - utilities from rankings, and rankings from utilities, for the voters and the welfare measures;
    - each ranking's pairwise order, and the swap distances between rankings built on it.

Adding a culture:
    - write `name(n, m, rng, its parameters) -> Profile`;
    - add its name to `Culture` and a case to `make_profile`;
    - add it to docs/MODEL.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, assert_never, get_args

import numpy as np
import numpy.typing as npt

from ..types import Profile, RNGLike, Utilities

Culture = Literal["tl_spatial", "ic", "mallows"]

SPAN = 100  # positions are the integers 0..99, as in the D code (testbed.d, randomgraph.d)


def make_profile(culture: Culture, n: int, m: int, rng: RNGLike = None, **params: Any) -> Profile:
    """Draw a profile by culture name.

    - `params`: the culture's own parameters;
        - any other parameter raises a TypeError.
    """
    if culture not in get_args(Culture):
        raise ValueError(f"unknown culture {culture!r}; choose from {get_args(Culture)}")
    match culture:
        case "tl_spatial":
            return from_utilities(tl_spatial(n, m, rng, **params).utilities())
        case "ic":
            return impartial_culture(n, m, rng, **params)
        case "mallows":
            return mallows(n, m, rng, **params)
        case _:
            assert_never(culture)


def impartial_culture(n: int, m: int, rng: RNGLike = None) -> Profile:
    """Impartial culture: each voter draws a ranking uniformly at random."""
    rng = np.random.default_rng(rng)
    return np.argsort(rng.random((n, m)), axis=1)


def tl_spatial(n: int, m: int, rng: RNGLike = None) -> Spatial:
    """Tsang & Larson's electorate, drawn as in the D code.

    - alternatives first, then voters;
    - each at an integer position drawn uniformly from `0..SPAN-1`.
    """
    rng = np.random.default_rng(rng)
    candidates = rng.integers(0, SPAN, size=m)
    return Spatial(rng.integers(0, SPAN, size=n), candidates)


@dataclass
class Spatial:
    """Tsang & Larson's spatial electorate: integer positions on `0..SPAN-1`."""

    voters: npt.NDArray[np.int_]
    candidates: npt.NDArray[np.int_]

    def utilities(self, utility_exponent: float = 2.0) -> Utilities:
        """(n, m) utilities: minus the distance to the power `utility_exponent`, in position units.

        - `utility_exponent = 2` is Tsang & Larson's minus the squared distance.
        """
        distance = np.abs(self.voters[:, None] - self.candidates[None, :])
        return -(distance**utility_exponent).astype(float)


def mallows(
    n: int,
    m: int,
    rng: RNGLike = None,
    phi: float | None = None,
    norm_phi: float | None = None,
    center: npt.ArrayLike | None = None,
) -> Profile:
    """Mallows rankings around `center` (Doignon et al. 2004).

    - give exactly one dispersion:
        - `phi` in [0, 1]: 0 puts every voter at the centre, 1 is impartial culture;
        - `norm_phi`: the normalised dispersion, see `phi_from_norm_phi`;
    - `center` defaults to the ranking 0, 1, ..., m - 1.
    """
    rng = np.random.default_rng(rng)
    if norm_phi is not None and phi is None:
        phi = phi_from_norm_phi(norm_phi, m)
    elif phi is None or norm_phi is not None:
        raise ValueError("give exactly one of phi or norm_phi")
    if not 0.0 <= phi <= 1.0:
        raise ValueError("phi must be in [0, 1]")
    ref = np.arange(m) if center is None else np.asarray(center, dtype=int)

    # Repeated insertion: item i goes to slot j of the first i items, with weight phi^(i-j).
    pos = np.zeros((n, m), dtype=int)  # pos[v, i] = slot of item i so far
    for i in range(1, m):
        w = phi ** (i - np.arange(i + 1))
        j = rng.choice(i + 1, size=n, p=w / w.sum())[:, None]
        pos[:, :i] += pos[:, :i] >= j
        pos[:, i : i + 1] = j
    return ref[np.argsort(pos, axis=1)]


@lru_cache(maxsize=1024)
def phi_from_norm_phi(norm_phi: float, m: int) -> float:
    """The Mallows `phi` with a given normalised dispersion (Boehmer et al. 2021).

    - `norm_phi` is the expected Kendall-tau distance to the centre;
        - as a share of that distance under impartial culture, `m (m - 1) / 4`;
    - 0 puts every voter at the centre, 1 is impartial culture;
    - found by bisection on `expected_swap_distance`.
    """
    if not 0.0 <= norm_phi <= 1.0:
        raise ValueError("norm_phi must be in [0, 1]")
    if norm_phi in (0.0, 1.0):
        return norm_phi
    target = norm_phi * m * (m - 1) / 4
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if expected_swap_distance(mid, m) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def expected_swap_distance(phi: float, m: int) -> float:
    """Expected Kendall-tau distance to the centre under Mallows with dispersion `phi`."""
    if phi >= 1.0:
        return m * (m - 1) / 4
    total = 0.0
    for i in range(1, m):
        v = np.arange(i + 1)
        p = phi**v
        total += float((v * p).sum() / p.sum())
    return total


def from_utilities(utilities: npt.NDArray[np.float64]) -> Profile:
    """Each voter's ranking by decreasing utility.

    - equal utilities go to the lower-numbered alternative first.
    """
    return np.argsort(-utilities, axis=1, kind="stable")


def positions(rankings: Profile) -> npt.NDArray[np.int_]:
    """`pos[i, a]`: the position of alternative `a` in voter i's ranking (0 is the top)."""
    return np.argsort(rankings, axis=1)


def pairwise_order(rankings: Profile) -> npt.NDArray[np.bool_]:
    """(n, m, m): entry `[k, a, b]` is True if ranking k puts alternative a above b."""
    pos = positions(rankings)
    return pos[:, :, None] < pos[:, None, :]


def swap_distances(x: Profile, y: Profile) -> npt.NDArray[np.int_]:
    """`d[k, l]`: the adjacent swaps that turn ranking `x[k]` into `y[l]` (Kendall tau distance).

    - the number of pairs of alternatives the two rankings order differently.
    """
    i, j = np.triu_indices(x.shape[1], 1)  # each pair once
    above_x, above_y = (pairwise_order(rankings)[:, i, j] for rankings in (x, y))
    return np.asarray((above_x[:, None, :] != above_y[None, :, :]).sum(axis=-1), dtype=int)


def rank_utilities(rankings: Profile, utility_exponent: float = 1.0) -> Utilities:
    """Utilities `1 - (position / (m - 1)) ** utility_exponent` from the rankings.

    - each voter's favourite gets 1, her last choice 0;
    - `utility_exponent = 1` is normalised Borda; a larger one values her lower choices more.
    """
    top = (rankings.shape[1] - 1) ** utility_exponent
    return np.asarray((top - positions(rankings) ** utility_exponent) / top, dtype=float)
