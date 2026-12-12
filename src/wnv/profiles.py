"""Voting profiles, drawn by culture name with `make_profile`.

A profile holds the voters' true rankings:
    - an (n, m) array of alternatives, best first;
    - row i is voter i's ranking.

Three cultures:
    - `tl_spatial`: Tsang & Larson's voters and candidates at integer positions;
    - `ic`: impartial culture, every ranking equally likely;
    - `mallows`: rankings around a centre, with dispersion `phi` or `norm_phi`.

Also here:
    - `mallows_by_block`: one Mallows centre per community;
    - Borda utilities, and rankings from utilities, for the voters and the welfare measures.

Adding a culture:
    - write `name(n, m, rng, its parameters) -> Profile`;
    - add its name to `Culture` and a case to `make_profile`;
    - add it to docs/MODEL.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, assert_never, get_args

import numpy as np
import numpy.typing as npt

from .types import Profile, RNGLike, Utilities

Culture = Literal["tl_spatial", "ic", "mallows"]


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


def tl_spatial(n: int, m: int, rng: RNGLike = None, span: int = 100) -> Spatial:
    """Tsang & Larson's electorate, drawn as in the D code.

    - candidates first, then voters;
    - each at an integer position drawn uniformly from `0..span-1`.
    """
    rng = np.random.default_rng(rng)
    candidates = rng.integers(0, span, size=m)
    return Spatial(rng.integers(0, span, size=n), candidates, span)


@dataclass
class Spatial:
    """Tsang & Larson's spatial electorate: integer positions on `0..span-1`."""

    voters: npt.NDArray[np.int_]
    candidates: npt.NDArray[np.int_]
    span: int

    def utilities(self) -> Utilities:
        """(n, m) Tsang & Larson's utilities: minus the squared distance, in position units."""
        return -((self.voters[:, None] - self.candidates[None, :]) ** 2).astype(float)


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


def mallows_by_block(
    blocks: npt.ArrayLike,
    m: int,
    rng: RNGLike = None,
    norm_phi: float | Sequence[float] = 0.5,
    centers: Sequence[npt.ArrayLike] | None = None,
) -> Profile:
    """Mallows rankings with one centre per block (community).

    - voter i belongs to block `blocks[i]`, numbered from 0;
    - `norm_phi`: one value for all blocks, or one per block;
    - `centers`: one per block, by default drawn uniformly at random.
    """
    rng = np.random.default_rng(rng)
    blocks = np.asarray(blocks, dtype=int)
    if centers is None:
        centers = [rng.permutation(m) for _ in range(blocks.max() + 1)]
    phis = np.broadcast_to(np.asarray(norm_phi, dtype=float), (len(centers),))
    rankings = np.empty((len(blocks), m), dtype=int)
    for b, (p, c) in enumerate(zip(phis, centers, strict=True)):
        idx = np.flatnonzero(blocks == b)
        rankings[idx] = mallows(len(idx), m, rng, norm_phi=float(p), center=c)
    return rankings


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


def swap_distances(x: Profile, y: Profile) -> npt.NDArray[np.int_]:
    """`d[k, l]`: the adjacent swaps that turn ranking `x[k]` into `y[l]` (Kendall tau distance).

    - the number of pairs of alternatives the two rankings order differently.
    """
    m = x.shape[1]
    pairs = np.triu(np.ones((m, m), dtype=bool), 1)
    above_x, above_y = (
        (p[:, :, None] < p[:, None, :])[:, pairs] for p in (positions(x), positions(y))
    )
    return np.asarray((above_x[:, None, :] != above_y[None, :, :]).sum(axis=-1), dtype=int)


def borda_utilities(rankings: Profile) -> Utilities:
    """Normalised Borda utilities: `(m - 1 - position) / (m - 1)`.

    - each voter's favourite gets 1, her last choice 0.
    """
    m = rankings.shape[1]
    return np.asarray((m - 1 - positions(rankings)) / (m - 1), dtype=float)
