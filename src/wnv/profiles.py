"""Voting profiles: the voters' true rankings, an (n, m) array, best alternative first.

Cultures (:func:`make_profile`): impartial culture, Mallows (with mixtures and one centre per
community), spatial (Euclidean, and Tsang & Larson's integer positions, :func:`tl_spatial`); real
data from PrefLib.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .types import Profile, RNGLike, Utilities

# --------------------------------------------------------------- simple cultures


def impartial_culture(n: int, m: int, rng: RNGLike = None) -> Profile:
    """Each voter draws a uniformly random ranking (impartial culture, IC)."""
    rng = np.random.default_rng(rng)
    return np.argsort(rng.random((n, m)), axis=1)


def euclidean(n: int, m: int, rng: RNGLike = None, dim: int = 1) -> Profile:
    """Spatial model: voters and alternatives uniform on ``[0, 1]^dim``, nearest first."""
    rng = np.random.default_rng(rng)
    v, a = rng.random((n, dim)), rng.random((m, dim))
    dist = np.linalg.norm(v[:, None, :] - a[None, :, :], axis=2)
    return np.argsort(dist, axis=1, kind="stable")


@dataclass
class Spatial:
    """Tsang & Larson's spatial electorate: integer positions on ``[0, span)``."""

    voters: npt.NDArray[np.int_]
    candidates: npt.NDArray[np.int_]
    span: int

    @property
    def distances(self) -> npt.NDArray[np.float64]:
        """``(n, m)`` distance of every voter to every candidate, divided by ``span``."""
        return np.abs(self.voters[:, None] - self.candidates[None, :]) / self.span

    @property
    def utilities(self) -> Utilities:
        """``(n, m)`` Tsang & Larson's utilities ``-distance**2``, in position units."""
        return -((self.voters[:, None] - self.candidates[None, :]) ** 2).astype(float)

    @property
    def profile(self) -> Profile:
        """Rankings, nearest first; equal distances go to the lower index first."""
        return np.argsort(self.distances, axis=1, kind="stable")


def tl_spatial(n: int, m: int, rng: RNGLike = None, span: int = 100) -> Spatial:
    """Draw candidates, then voters, uniformly on ``0..span-1`` (the D code's order)."""
    rng = np.random.default_rng(rng)
    candidates = rng.integers(0, span, size=m)
    return Spatial(rng.integers(0, span, size=n), candidates, span)


# ----------------------------------------------------------------------- Mallows


def expected_swap_distance(phi: float, m: int) -> float:
    """Expected Kendall-tau distance to the centre under Mallows(phi)."""
    if phi >= 1.0:
        return m * (m - 1) / 4
    total = 0.0
    for i in range(1, m):
        v = np.arange(i + 1)
        p = phi**v
        total += float((v * p).sum() / p.sum())
    return total


@lru_cache(maxsize=1024)
def phi_from_norm_phi(norm_phi: float, m: int) -> float:
    """Mallows ``phi`` for a normalised dispersion (0 agreement, 1 IC; Boehmer et al. 2021)."""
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


def mallows(
    n: int,
    m: int,
    rng: RNGLike = None,
    phi: float | None = None,
    norm_phi: float | None = None,
    center: npt.ArrayLike | None = None,
) -> Profile:
    """Mallows rankings around ``center``; give ``phi`` or ``norm_phi`` (Doignon et al. 2004)."""
    rng = np.random.default_rng(rng)
    if (phi is None) == (norm_phi is None):
        raise ValueError("give exactly one of phi or norm_phi")
    if norm_phi is not None:
        phi = phi_from_norm_phi(norm_phi, m)
    assert phi is not None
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


def mallows_mixture(
    n: int,
    m: int,
    rng: RNGLike = None,
    norm_phi: float | Sequence[float] = 0.5,
    centers: Sequence[npt.ArrayLike] | None = None,
    weights: Sequence[float] | None = None,
    k: int = 2,
) -> Profile:
    """Mixture of Mallows groups (Murphy & Martin 2003); voters come out grouped, group 0 first."""
    rng = np.random.default_rng(rng)
    if centers is None:
        centers = [rng.permutation(m) for _ in range(k)]
    k = len(centers)
    probs = np.full(k, 1 / k) if weights is None else np.asarray(weights) / np.sum(weights)
    blocks = np.repeat(np.arange(k), rng.multinomial(n, probs))
    return mallows_by_block(blocks, m, rng, norm_phi, centers)


def mallows_by_block(
    blocks: npt.ArrayLike,
    m: int,
    rng: RNGLike = None,
    norm_phi: float | Sequence[float] = 0.5,
    centers: Sequence[npt.ArrayLike] | None = None,
) -> Profile:
    """One Mallows centre (and ``norm_phi``) per block ``0..k-1``: voter i uses ``blocks[i]``."""
    rng = np.random.default_rng(rng)
    blocks = np.asarray(blocks, dtype=int)
    if centers is None:
        centers = [rng.permutation(m) for _ in range(blocks.max() + 1)]
    phis = np.broadcast_to(np.asarray(norm_phi, dtype=float), (len(centers),))
    prof = np.empty((len(blocks), m), dtype=int)
    for b, (p, c) in enumerate(zip(phis, centers, strict=True)):
        idx = np.flatnonzero(blocks == b)
        prof[idx] = mallows(len(idx), m, rng, norm_phi=float(p), center=c)
    return prof


# ----------------------------------------------------------------------- PrefLib


def load_preflib(path: str | Path) -> tuple[Profile, npt.NDArray[np.int_], list[str]]:
    """Read a PrefLib ``.soc`` file: distinct rankings, their counts, alternative names."""
    names: dict[int, str] = {}
    orders: list[list[int]] = []
    counts: list[int] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            key, _, value = line[1:].partition(":")
            key = key.strip().upper()
            if key.startswith("ALTERNATIVE NAME"):
                names[int(key.split()[-1])] = value.strip()
            continue
        count, _, ranking = line.partition(":")
        if "{" in ranking:
            raise ValueError("ties/incomplete orders are not supported; use a .soc file")
        orders.append([int(a) - 1 for a in ranking.split(",")])
        counts.append(int(count))
    m = len(orders[0])
    if any(len(o) != m for o in orders):
        raise ValueError("not all orders are complete")
    return (
        np.array(orders, dtype=int),
        np.array(counts, dtype=int),
        [names.get(a + 1, str(a)) for a in range(m)],
    )


def resample(orders: Profile, counts: npt.ArrayLike, n: int, rng: RNGLike = None) -> Profile:
    """Draw ``n`` voters with replacement from an empirical profile (bootstrap)."""
    rng = np.random.default_rng(rng)
    p = np.asarray(counts, dtype=float)
    idx = rng.choice(len(orders), size=n, p=p / p.sum())
    return orders[idx]


def restrict(profile: Profile, alternatives: Sequence[int]) -> Profile:
    """Keep only ``alternatives``, relabelled ``0..k-1``, in each voter's order."""
    alts = np.asarray(alternatives)
    keep = np.isin(profile, alts)
    kept = profile[keep].reshape(profile.shape[0], len(alts))
    relabel = np.full(profile.max() + 1, -1)
    relabel[alts] = np.arange(len(alts))
    return relabel[kept]


# ------------------------------------------------------------------- utilities


def kendall_tau_pairs(profile: Profile, pairs: npt.NDArray[np.int_]) -> npt.NDArray[np.int_]:
    """Kendall-tau distance between the rankings of each voter pair."""
    pos = positions(profile)
    pi, pj = pos[pairs[:, 0]], pos[pairs[:, 1]]  # (E, m)
    si = np.sign(pi[:, :, None] - pi[:, None, :])
    sj = np.sign(pj[:, :, None] - pj[:, None, :])
    return ((si * sj) < 0).sum(axis=(1, 2)) // 2


def from_utilities(U: npt.NDArray[np.float64]) -> Profile:
    """Rankings by decreasing utility; equal utilities go to the lower index first."""
    return np.argsort(-U, axis=1, kind="stable")


def positions(profile: Profile) -> npt.NDArray[np.int_]:
    """``pos[i, a]`` = position of alternative ``a`` in voter ``i``'s ranking (0 = top)."""
    return np.argsort(profile, axis=1)


def rank_distances(profile: Profile) -> npt.NDArray[np.float64]:
    """``(n, m)`` position of every alternative in each ranking, divided by ``m - 1``."""
    return np.asarray(positions(profile) / (profile.shape[1] - 1), dtype=float)


CULTURES: dict[str, Callable[..., Profile]] = {
    "ic": impartial_culture,
    "mallows": mallows,
    "mallows_mixture": mallows_mixture,
    "euclidean": euclidean,
    "tl_spatial": lambda n, m, rng=None, span=100: tl_spatial(n, m, rng, span).profile,
}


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


def make_profile(culture: str, n: int, m: int, rng: RNGLike = None, **params: Any) -> Profile:
    """Draw a profile by culture name."""
    if culture not in CULTURES:
        raise ValueError(f"unknown culture {culture!r}; choose from {sorted(CULTURES)}")
    return CULTURES[culture](n, m, rng, **params)
