"""Edge weights: how *often* a voter observes each neighbour.

A weight scheme turns a topology into a weight matrix ``W`` with ``W[i, j]`` the per-round
probability that voter ``i`` observes voter ``j``'s ballot (see :mod:`wnv.types`). Every
scheme has the signature ``f(G, rng, **params) -> W``.

Why these schemes (details and references in ``docs/report/edge_weights.tex``)
-------------------------------------------------------------------------------
The observation process is the same mathematical object as **transmission** in network
epidemics and the **independent cascade** model of information diffusion: each round, each
arc independently "fires" with its own probability. The schemes below are the standard ways
those literatures generate such probabilities:

* ``constant``       homogeneous baseline; ``p = 1`` is the unweighted model of Tsang & Larson.
* ``beta``           i.i.d. heterogeneous weights with the *mean* and the *heterogeneity*
                     controlled separately (convenient for sensitivity analysis).
* ``contact_rate``   epidemic derivation: heavy-tailed contact intensities ``s_ij`` turned
                     into probabilities via ``1 - exp(-rate * s_ij)`` (transmissibility).
* ``overlap``        structural tie strength: weights grow with neighbourhood overlap
                     ("strength of weak ties", Granovetter; Onnela et al.).
* ``attention``      limited attention: each voter spreads a fixed budget over its neighbours,
                     ``w_ij = budget / deg(i)`` (the "weighted cascade" of Kempe et al.).
                     Gives *asymmetric* weights on bidirectional edges.
* ``homophily``      weights grow with preference similarity (McPherson et al.).

Two quantities are worth keeping fixed when comparing schemes: the mean degree (done in
:mod:`wnv.graphs`) and the mean weight (:func:`calibrate_mean`). Their product is the expected
number of ballots a voter observes per round.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import networkx as nx
import numpy as np
import numpy.typing as npt

from .types import Profile, RNGLike, WeightMatrix, as_rng

W_MIN = 1e-3
"""Smallest weight on an existing edge, so that every edge stays observable."""


# ---------------------------------------------------------------------- helpers


def edge_array(G: nx.Graph) -> npt.NDArray[np.int_]:
    """Undirected edges as an ``(E, 2)`` integer array with ``i < j``."""
    e = np.array(G.edges(), dtype=int).reshape(-1, 2)
    return np.sort(e, axis=1)


def _from_edges(
    n: int, edges: npt.NDArray[np.int_], w_ij: npt.ArrayLike, w_ji: npt.ArrayLike | None = None
) -> WeightMatrix:
    """Build ``W`` from per-edge values (``w_ji = w_ij`` when not given)."""
    W = np.zeros((n, n))
    w_ij = np.clip(np.asarray(w_ij, dtype=float), W_MIN, 1.0)
    w_ji = w_ij if w_ji is None else np.clip(np.asarray(w_ji, dtype=float), W_MIN, 1.0)
    W[edges[:, 0], edges[:, 1]] = w_ij
    W[edges[:, 1], edges[:, 0]] = w_ji
    return W


def _per_arc(
    rng: np.random.Generator, size: int, symmetric: bool, draw: Callable[[int], np.ndarray]
) -> tuple[np.ndarray, np.ndarray | None]:
    """Draw one value per edge (symmetric) or one per direction (asymmetric)."""
    a = draw(size)
    return a, (None if symmetric else draw(size))


def calibrate_mean(W: WeightMatrix, target: float, iters: int = 50) -> WeightMatrix:
    """Rescale the edge weights so that their mean equals ``target``.

    Multiplicative rescaling keeps the *shape* of the distribution (which edges are strong),
    so schemes can be compared at equal mean weight. Values are clipped to ``[W_MIN, 1]``,
    which is why the scaling is iterated.
    """
    if not 0 < target <= 1:
        raise ValueError("target mean weight must be in (0, 1]")
    mask = W > 0
    w = W[mask].copy()
    for _ in range(iters):
        w = np.clip(w * target / w.mean(), W_MIN, 1.0)
        if abs(w.mean() - target) < 1e-9:
            break
    out = np.zeros_like(W)
    out[mask] = w
    return out


# ---------------------------------------------------------------------- schemes


def constant(G: nx.Graph, rng: RNGLike = None, p: float = 1.0) -> WeightMatrix:
    """Every arc has the same probability ``p``.

    ``p = 1`` recovers an unweighted network (every neighbour is observed every round).
    """
    e = edge_array(G)
    return _from_edges(G.number_of_nodes(), e, np.full(len(e), p))


def beta(
    G: nx.Graph,
    rng: RNGLike = None,
    mean: float = 0.5,
    concentration: float = 4.0,
    symmetric: bool = True,
) -> WeightMatrix:
    """I.i.d. ``Beta(mean * c, (1 - mean) * c)`` weights, ``c = concentration``.

    The mean is ``mean`` and the variance is ``mean (1 - mean) / (c + 1)``: a large
    concentration means near-homogeneous weights, ``c = 2`` with ``mean = 0.5`` is uniform on
    [0, 1], and a small ``c`` pushes weights towards 0 and 1 (a mix of strong and absent ties).
    With ``symmetric=False`` the two directions of an edge are drawn independently.
    """
    rng = as_rng(rng)
    if not 0 < mean < 1 or concentration <= 0:
        raise ValueError("need 0 < mean < 1 and concentration > 0")
    a, b = mean * concentration, (1 - mean) * concentration
    e = edge_array(G)
    w_ij, w_ji = _per_arc(rng, len(e), symmetric, lambda k: rng.beta(a, b, size=k))
    return _from_edges(G.number_of_nodes(), e, w_ij, w_ji)


def contact_rate(
    G: nx.Graph,
    rng: RNGLike = None,
    rate: float = 0.7,
    sigma: float = 1.0,
    symmetric: bool = True,
) -> WeightMatrix:
    """Epidemic-style weights: ``w = 1 - exp(-rate * s)`` with log-normal contact intensity ``s``.

    In continuous-time epidemic models a contact with intensity ``s`` that transmits at rate
    ``rate`` per unit of contact succeeds within one period with probability
    ``1 - exp(-rate * s)`` (the transmissibility of Newman 2002). Intensities ``s`` are
    log-normal with mean 1 and log-standard-deviation ``sigma``, since empirical tie strengths
    (e.g. call volumes) are broad and right-skewed (Onnela et al. 2007). ``sigma = 0`` gives a
    constant weight ``1 - exp(-rate)``.
    """
    rng = as_rng(rng)
    e = edge_array(G)

    def draw(k: int) -> np.ndarray:
        s = rng.lognormal(mean=-(sigma**2) / 2, sigma=sigma, size=k)  # E[s] = 1
        return 1.0 - np.exp(-rate * s)

    w_ij, w_ji = _per_arc(rng, len(e), symmetric, draw)
    return _from_edges(G.number_of_nodes(), e, w_ij, w_ji)


def overlap(G: nx.Graph, rng: RNGLike = None, floor: float = 0.1) -> WeightMatrix:
    """Structural tie strength from the neighbourhood overlap of Onnela et al. (2007).

    ``O_ij = c_ij / ((k_i - 1) + (k_j - 1) - c_ij)`` with ``c_ij`` the number of common
    neighbours, and ``w_ij = floor + (1 - floor) * O_ij``. Ties inside dense groups are
    strong and bridges between groups are weak (Granovetter 1973). Deterministic given ``G``.
    """
    A = nx.to_scipy_sparse_array(G, nodelist=range(G.number_of_nodes()), format="csr")
    common = (A @ A).toarray()  # common[i, j] = number of shared neighbours
    deg = np.asarray(A.sum(axis=1)).ravel()
    e = edge_array(G)
    i, j = e[:, 0], e[:, 1]
    c = common[i, j]
    denom = (deg[i] - 1) + (deg[j] - 1) - c
    ovl = np.divide(c, denom, out=np.zeros_like(c, dtype=float), where=denom > 0)
    return _from_edges(G.number_of_nodes(), e, floor + (1 - floor) * ovl)


def attention(G: nx.Graph, rng: RNGLike = None, budget: float = 2.0) -> WeightMatrix:
    """Limited attention: ``W[i, j] = min(1, budget / deg(i))``.

    Each voter observes ``budget`` neighbours per round in expectation, however many it has,
    so a hub observes each of its neighbours rarely while a leaf observes its hub often. This
    is the "weighted cascade" of Kempe et al. (2003), seen from the observer's side, and gives
    asymmetric weights on bidirectional edges.
    """
    e = edge_array(G)
    deg = np.array([d for _, d in sorted(G.degree())], dtype=float)
    i, j = e[:, 0], e[:, 1]
    return _from_edges(G.number_of_nodes(), e, budget / deg[i], budget / deg[j])


def homophily(
    G: nx.Graph,
    rng: RNGLike = None,
    profile: Profile | None = None,
    base: float = 1.0,
    strength: float = 1.0,
) -> WeightMatrix:
    """Weights grow with preference similarity: ``w_ij = base * sim_ij ** strength``.

    ``sim_ij = 1 - KT(i, j) / (m choose 2)`` is one minus the normalised Kendall-tau distance
    between the two voters' rankings. ``strength = 0`` switches homophily off. Tsang & Larson
    (2016) put homophily on edge *existence*; here it acts on tie *strength*, so the two can
    be combined or separated.
    """
    if profile is None:
        raise ValueError("the homophily scheme needs the profile: homophily(G, profile=...)")
    e = edge_array(G)
    sim = 1.0 - kendall_tau_pairs(profile, e) / (profile.shape[1] * (profile.shape[1] - 1) / 2)
    return _from_edges(G.number_of_nodes(), e, base * sim**strength)


def kendall_tau_pairs(profile: Profile, pairs: npt.NDArray[np.int_]) -> npt.NDArray[np.int_]:
    """Kendall-tau (swap) distance between the rankings of each voter pair in ``pairs``."""
    pos = np.argsort(profile, axis=1)  # pos[v, a] = position of alternative a for voter v
    pi, pj = pos[pairs[:, 0]], pos[pairs[:, 1]]  # (E, m)
    si = np.sign(pi[:, :, None] - pi[:, None, :])
    sj = np.sign(pj[:, :, None] - pj[:, None, :])
    return ((si * sj) < 0).sum(axis=(1, 2)) // 2


SCHEMES: dict[str, Callable[..., WeightMatrix]] = {
    "constant": constant,
    "beta": beta,
    "contact_rate": contact_rate,
    "overlap": overlap,
    "attention": attention,
    "homophily": homophily,
}


def make_weights(scheme: str, G: nx.Graph, rng: RNGLike = None, **params: Any) -> WeightMatrix:
    """Build a weight matrix by name, e.g. ``make_weights("beta", G, rng=1, mean=0.3)``."""
    try:
        f = SCHEMES[scheme]
    except KeyError:
        raise ValueError(
            f"unknown weight scheme {scheme!r}; choose from {sorted(SCHEMES)}"
        ) from None
    return f(G, rng, **params)


def describe(W: WeightMatrix) -> dict[str, float]:
    """Summary of a weight matrix: mean, heterogeneity, asymmetry, expected observations."""
    mask = W > 0
    w = W[mask]
    asym = np.abs(W - W.T)[mask]
    return {
        "mean_weight": float(w.mean()),
        "weight_cv": float(w.std() / w.mean()),
        "mean_asymmetry": float(asym.mean()),  # 0 for symmetric schemes
        "reciprocity": reciprocity(W),
        "expected_observations": float(W.sum(axis=1).mean()),  # per voter per round
    }


def reciprocity(W: WeightMatrix) -> float:
    """Correlation between ``w_ij`` and ``w_ji`` over edges (weighted reciprocity).

    1 for symmetric weights, about 0 when the two directions are independent, negative when a
    strong direction tends to pair with a weak one (as under ``attention``). NaN if all
    weights are equal. Analogue for weights of the link reciprocity of Garlaschelli &
    Loffredo (2004).
    """
    i, j = np.nonzero(np.triu(W + W.T, k=1))
    # count both orientations of every edge, so the result does not depend on node labels
    a = np.concatenate([W[i, j], W[j, i]])
    b = np.concatenate([W[j, i], W[i, j]])
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
