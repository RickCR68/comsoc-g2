"""Edge weights: ``W[i, j]`` is the chance that voter i sees voter j's ballot in a round.

Weights live on the arcs of a graph from :func:`wnv.graphs.make_graph`.
Schemes (:func:`make_weights`): constant, beta, attention, homophily.
"""

from __future__ import annotations

from typing import Any, Literal, assert_never, get_args

import networkx as nx
import numpy as np
from scipy.optimize import brentq

from .profiles import swap_distances
from .types import Profile, RNGLike, WeightMatrix

Scheme = Literal["constant", "beta", "attention", "homophily"]
W_MIN = 1e-3
"""Floor on a weight, so a draw that underflows never deletes its arc."""


def make_weights(
    scheme: Scheme, G: nx.Graph, rng: RNGLike = None, rankings: Profile | None = None, **params: Any
) -> WeightMatrix:
    """Build a weight matrix by scheme name; ``rankings`` (the voters' true rankings) only for
    ``homophily``; ``params`` are the scheme's own (any other raises a TypeError)."""
    if scheme not in get_args(Scheme):
        raise ValueError(f"unknown scheme {scheme!r}; choose from {get_args(Scheme)}")
    match scheme:
        case "constant":
            return constant(G, **params)
        case "beta":
            return beta(G, rng, **params)
        case "attention":
            return attention(G, **params)
        case "homophily":
            if rankings is None:
                raise ValueError("homophily needs the voters' rankings")
            return homophily(G, rankings, **params)
        case _:
            assert_never(scheme)


# ---------------------------------------------------------------------- schemes


def constant(G: nx.Graph, p: float = 1.0) -> WeightMatrix:
    """Same probability ``p`` on every arc; ``p = 1`` is the unweighted model."""
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    A: WeightMatrix = nx.to_numpy_array(G, nodelist=range(G.number_of_nodes()), weight=None)
    return p * A


def beta(
    G: nx.Graph,
    rng: RNGLike = None,
    mean: float = 0.5,
    concentration: float = 4.0,
    symmetric: bool = True,
) -> WeightMatrix:
    """I.i.d. Beta weights with mean ``mean``; higher ``concentration`` means more equal weights;
    with ``symmetric``, reciprocal arcs share the draw of the arc from the lower-numbered voter."""
    if not G.is_directed():
        raise ValueError("beta needs a directed graph, as graphs.make_graph returns")
    if not 0 < mean < 1 or concentration <= 0:
        raise ValueError("need 0 < mean < 1 and concentration > 0")
    a, b = mean * concentration, (1 - mean) * concentration
    i, j = np.array(G.edges(), dtype=int).reshape(-1, 2).T
    n = G.number_of_nodes()
    W = np.zeros((n, n))
    W[i, j] = np.maximum(np.random.default_rng(rng).beta(a, b, size=len(i)), W_MIN)
    if symmetric:
        upper = np.triu(W)
        W = np.where((W > 0) & (W.T > 0), upper + upper.T, W)
    return W


def attention(G: nx.Graph, mean: float = 0.5) -> WeightMatrix:
    """Each voter's ``1 / out-degree`` on every arc she observes, rescaled to mean ``mean``: a fixed
    attention budget per voter (Kempe et al. 2003); voters with few neighbours are capped at 1."""
    A = constant(G)
    degree = A.sum(axis=1, keepdims=True)
    W = np.divide(A, degree, out=np.zeros_like(A), where=degree > 0)
    return calibrate_mean(W, mean)


def homophily(
    G: nx.Graph, rankings: Profile, mean: float = 0.5, strength: float = 1.0
) -> WeightMatrix:
    """``similarity ** strength`` on every arc, rescaled to mean ``mean``; similarity is
    1 - Kendall-tau distance / (m (m - 1) / 2); opposite rankings keep ``W_MIN``."""
    if strength < 0:
        raise ValueError("strength must be at least 0")
    m = rankings.shape[1]
    similarity = 1 - swap_distances(rankings, rankings) / (m * (m - 1) / 2)
    A = constant(G)
    return calibrate_mean(A * np.maximum(similarity**strength, W_MIN), mean)


def calibrate_mean(W: WeightMatrix, target: float) -> WeightMatrix:
    """Rescale the weights to mean ``target`` over the arcs, keeping which arcs are strong: one
    factor for every arc, clipped to ``[W_MIN, 1]``, found as a root by ``brentq``."""
    if not W_MIN < target <= 1:
        raise ValueError(f"target mean weight must be in ({W_MIN}, 1]")
    arc = W > 0
    w = W[arc]
    factor = brentq(_mean_gap, 0.0, 1.0 / w.min(), args=(w, target))
    out = np.zeros_like(W)
    out[arc] = np.clip(factor * w, W_MIN, 1.0)
    return out


def _mean_gap(factor: float, w: np.ndarray, target: float) -> float:
    """How far the mean of the arc weights ``w``, scaled by ``factor`` and clipped, is above ``target``."""
    return float(np.clip(factor * w, W_MIN, 1.0).mean() - target)
