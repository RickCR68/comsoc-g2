"""Edge weights: ``W[i, j]`` is the chance that voter i sees voter j's ballot in a round.

Weights live on the arcs of a graph from :func:`wnv.graphs.make_graph`.
Schemes (:func:`make_weights`): constant, beta, attention, homophily.
"""

from __future__ import annotations

from typing import Any, Literal, assert_never, get_args

import networkx as nx
import numpy as np
import numpy.typing as npt

from .profiles import swap_distances
from .types import Profile, RNGLike, WeightMatrix

Scheme = Literal["constant", "beta", "attention", "homophily"]
W_MIN = 1e-3
"""Floor for a weight on an arc, so every arc stays observable and ``W > 0`` is the graph."""


def arcs(G: nx.Graph) -> npt.NDArray[np.int_]:
    """Arcs as an ``(E, 2)`` array of (observer, observed); an undirected edge counts twice."""
    D = G if G.is_directed() else G.to_directed()
    return np.array(D.edges(), dtype=int).reshape(-1, 2)


def _on_arcs(G: nx.Graph, values: npt.ArrayLike, symmetric: bool = False) -> WeightMatrix:
    """Put ``values`` (one per arc, in [0, 1]) on the arcs; ``symmetric`` ties reciprocal arcs."""
    values = np.asarray(values, float)
    if values.size and values.max() > 1:
        raise ValueError("weights are probabilities: at most 1")
    a = arcs(G)
    n = G.number_of_nodes()
    W = np.zeros((n, n))
    W[a[:, 0], a[:, 1]] = np.maximum(values, W_MIN)
    if symmetric:  # where both directions exist, both take the value of the i < j arc
        upper = np.triu(W)
        W = np.where((W > 0) & (W.T > 0), upper + upper.T, W)
    return W


def calibrate_mean(W: WeightMatrix, target: float, iters: int = 50) -> WeightMatrix:
    """Rescale the weights to mean ``target``, keeping which edges are strong."""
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


def attention(G: nx.Graph, budget: float = 2.0) -> WeightMatrix:
    """``min(1, budget / out-degree(i))``: a fixed attention budget per voter
    (Kempe et al. 2003)."""
    D = G if G.is_directed() else G.to_directed()
    out_deg = np.array([D.out_degree(v) for v in range(D.number_of_nodes())], float)
    return _on_arcs(G, np.minimum(1.0, budget / out_deg[arcs(G)[:, 0]]))


def homophily(
    G: nx.Graph, rankings: Profile, base: float = 1.0, strength: float = 1.0
) -> WeightMatrix:
    """``base * similarity ** strength``, similarity from the Kendall-tau distance of rankings."""
    m = rankings.shape[1]
    pairs = arcs(G)
    sim = 1.0 - swap_distances(rankings, rankings)[pairs[:, 0], pairs[:, 1]] / (m * (m - 1) / 2)
    return _on_arcs(G, base * sim**strength)
