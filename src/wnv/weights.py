"""Edge weights: ``W[i, j]`` is the chance that voter i sees voter j's ballot in a round.

Weights live on the arcs of a graph from :func:`wnv.graphs.make_graph`.
Schemes (:func:`make_weights`): constant, beta.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import networkx as nx
import numpy as np
import numpy.typing as npt

from .types import RNGLike, WeightMatrix

W_MIN = 1e-3
"""Floor for a weight on an arc, so every arc stays observable and ``W > 0`` is the graph."""


def arcs(G: nx.Graph) -> npt.NDArray[np.int_]:
    """Arcs as an ``(E, 2)`` array of (observer, observed); an undirected edge counts twice."""
    D = G if G.is_directed() else G.to_directed()
    return np.array(D.edges(), dtype=int).reshape(-1, 2)


def _on_arcs(G: nx.Graph, values: npt.ArrayLike, symmetric: bool = False) -> WeightMatrix:
    """Put ``values`` (one per arc, in (0, 1]) on the arcs; ``symmetric`` ties reciprocal arcs."""
    values = np.asarray(values, float)
    a = arcs(G)
    n = G.number_of_nodes()
    W = np.zeros((n, n))
    W[a[:, 0], a[:, 1]] = np.maximum(values, W_MIN)
    if symmetric:  # where both directions exist, both take the value of the i < j arc
        upper = np.triu(W)
        W = np.where((W > 0) & (W.T > 0), upper + upper.T, W)
    return W


# ---------------------------------------------------------------------- schemes


def constant(G: nx.Graph, rng: RNGLike = None, p: float = 1.0) -> WeightMatrix:
    """Same probability ``p`` on every arc; ``p = 1`` is the unweighted model."""
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    return _on_arcs(G, np.full(len(arcs(G)), p))


def beta(
    G: nx.Graph,
    rng: RNGLike = None,
    mean: float = 0.5,
    concentration: float = 4.0,
    symmetric: bool = True,
) -> WeightMatrix:
    """I.i.d. Beta weights with mean ``mean``; higher ``concentration`` means more equal weights."""
    if not 0 < mean < 1 or concentration <= 0:
        raise ValueError("need 0 < mean < 1 and concentration > 0")
    a, b = mean * concentration, (1 - mean) * concentration
    values = np.random.default_rng(rng).beta(a, b, size=len(arcs(G)))
    return _on_arcs(G, values, symmetric)


SCHEMES: dict[str, Callable[..., WeightMatrix]] = {
    "constant": constant,
    "beta": beta,
}


def make_weights(scheme: str, G: nx.Graph, rng: RNGLike = None, **params: Any) -> WeightMatrix:
    """Build a weight matrix by scheme name."""
    if scheme not in SCHEMES:
        raise ValueError(f"unknown weight scheme {scheme!r}; choose from {sorted(SCHEMES)}")
    return SCHEMES[scheme](G, rng, **params)


def describe(W: WeightMatrix) -> dict[str, float]:
    """Mean, spread, asymmetry, reciprocity and expected observations per round."""
    mask = W > 0
    w = W[mask]
    return {
        "mean_weight": float(w.mean()),
        "weight_cv": float(w.std() / w.mean()),
        "mean_asymmetry": float(np.abs(W - W.T)[mask].mean()),  # 0 for symmetric weights
        "reciprocity": reciprocity(W),
        "expected_observations": float(W.sum(axis=1).mean()),  # per voter per round
    }


def reciprocity(W: WeightMatrix) -> float:
    """Correlation of ``w_ij`` and ``w_ji`` over edges; 1 means symmetric."""
    i, j = np.nonzero(np.triu(W + W.T, k=1))
    # count both orientations of every edge, so the result does not depend on node labels
    a = np.concatenate([W[i, j], W[j, i]])
    b = np.concatenate([W[j, i], W[i, j]])
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
