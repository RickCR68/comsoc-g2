"""Edge weights, built by name with :func:`make_weights`.

``W[i, j]`` is the chance that voter i sees voter j's ballot in a round:
    - weights live on the arcs of a graph from :func:`wnv.graphs.make_graph`, and ``W > 0`` is
      exactly that graph;
    - ``constant`` with p = 1 is Tsang & Larson's unweighted model; ``beta`` drives the
      sensitivity study.

Adding a scheme:
    - write ``name(G, [rng,] its parameters) -> WeightMatrix``;
    - add its name to ``Scheme`` and a case to ``make_weights``;
    - add it to docs/MODEL.md.
"""

from __future__ import annotations

from typing import Any, Literal, assert_never

import networkx as nx
import numpy as np
import numpy.typing as npt

from .types import RNGLike, WeightMatrix

Scheme = Literal["constant", "beta"]
W_MIN = 1e-3  # floor on a drawn weight, so a draw that underflows never deletes its arc


def make_weights(scheme: Scheme, G: nx.Graph, rng: RNGLike = None, **params: Any) -> WeightMatrix:
    """Build a weight matrix by scheme name; ``params`` are the scheme's own (any other raises a
    TypeError)."""
    match scheme:
        case "constant":
            return constant(G, **params)
        case "beta":
            return beta(G, rng, **params)
        case _:
            assert_never(scheme)


def constant(G: nx.Graph, p: float = 1.0) -> WeightMatrix:
    """Same probability ``p`` on every arc; ``p = 1`` is the unweighted model."""
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    A: WeightMatrix = nx.to_numpy_array(G, nodelist=range(G.number_of_nodes()))
    return p * A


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
    values = np.random.default_rng(rng).beta(a, b, size=len(_arcs(G)))
    return _on_arcs(G, values, symmetric)


def _arcs(G: nx.Graph) -> npt.NDArray[np.int_]:
    """Arcs as an ``(E, 2)`` array of (observer, observed); an undirected edge counts twice."""
    D = G if G.is_directed() else G.to_directed()
    return np.array(D.edges(), dtype=int).reshape(-1, 2)


def _on_arcs(G: nx.Graph, values: npt.ArrayLike, symmetric: bool = False) -> WeightMatrix:
    """Put ``values`` (one per arc, in (0, 1]) on the arcs; ``symmetric`` ties reciprocal arcs."""
    values = np.asarray(values, float)
    a = _arcs(G)
    n = G.number_of_nodes()
    W = np.zeros((n, n))
    W[a[:, 0], a[:, 1]] = np.maximum(values, W_MIN)
    if symmetric:  # where both directions exist, both take the value of the i < j arc
        upper = np.triu(W)
        W = np.where((W > 0) & (W.T > 0), upper + upper.T, W)
    return W
