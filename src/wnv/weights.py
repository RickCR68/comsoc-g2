"""Edge weights, built by name with `make_weights`.

`W[i, j]` is the chance that voter i sees voter j's ballot in a round:
    - weights live on the arcs of a graph `G` from `graphs.make_graph`;
    - `W[i, j] > 0` exactly when `G` has the arc i -> j.

Two schemes:
    - `constant`: the same probability `p` on every arc;
        - `p = 1` is Tsang & Larson's unweighted model;
    - `beta`: weights drawn from a Beta distribution; the sensitivity study uses it.

Adding a scheme:
    - write `name(G, [rng,] its parameters) -> WeightMatrix`;
    - add its name to `Scheme` and a case to `make_weights`;
    - add it to docs/MODEL.md.
"""

from __future__ import annotations

from typing import Any, Literal, assert_never, get_args

import networkx as nx
import numpy as np

from .types import RNGLike, WeightMatrix

Scheme = Literal["constant", "beta"]
W_MIN = 1e-3  # floor on a drawn weight, so a draw that underflows never deletes its arc


def make_weights(scheme: Scheme, G: nx.Graph, rng: RNGLike = None, **params: Any) -> WeightMatrix:
    """Build a weight matrix by scheme name.

    - `params`: the scheme's own parameters;
        - any other parameter raises a TypeError.
    """
    if scheme not in get_args(Scheme):
        raise ValueError(f"unknown scheme {scheme!r}; choose from {get_args(Scheme)}")
    match scheme:
        case "constant":
            return constant(G, **params)
        case "beta":
            return beta(G, rng, **params)
        case _:
            assert_never(scheme)


def constant(G: nx.Graph, p: float = 1.0) -> WeightMatrix:
    """Same probability `p` on every arc; `p = 1` is the unweighted model."""
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    A: WeightMatrix = nx.to_numpy_array(G, nodelist=range(G.number_of_nodes()), weight=None)
    return p * A


def beta(
    G: nx.DiGraph,
    rng: RNGLike = None,
    mean: float = 0.5,
    concentration: float = 4.0,
    symmetric: bool = True,
) -> WeightMatrix:
    """Beta weights with mean `mean`.

    - higher `concentration` means weights closer to the mean;
    - one draw per arc;
        - with `symmetric`, reciprocal arcs share one draw;
        - it is the draw of the arc from the lower-numbered voter;
    - a draw below `W_MIN` is raised to it, so every arc of `G` keeps a positive weight.
    """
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
