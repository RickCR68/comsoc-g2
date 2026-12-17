"""Edge weights, built by name with `make_weights`.

`observation_weights[i, j]` is the chance that voter i sees voter j's ballot in a round:
    - weights live on the edges of a `network` from `graphs.make_graph`;
    - `observation_weights[i, j] > 0` exactly when `network` has the edge i -> j.

Four schemes:
    - `constant`: the same probability `p` on every edge;
        - `p = 1` is Tsang & Larson's unweighted model;
    - `beta`: weights drawn from a Beta distribution; the sensitivity study uses it;
    - `attention`: each voter splits a fixed attention budget evenly over the voters she observes;
    - `homophily`: voters with similar true rankings observe each other more often.

Also here:
    - `calibrate_mean`: rescale any scheme's weights to a target mean, so schemes can be compared at the same average weight.

Adding a scheme:
    - write `name(network, [rng,] [rankings,] its parameters) -> WeightMatrix`;
    - add its name to `Scheme` and a case to `make_weights`;
    - add it to docs/MODEL.md.
"""

from __future__ import annotations

from typing import Any, Literal, assert_never, get_args

import networkx as nx
import numpy as np
from scipy.optimize import brentq

from ..types import Profile, RNGLike, WeightMatrix
from .profiles import swap_distances

Scheme = Literal["constant", "beta", "attention", "homophily"]
MIN_WEIGHT = 1e-3  # floor on a drawn weight, so a draw that underflows never deletes its edge


def make_weights(
    scheme: Scheme,
    network: nx.Graph,
    rng: RNGLike = None,
    rankings: Profile | None = None,
    **params: Any,
) -> WeightMatrix:
    """Build a weight matrix by scheme name.

    - `rankings`: the voters' true rankings, used only by `homophily`;
    - `params`: the scheme's own parameters;
        - any other parameter raises a TypeError.
    """
    if scheme not in get_args(Scheme):
        raise ValueError(f"unknown scheme {scheme!r}; choose from {get_args(Scheme)}")
    match scheme:
        case "constant":
            return constant(network, **params)
        case "beta":
            return beta(network, rng, **params)
        case "attention":
            return attention(network, **params)
        case "homophily":
            if rankings is None:
                raise ValueError("homophily needs the voters' rankings")
            return homophily(network, rankings, **params)
        case _:
            assert_never(scheme)


def constant(network: nx.Graph, p: float = 1.0) -> WeightMatrix:
    """Same probability `p` on every edge; `p = 1` is the unweighted model."""
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    adjacency: WeightMatrix = nx.to_numpy_array(
        network, nodelist=range(network.number_of_nodes()), weight=None
    )
    return p * adjacency


def beta(
    network: nx.DiGraph,
    rng: RNGLike = None,
    mean: float = 0.5,
    concentration: float = 4.0,
    symmetric: bool = True,
) -> WeightMatrix:
    """Beta weights with mean `mean`.

    - higher `concentration` means weights closer to the mean;
    - one draw per edge;
        - with `symmetric`, reciprocal edges share one draw;
        - it is the draw of the edge from the lower-numbered voter;
    - a draw below `MIN_WEIGHT` is raised to it, so every edge of `network` keeps a positive weight.
    """
    if not network.is_directed():
        raise ValueError("beta needs a directed graph, as graphs.make_graph returns")
    if not 0 < mean < 1 or concentration <= 0:
        raise ValueError("need 0 < mean < 1 and concentration > 0")
    a, b = mean * concentration, (1 - mean) * concentration
    i, j = np.array(network.edges(), dtype=int).reshape(-1, 2).T
    n = network.number_of_nodes()
    observation_weights = np.zeros((n, n))
    observation_weights[i, j] = np.maximum(
        np.random.default_rng(rng).beta(a, b, size=len(i)), MIN_WEIGHT
    )
    if symmetric:
        upper = np.triu(observation_weights)
        observation_weights = np.where(
            (observation_weights > 0) & (observation_weights.T > 0),
            upper + upper.T,
            observation_weights,
        )
    return observation_weights


def attention(network: nx.Graph, mean: float = 0.5) -> WeightMatrix:
    """Each voter's weight `1 / out-degree` on every edge she observes, rescaled to mean `mean`.

    - a fixed attention budget per voter, spread evenly: who observes more sees each one less often;
    - like the weighted cascade of Kempe et al. (2003), seen from the observer;
    - `calibrate_mean` sets the level; voters with few neighbours are capped at 1, so their budget is smaller.
    """
    adjacency = constant(network)
    degree = adjacency.sum(axis=1, keepdims=True)
    observation_weights = np.divide(
        adjacency, degree, out=np.zeros_like(adjacency), where=degree > 0
    )
    return calibrate_mean(observation_weights, mean)


def homophily(
    network: nx.Graph, rankings: Profile, mean: float = 0.5, strength: float = 1.0
) -> WeightMatrix:
    """`similarity ** strength` on every edge, rescaled to mean `mean`.

    - similarity of voters i and j: `1 - swaps / (m (m - 1) / 2)` between their true rankings (Kendall tau);
    - higher `strength` favours similar voters more; 0 gives every edge the same weight;
    - two opposite rankings get `MIN_WEIGHT` before rescaling, so their edge stays;
    - `calibrate_mean` sets the level.
    """
    if strength < 0:
        raise ValueError("strength must be at least 0")
    m = rankings.shape[1]
    similarity = 1 - swap_distances(rankings, rankings) / (m * (m - 1) / 2)
    adjacency = constant(network)
    return calibrate_mean(adjacency * np.maximum(similarity**strength, MIN_WEIGHT), mean)


def calibrate_mean(observation_weights: WeightMatrix, target: float) -> WeightMatrix:
    """`observation_weights` rescaled so that its edges have mean weight `target`, keeping which edges are strong.

    - every edge gets the same factor, then is clipped to `[MIN_WEIGHT, 1]`;
    - the factor is the root of "mean after clipping = target", found by `scipy.optimize.brentq`;
    - edges stay edges: zeros stay zero.
    """
    if not MIN_WEIGHT < target <= 1:
        raise ValueError(f"target mean weight must be in ({MIN_WEIGHT}, 1]")
    is_edge = observation_weights > 0
    w = observation_weights[is_edge]
    factor = brentq(_mean_gap, 0.0, 1.0 / w.min(), args=(w, target))
    out = np.zeros_like(observation_weights)
    out[is_edge] = np.clip(factor * w, MIN_WEIGHT, 1.0)
    return out


def _mean_gap(factor: float, w: np.ndarray, target: float) -> float:
    """How far the mean of the edge weights `w`, scaled by `factor` and clipped, is above `target`."""
    return float(np.clip(factor * w, MIN_WEIGHT, 1.0).mean() - target)
