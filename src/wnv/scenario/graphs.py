"""Network topologies, built by name with `make_graph`.

Every graph is directed:
    - an arc i -> j means "i observes j";
    - an undirected link becomes the two arcs i -> j and j -> i.

Two families:
    - the general shapes: networkx generators at a given mean degree, redrawn until connected;
    - `tl_*`: Tsang & Larson's (2016) graphs, ported from Tsang's D code;
        - they draw random numbers in the same order as the D code;
        - drawn once, not redrawn until connected, so they may be disconnected.

Adding a general shape:
    - write `name(n, mean_out_degree, rng, *, its parameters) -> nx.Graph`;
    - add its name to `Shape` and a case to `_draw_shape`;
    - put group or role labels on the nodes, as `sbm` does with "block";
    - add it to docs/MODEL.md.
"""

from __future__ import annotations

from typing import Any, Literal, assert_never, get_args

import networkx as nx
import numpy as np
import numpy.typing as npt

from ..types import RNGLike
from .profiles import Spatial

PaperGraph = Literal["tl_er", "tl_her", "tl_ba", "tl_hba"]
Shape = Literal["ws", "sbm", "regular"]
Topology = Literal[PaperGraph, Shape]
MAX_TRIES = 100  # attempts at a connected graph

PAPER_DEGREES = [8, 12, 16, 20, 24, 28]  # the paper's mean out-degrees (thesis fn. 3)
# the paper's exact generator parameters:
# make_graph("tl_er", 169, 8, **PAPER_PARAMS["tl_er"][8])
PAPER_PARAMS: dict[Topology, dict[int, dict[str, float]]] = {
    "tl_er": {d: {"pr": p} for d, p in zip(PAPER_DEGREES, [0.045, 0.07, 0.095, 0.12, 0.145, 0.17])},
    "tl_her": {d: {"pr": p} for d, p in zip(PAPER_DEGREES, [0.09, 0.14, 0.19, 0.24, 0.29, 0.34])},
    "tl_ba": {d: {"attach": d // 2} for d in PAPER_DEGREES},
    "tl_hba": {d: {"attach": d // 2} for d in PAPER_DEGREES},
}


def make_graph(
    topology: Topology,
    n: int,
    mean_out_degree: float,
    rng: RNGLike = None,
    *,
    spatial: Spatial | None = None,
    **params: Any,
) -> nx.DiGraph:
    """Build a topology by name, as a directed graph (arc i -> j: i observes j).

    - `params`: the topology's own parameters;
        - see `tl_er`, `tl_ba`, `ws`, `sbm`, `regular`;
        - any other parameter raises a TypeError;
    - `spatial`: the spatial electorate, whose voters' positions `tl_her` and `tl_hba` need;
        - the other topologies ignore it, so a trial can always pass it.
    """
    if topology not in get_args(Topology):
        raise ValueError(f"unknown topology {topology!r}; choose from {get_args(Topology)}")
    rng = np.random.default_rng(rng)
    match topology:
        # Tsang & Larson's graphs: one draw, as in the D code
        case "tl_er":
            return tl_er(n, mean_out_degree, rng, **params)
        case "tl_her" if spatial is not None:
            return tl_er(
                n, mean_out_degree, rng, positions=spatial.voters, span=spatial.span, **params
            )
        case "tl_ba":
            return tl_ba(n, mean_out_degree, rng, **params).to_directed()
        case "tl_hba" if spatial is not None:
            network = tl_ba(
                n, mean_out_degree, rng, positions=spatial.voters, span=spatial.span, **params
            )
            return network.to_directed()
        case "tl_her" | "tl_hba":
            raise ValueError(f"topology {topology!r} needs the voters' positions")
        # the general shapes: redrawn until every voter is in one component (thesis §2.5.1)
        case _:
            for _ in range(MAX_TRIES):
                network = _draw_shape(topology, n, mean_out_degree, rng, **params)
                if nx.is_connected(network):
                    return network.to_directed()
            raise RuntimeError(
                f"no connected {topology} graph after {MAX_TRIES} tries; increase mean_out_degree"
            )


def ws(
    n: int, mean_out_degree: float, rng: np.random.Generator, *, rewire: float = 0.1
) -> nx.Graph:
    """Watts-Strogatz ring.

    - each voter's degree is `mean_out_degree` rounded to an even number, at least 2;
    - each link is rewired with probability `rewire`.
    """
    return nx.watts_strogatz_graph(n, max(2, 2 * round(mean_out_degree / 2)), rewire, seed=rng)


def sbm(
    n: int,
    mean_out_degree: float,
    rng: np.random.Generator,
    *,
    blocks: int = 2,
    mixing: float = 0.1,
) -> nx.Graph:
    """Stochastic block model with `blocks` communities of equal size (differing by at most one).

    - each node's community is in its "block" attribute;
    - an expected share `mixing` of the links runs between communities;
    - `blocks` must be between 2 and n - 1.
    """
    if not 2 <= blocks < n:
        raise ValueError(f"blocks must be between 2 and n - 1, not {blocks}")
    size = n / blocks
    p_in = min(1.0, mean_out_degree * (1 - mixing) / (size - 1))
    p_out = min(1.0, mean_out_degree * mixing / (n - size))
    sizes = [len(b) for b in np.array_split(range(n), blocks)]
    return nx.random_partition_graph(sizes, p_in, p_out, seed=rng)


def regular(n: int, mean_out_degree: float, rng: np.random.Generator) -> nx.Graph:
    """Random graph in which every voter has degree `round(mean_out_degree)`."""
    return nx.random_regular_graph(round(mean_out_degree), n, seed=rng)


def tl_er(
    n: int,
    mean_out_degree: float,
    rng: np.random.Generator,
    pr: float | None = None,
    positions: npt.ArrayLike | None = None,
    span: int = 100,
) -> nx.DiGraph:
    """Directed ER, as in the D code: each arc i -> j drawn independently.

    - without `positions` (ER): probability `pr`, by default `mean_out_degree / (n - 1)`;
    - with `positions` (hER): probability `pr * h_ij`;
        - `h_ij = (span - |p_i - p_j|) / span` is the homophily factor;
        - `p_i` is voter i's position;
        - `pr` defaults to `2 * mean_out_degree / (n - 1)`, as in the paper.
    """
    if pr is None:
        pr = (1 if positions is None else 2) * mean_out_degree / (n - 1)
    draws = rng.random((n, n))
    if positions is None:
        adjacency = draws < pr
    else:
        p = np.asarray(positions, float)
        adjacency = draws < pr * ((span - np.abs(p[:, None] - p[None, :])) / span)
    np.fill_diagonal(adjacency, False)
    return nx.from_numpy_array(adjacency, create_using=nx.DiGraph)


def tl_ba(
    n: int,
    mean_out_degree: float,
    rng: np.random.Generator,
    attach: int | None = None,
    positions: npt.ArrayLike | None = None,
    span: int = 100,
) -> nx.Graph:
    """Undirected BA starting from the single link 0 - 1, as in the D code.

    - each new voter links to `attach` earlier voters;
        - `attach` defaults to `mean_out_degree / 2`, rounded, at least 1;
    - each earlier voter is chosen with probability proportional to a weight:
        - without `positions` (BA): its degree;
        - with `positions` (hBA): its degree times the homophily factor of `tl_er`.
    """
    attach = max(1, round(mean_out_degree / 2)) if attach is None else attach
    network = nx.Graph()
    network.add_nodes_from(range(n))
    network.add_edge(0, 1)
    deg = np.zeros(n)
    deg[0] = deg[1] = 1
    p = None if positions is None else np.asarray(positions, float)
    for x in range(2, n):
        if p is None:
            targets = roulette_int(deg[:x], attach, rng)
        else:  # same arithmetic order as the D code, so the draws are identical
            targets = roulette_double(deg[:x] * (span - np.abs(p[:x] - p[x])) / span, attach, rng)
        for t in targets:
            network.add_edge(x, t)
            deg[x] += 1
            deg[t] += 1
    return network


# The two roulettes, and the homophily factor written two ways in tl_er and tl_ba, look alike,
# but each follows the D code's arithmetic, so the draws are identical to it.
def roulette_int(selection_weights: np.ndarray, k: int, rng: np.random.Generator) -> list[int]:
    """D's `Roulette!int`: `k` distinct indices, drawn without replacement.

    - each with probability proportional to its weight;
    - fewer than `k` if the weight runs out.
    """
    remaining_weights = np.asarray(selection_weights, float).copy()
    picks = []
    for _ in range(k):
        remaining_total = remaining_weights.sum()
        if remaining_total <= 0:
            break
        idx = int(rng.choice(len(remaining_weights), p=remaining_weights / remaining_total))
        picks.append(idx)
        remaining_weights[idx] = 0.0
    return picks


def roulette_double(selection_weights: np.ndarray, k: int, rng: np.random.Generator) -> list[int]:
    """D's `Roulette!double`: as `roulette_int`, but it can stop early.

    - it stops once the weight already picked is at least the weight still left.
    """
    remaining_weights = np.asarray(selection_weights, float).copy()
    picks: list[int] = []
    tally = 0.0
    for _ in range(k):
        remaining_total = remaining_weights.sum()
        if tally >= remaining_total:
            break
        idx = int(rng.choice(len(remaining_weights), p=remaining_weights / remaining_total))
        picks.append(idx)
        tally += remaining_weights[idx]
        remaining_weights[idx] = 0.0
    return picks


def _draw_shape(
    shape: Shape, n: int, mean_out_degree: float, rng: np.random.Generator, **params: Any
) -> nx.Graph:
    """One undirected draw of a general shape, with its own `params`."""
    match shape:
        case "ws":
            return ws(n, mean_out_degree, rng, **params)
        case "sbm":
            return sbm(n, mean_out_degree, rng, **params)
        case "regular":
            return regular(n, mean_out_degree, rng, **params)
        case _:
            assert_never(shape)
