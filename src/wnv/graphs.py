"""Network topologies, built by name with :func:`make_graph`.

Every graph is directed:
    - an arc i -> j means "i observes j";
    - undirected shapes have both arcs.

Two families:
    - ``tl_*``: Tsang & Larson's (2016) graphs, ported from Tsang's D code with the same
      random-number order; drawn once, as there, so they may be disconnected;
    - the general shapes: networkx generators at a given mean degree, redrawn until connected.

Adding a general shape:
    - add its name to ``Shape`` and a case to ``draw_shape``;
    - add its parameters to ``draw_shape``'s keywords;
    - put group or role labels on the nodes, as ``sbm`` does with "block";
    - add it to docs/MODEL.md.
"""

from __future__ import annotations

from typing import Any, Literal, assert_never, get_args

import networkx as nx
import numpy as np
import numpy.typing as npt

from .types import RNGLike

PaperGraph = Literal["tl_er", "tl_her", "tl_ba", "tl_hba"]
Shape = Literal["ws", "sbm", "regular"]
Topology = Literal[PaperGraph, Shape]
GENERAL: tuple[Shape, ...] = get_args(Shape)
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
    avg_degree: float,
    rng: RNGLike = None,
    *,
    positions: npt.ArrayLike | None = None,
    span: int = 100,
    pr: float | None = None,
    attach: int | None = None,
    **shape_params: Any,
) -> nx.DiGraph:
    """Build a topology by name, as a directed graph (arc i -> j: i observes j).

    - Tsang & Larson's graphs are drawn once, as in the D code. They take ``pr`` (tl_er,
      tl_her) or ``attach`` (tl_ba, tl_hba), by default from ``avg_degree``; the homophilous
      ones also the voters' 1-D ``positions`` on ``0..span-1``.
    - The general shapes are drawn by :func:`draw_shape` with ``shape_params`` until every voter
      is in one component (thesis §2.5.1); they ignore the other keywords.
    """
    rng = np.random.default_rng(rng)
    match topology:
        case "tl_er" | "tl_her" | "tl_ba" | "tl_hba" if shape_params:
            raise TypeError(f"topology {topology!r} takes no {sorted(shape_params)}")
        case "tl_er":
            return tl_er(n, avg_degree, rng, pr)
        case "tl_her" if positions is not None:
            return tl_er(n, avg_degree, rng, pr, positions=positions, span=span)
        case "tl_ba":
            return tl_ba(n, avg_degree, rng, attach).to_directed()
        case "tl_hba" if positions is not None:
            return tl_ba(n, avg_degree, rng, attach, positions=positions, span=span).to_directed()
        case "tl_her" | "tl_hba":
            raise ValueError(f"topology {topology!r} needs the voters' positions")
        case _:
            for _ in range(MAX_TRIES):
                G = draw_shape(topology, n, avg_degree, rng, **shape_params)
                if nx.is_connected(G):
                    return G.to_directed()
            raise RuntimeError(
                f"no connected {topology} graph after {MAX_TRIES} tries; increase avg_degree"
            )


def draw_shape(
    shape: Shape,
    n: int,
    avg_degree: float,
    rng: np.random.Generator,
    *,
    rewire: float = 0.1,
    blocks: int = 2,
    mixing: float = 0.1,
) -> nx.Graph:
    """One undirected draw of a general shape at mean degree ``avg_degree``:

    - ``ws``: Watts–Strogatz ring, ``avg_degree`` rounded to even, each link rewired with
      probability ``rewire``;
    - ``sbm``: stochastic block model with ``blocks`` equal communities, labelled in the node
      attribute "block", and a share ``mixing`` of links between them;
    - ``regular``: every voter has degree ``round(avg_degree)``.
    """
    match shape:
        case "ws":
            return nx.watts_strogatz_graph(n, max(2, 2 * round(avg_degree / 2)), rewire, seed=rng)
        case "sbm":
            size = n / blocks
            p_in = min(1.0, avg_degree * (1 - mixing) / (size - 1))
            p_out = min(1.0, avg_degree * mixing / (n - size))
            sizes = [len(b) for b in np.array_split(range(n), blocks)]
            return nx.random_partition_graph(sizes, p_in, p_out, seed=rng)
        case "regular":
            return nx.random_regular_graph(round(avg_degree), n, seed=rng)
        case _:
            assert_never(shape)


def describe(G: nx.Graph, max_nodes_for_paths: int = 2000) -> dict[str, float]:
    """Mean out-degree and structure of the undirected projection: spread, clustering, paths."""
    out = np.array(
        [d for _, d in G.out_degree()] if G.is_directed() else [d for _, d in G.degree()], float
    )
    U = G.to_undirected()
    deg = np.array([d for _, d in U.degree()], float)
    paths = nx.is_connected(U) and U.number_of_nodes() <= max_nodes_for_paths
    return {
        "n": U.number_of_nodes(),
        "mean_degree": float(out.mean()),
        "degree_cv": float(deg.std() / deg.mean()) if deg.mean() > 0 else float("nan"),
        "max_degree": float(deg.max()),
        "clustering": nx.average_clustering(U),
        "assortativity": nx.degree_assortativity_coefficient(U) if deg.std() > 0 else float("nan"),
        "avg_path_length": nx.average_shortest_path_length(U) if paths else float("nan"),
    }


def tl_er(
    n: int,
    avg_degree: float,
    rng: np.random.Generator,
    pr: float | None = None,
    positions: npt.ArrayLike | None = None,
    span: int = 100,
) -> nx.DiGraph:
    """Directed ER, as in the D code: each arc i -> j independently with probability ``pr``.

    - Without ``positions`` (ER): ``pr`` defaults to ``avg_degree / (n - 1)``.
    - With ``positions`` (hER): with probability ``pr * h_ij``, where the homophily factor is
      ``h_ij = (span - |p_i - p_j|) / span``; ``pr`` defaults to twice the above, as in the paper.
    """
    if pr is None:
        pr = (1 if positions is None else 2) * avg_degree / (n - 1)
    draws = rng.random((n, n))
    if positions is None:
        A = draws < pr
    else:
        p = np.asarray(positions, float)
        A = draws < pr * ((span - np.abs(p[:, None] - p[None, :])) / span)
    np.fill_diagonal(A, False)
    return nx.from_numpy_array(A, create_using=nx.DiGraph)


def tl_ba(
    n: int,
    avg_degree: float,
    rng: np.random.Generator,
    attach: int | None = None,
    positions: npt.ArrayLike | None = None,
    span: int = 100,
) -> nx.Graph:
    """Undirected BA from one seed edge, as in the D code: each new voter links to ``attach``
    others (default ``avg_degree / 2``).

    - Without ``positions`` (BA): chosen by degree.
    - With ``positions`` (hBA): chosen by degree times the homophily factor.
    """
    attach = max(1, round(avg_degree / 2)) if attach is None else attach
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edge(0, 1)
    deg = np.zeros(n)
    deg[0] = deg[1] = 1
    p = None if positions is None else np.asarray(positions, float)
    for x in range(2, n):
        if p is None:
            targets = roulette_int(deg[:x], attach, rng)
        else:  # same arithmetic order as the D port, so the draws are identical
            targets = roulette_double(deg[:x] * (span - np.abs(p[:x] - p[x])) / span, attach, rng)
        for t in targets:
            G.add_edge(x, t)
            deg[x] += 1
            deg[t] += 1
    return G


# The two roulettes, and the homophily factor written two ways in tl_er and tl_ba, look alike,
# but each follows the D code's arithmetic, so the draws are identical to it.
def roulette_int(weights: np.ndarray, k: int, rng: np.random.Generator) -> list[int]:
    """Draw ``k`` distinct indices proportional to weight (D ``Roulette!int``)."""
    w = np.asarray(weights, float).copy()
    picks = []
    for _ in range(k):
        tot = w.sum()
        if tot <= 0:
            break
        idx = int(rng.choice(len(w), p=w / tot))
        picks.append(idx)
        w[idx] = 0.0
    return picks


def roulette_double(weights: np.ndarray, k: int, rng: np.random.Generator) -> list[int]:
    """D ``Roulette!double``: stops early once the drawn weight exceeds what's left."""
    w = np.asarray(weights, float).copy()
    picks: list[int] = []
    tally = 0.0
    for _ in range(k):
        tot = w.sum()
        if tally >= tot:
            break
        idx = int(rng.choice(len(w), p=w / tot))
        picks.append(idx)
        tally += w[idx]
        w[idx] = 0.0
    return picks
