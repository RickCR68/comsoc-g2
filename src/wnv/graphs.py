"""Network topologies, all built at the same mean degree.

Every graph is directed: an arc i -> j means "i observes j"; undirected shapes have both arcs.
Build them with :func:`make_graph`; ``tl_*`` are Tsang & Larson's (2016) graphs, ported from
Tsang's D code with the same random-number order.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import networkx as nx
import numpy as np
import numpy.typing as npt

from .types import RNGLike

MAX_TRIES = 100
"""Attempts at a connected graph before giving up."""


def _seed(rng: np.random.Generator) -> int:
    """Draw an int seed for NetworkX."""
    return int(rng.integers(2**31 - 1))


def _connected(make: Callable[[int], nx.Graph], rng: np.random.Generator) -> nx.Graph:
    """Re-sample until connected, so every graph has exactly n voters (Tsang 2017, §2.5.1)."""
    for _ in range(MAX_TRIES):
        G = make(_seed(rng))
        if nx.is_connected(G):
            return G
    raise RuntimeError(
        f"no connected graph after {MAX_TRIES} tries; increase avg_degree "
        "(ER needs roughly avg_degree > ln n)"
    )


# ------------------------------------------------------------------- general shapes


def erdos_renyi(n: int, avg_degree: float, rng: np.random.Generator) -> nx.Graph:
    """Erdős–Rényi G(n, p) with ``p = avg_degree / (n - 1)``."""
    p = avg_degree / (n - 1)
    return _connected(lambda s: nx.gnp_random_graph(n, p, seed=s), rng)


def watts_strogatz(
    n: int, avg_degree: float, rng: np.random.Generator, rewire: float = 0.1
) -> nx.Graph:
    """Watts–Strogatz ring, ``avg_degree`` rounded to even, edges rewired w.p. ``rewire``."""
    k = max(2, 2 * round(avg_degree / 2))
    return _connected(lambda s: nx.watts_strogatz_graph(n, k, rewire, seed=s), rng)


def barabasi_albert(n: int, avg_degree: float, rng: np.random.Generator) -> nx.Graph:
    """Barabási–Albert: each new node attaches to ``avg_degree / 2`` existing nodes."""
    return nx.barabasi_albert_graph(n, max(1, round(avg_degree / 2)), seed=_seed(rng))


def holme_kim(
    n: int, avg_degree: float, rng: np.random.Generator, triad_prob: float = 0.5
) -> nx.Graph:
    """Holme–Kim: BA growth where each attachment closes a triangle w.p. ``triad_prob``."""
    m_edges = max(1, round(avg_degree / 2))
    return nx.powerlaw_cluster_graph(n, m_edges, triad_prob, seed=_seed(rng))


def stochastic_block(
    n: int, avg_degree: float, rng: np.random.Generator, blocks: int = 2, mixing: float = 0.1
) -> nx.Graph:
    """SBM with equal communities; ``mixing`` is the share of edges leaving a community."""
    sizes = [n // blocks + (1 if b < n % blocks else 0) for b in range(blocks)]
    size = n / blocks
    P = np.full((blocks, blocks), avg_degree * mixing / (n - size))
    np.fill_diagonal(P, avg_degree * (1 - mixing) / (size - 1))
    P = np.clip(P, 0.0, 1.0)
    # nx.Graph(...) drops the partition attribute but keeps the node attribute "block"
    return _connected(lambda s: nx.Graph(nx.stochastic_block_model(sizes, P.tolist(), seed=s)), rng)


def random_regular(n: int, avg_degree: float, rng: np.random.Generator) -> nx.Graph:
    """Uniform random d-regular graph with ``d = round(avg_degree)``."""
    return _connected(lambda s: nx.random_regular_graph(round(avg_degree), n, seed=s), rng)


def complete(n: int, avg_degree: float, rng: np.random.Generator) -> nx.Graph:
    """Complete graph; ``avg_degree`` is ignored."""
    return nx.complete_graph(n)


# ------------------------------------------------- Tsang & Larson (2016) graphs


def _homophily(positions: npt.ArrayLike, span: int) -> np.ndarray:
    """Homophily factor ``h_ij = (span - |p_i - p_j|) / span``."""
    p = np.asarray(positions, float)
    return np.asarray((span - np.abs(p[:, None] - p[None, :])) / span, dtype=float)


def _arcs_from(A: np.ndarray) -> nx.DiGraph:
    """Directed graph on nodes 0..n-1 with an arc i -> j wherever ``A[i, j]``."""
    np.fill_diagonal(A, False)
    return nx.from_numpy_array(A, create_using=nx.DiGraph)


def tl_er(
    n: int, avg_degree: float, rng: np.random.Generator, pr: float | None = None
) -> nx.DiGraph:
    """Directed ER: each arc independently w.p. ``pr`` (default ``avg_degree / (n - 1)``)."""
    pr = avg_degree / (n - 1) if pr is None else pr
    return _arcs_from(rng.random((n, n)) < pr)


def tl_her(
    n: int,
    avg_degree: float,
    rng: np.random.Generator,
    *,
    positions: npt.ArrayLike,
    pr: float | None = None,
    span: int = 100,
) -> nx.DiGraph:
    """Directed homophilous ER: arc i -> j w.p. ``pr * h_ij``; the paper doubles ``pr``."""
    pr = 2 * avg_degree / (n - 1) if pr is None else pr
    return _arcs_from(rng.random((n, n)) < pr * _homophily(positions, span))


def _roulette_int(weights: np.ndarray, k: int, rng: np.random.Generator) -> list[int]:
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


def _roulette_double(weights: np.ndarray, k: int, rng: np.random.Generator) -> list[int]:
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


def _ba_from_seed_edge(
    n: int, attach: int, rng: np.random.Generator, positions: npt.ArrayLike | None, span: int
) -> nx.Graph:
    """BA from one seed edge, as in the D code; with ``positions`` attachment is weighted by h."""
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edge(0, 1)
    deg = np.zeros(n)
    deg[0] = deg[1] = 1
    p = None if positions is None else np.asarray(positions, float)
    for x in range(2, n):
        if p is None:
            targets = _roulette_int(deg[:x], attach, rng)
        else:  # same arithmetic order as the D port, so the draws are identical
            targets = _roulette_double(deg[:x] * (span - np.abs(p[:x] - p[x])) / span, attach, rng)
        for t in targets:
            G.add_edge(x, t)
            deg[x] += 1
            deg[t] += 1
    return G


def tl_ba(
    n: int, avg_degree: float, rng: np.random.Generator, attach: int | None = None
) -> nx.Graph:
    """Undirected BA from one seed edge; ``attach`` defaults to ``avg_degree / 2``."""
    attach = max(1, round(avg_degree / 2)) if attach is None else attach
    return _ba_from_seed_edge(n, attach, rng, None, 100)


def tl_hba(
    n: int,
    avg_degree: float,
    rng: np.random.Generator,
    *,
    positions: npt.ArrayLike,
    attach: int | None = None,
    span: int = 100,
) -> nx.Graph:
    """Undirected homophilous BA: attachment weighted by degree times h."""
    attach = max(1, round(avg_degree / 2)) if attach is None else attach
    return _ba_from_seed_edge(n, attach, rng, positions, span)


PAPER_DEGREES = [8, 12, 16, 20, 24, 28]
"""Mean out-degrees used in the paper (thesis fn. 3)."""

PAPER_PARAMS: dict[str, dict[int, dict[str, float]]] = {
    "tl_er": {d: {"pr": p} for d, p in zip(PAPER_DEGREES, [0.045, 0.07, 0.095, 0.12, 0.145, 0.17])},
    "tl_her": {d: {"pr": p} for d, p in zip(PAPER_DEGREES, [0.09, 0.14, 0.19, 0.24, 0.29, 0.34])},
    "tl_ba": {d: {"attach": d // 2} for d in PAPER_DEGREES},
    "tl_hba": {d: {"attach": d // 2} for d in PAPER_DEGREES},
}
"""The paper's exact generator parameters, e.g.
``make_graph("tl_er", 169, 8, **PAPER_PARAMS["tl_er"][8])``."""


# ------------------------------------------------------------------- building


TOPOLOGIES: dict[str, Callable[..., nx.Graph]] = {
    "er": erdos_renyi,
    "ws": watts_strogatz,
    "ba": barabasi_albert,
    "holme_kim": holme_kim,
    "sbm": stochastic_block,
    "regular": random_regular,
    "complete": complete,
    "tl_er": tl_er,
    "tl_her": tl_her,
    "tl_ba": tl_ba,
    "tl_hba": tl_hba,
}
GENERAL = ("er", "ws", "ba", "holme_kim", "sbm", "regular", "complete")
"""The general shapes."""
PAPER = ("tl_er", "tl_her", "tl_ba", "tl_hba")
"""Tsang & Larson's graphs."""
NEEDS_POSITIONS = ("tl_her", "tl_hba")
"""Topologies that take the voters' 1-D ``positions`` (homophily)."""


def make_graph(
    topology: str, n: int, avg_degree: float, rng: RNGLike = None, **params: Any
) -> nx.DiGraph:
    """Build a topology by name, as a directed graph (arc i -> j: i observes j)."""
    if topology not in TOPOLOGIES:
        raise ValueError(f"unknown topology {topology!r}; choose from {sorted(TOPOLOGIES)}")
    G = TOPOLOGIES[topology](n, avg_degree, np.random.default_rng(rng), **params)
    return G if G.is_directed() else G.to_directed()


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
