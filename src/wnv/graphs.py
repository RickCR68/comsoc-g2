"""Network topologies (who *can* observe whom).

Every generator has the same signature ``f(n, avg_degree, rng, **params) -> nx.Graph`` and
returns a simple, undirected, connected graph on nodes ``0..n-1``. Edge weights are added
separately (see :mod:`wnv.weights`), so any topology can be combined with any weight scheme.

All topologies are parametrised by the **mean degree** so that different shapes are compared
at equal density. This follows Tsang & Larson (2016), who matched average out-degree across
ER and BA graphs. See ``docs/report/networks.tex`` for the motivation of each model.

=================  ======================================  ===========================
name               model                                   structural property
=================  ======================================  ===========================
``er``             Erdős–Rényi G(n, p)                     baseline: Poisson degrees,
                                                           no clustering
``ws``             Watts–Strogatz small world              high clustering, short paths
``ba``             Barabási–Albert preferential attachment heavy-tailed degrees (hubs)
``holme_kim``      Holme–Kim (BA + triad formation)        hubs *and* clustering
``sbm``            stochastic block model                  communities (echo chambers)
``regular``        random d-regular                        control: identical degrees
``complete``       complete graph                          control: full information
=================  ======================================  ===========================

The graphs of Tsang & Larson (2016) are at the end of the module (:func:`make_paper_graph`):
directed ER and homophilous ER, undirected BA and homophilous BA, generated exactly as in
Tsang's D code. They return out-neighbour lists rather than NetworkX graphs, and their
direction follows the paper.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import networkx as nx
import numpy as np
import numpy.typing as npt

from .types import RNGLike, as_rng

MAX_TRIES = 100
"""How often a generator is re-run before giving up on a connected graph."""


def _seed(rng: np.random.Generator) -> int:
    """NetworkX wants an int seed; draw one from our generator."""
    return int(rng.integers(2**31 - 1))


def _connected(make: Callable[[int], nx.Graph], rng: np.random.Generator) -> nx.Graph:
    """Re-sample until the graph is connected.

    We regenerate rather than keep the largest component so that every graph has exactly
    ``n`` voters. Tsang (2017, §2.5.1) does the same for ER graphs.
    """
    for _ in range(MAX_TRIES):
        G = make(_seed(rng))
        if nx.is_connected(G):
            return G
    raise RuntimeError(
        f"no connected graph after {MAX_TRIES} tries; increase avg_degree "
        "(ER needs roughly avg_degree > ln n)"
    )


# ------------------------------------------------------------------- topologies


def erdos_renyi(n: int, avg_degree: float, rng: RNGLike = None) -> nx.Graph:
    """Erdős–Rényi G(n, p) with ``p = avg_degree / (n - 1)``."""
    rng = as_rng(rng)
    p = avg_degree / (n - 1)
    return _connected(lambda s: nx.gnp_random_graph(n, p, seed=s), rng)


def watts_strogatz(n: int, avg_degree: float, rng: RNGLike = None, rewire: float = 0.1) -> nx.Graph:
    """Watts–Strogatz lattice of ``avg_degree`` neighbours, each edge rewired w.p. ``rewire``.

    ``avg_degree`` is rounded to the nearest even integer (the lattice needs ``k/2`` neighbours
    on each side). ``rewire=0`` is a lattice, ``rewire=1`` is close to a random graph.
    """
    rng = as_rng(rng)
    k = max(2, 2 * round(avg_degree / 2))
    return _connected(lambda s: nx.watts_strogatz_graph(n, k, rewire, seed=s), rng)


def barabasi_albert(n: int, avg_degree: float, rng: RNGLike = None) -> nx.Graph:
    """Barabási–Albert: each new node attaches to ``avg_degree / 2`` existing nodes."""
    rng = as_rng(rng)
    m_edges = max(1, round(avg_degree / 2))
    return nx.barabasi_albert_graph(n, m_edges, seed=_seed(rng))  # always connected


def holme_kim(n: int, avg_degree: float, rng: RNGLike = None, triad_prob: float = 0.5) -> nx.Graph:
    """Holme–Kim: BA growth where each attachment closes a triangle w.p. ``triad_prob``."""
    rng = as_rng(rng)
    m_edges = max(1, round(avg_degree / 2))
    return nx.powerlaw_cluster_graph(n, m_edges, triad_prob, seed=_seed(rng))


def stochastic_block(
    n: int,
    avg_degree: float,
    rng: RNGLike = None,
    blocks: int = 2,
    mixing: float = 0.1,
) -> nx.Graph:
    """Stochastic block model with ``blocks`` equal communities.

    ``mixing`` is the expected fraction of a node's edges that leave its community (the
    "mixing parameter" mu of the LFR benchmark). ``mixing = 0`` gives isolated communities
    (echo chambers), ``mixing = 1 - 1/blocks`` gives no community structure at all. The block
    of each node is stored in the node attribute ``"block"``.
    """
    rng = as_rng(rng)
    sizes = [n // blocks + (1 if b < n % blocks else 0) for b in range(blocks)]
    size = n / blocks
    p_in = avg_degree * (1 - mixing) / (size - 1)
    p_out = avg_degree * mixing / (n - size)
    P = np.full((blocks, blocks), p_out)
    np.fill_diagonal(P, p_in)
    P = np.clip(P, 0.0, 1.0)

    def make(seed: int) -> nx.Graph:
        G = nx.stochastic_block_model(sizes, P.tolist(), seed=seed)
        return nx.Graph(G)  # drop the partition graph attribute, keep node "block"

    return _connected(make, rng)


def random_regular(n: int, avg_degree: float, rng: RNGLike = None) -> nx.Graph:
    """Uniform random d-regular graph with ``d = round(avg_degree)``."""
    rng = as_rng(rng)
    d = round(avg_degree)
    return _connected(lambda s: nx.random_regular_graph(d, n, seed=s), rng)


def complete(n: int, avg_degree: float = 0.0, rng: RNGLike = None) -> nx.Graph:
    """Complete graph (``avg_degree`` is ignored; it is always ``n - 1``)."""
    return nx.complete_graph(n)


TOPOLOGIES: dict[str, Callable[..., nx.Graph]] = {
    "er": erdos_renyi,
    "ws": watts_strogatz,
    "ba": barabasi_albert,
    "holme_kim": holme_kim,
    "sbm": stochastic_block,
    "regular": random_regular,
    "complete": complete,
}


def make_graph(
    topology: str, n: int, avg_degree: float, rng: RNGLike = None, **params: Any
) -> nx.Graph:
    """Build a graph by name, e.g. ``make_graph("ws", 100, 8, rng=1, rewire=0.2)``."""
    try:
        f = TOPOLOGIES[topology]
    except KeyError:
        raise ValueError(
            f"unknown topology {topology!r}; choose from {sorted(TOPOLOGIES)}"
        ) from None
    G = f(n, avg_degree, rng, **params)
    G.graph["topology"] = topology
    return G


# --------------------------------------------------------------- descriptives


def describe(G: nx.Graph) -> dict[str, float]:
    """Summary statistics used to check that a topology has the intended shape.

    These are the "stylised facts" of social networks (Newman 2003): mean degree, degree
    heterogeneity, clustering, path length and degree assortativity.
    """
    deg = np.array([d for _, d in G.degree()], dtype=float)
    out = {
        "n": G.number_of_nodes(),
        "mean_degree": float(deg.mean()),
        "degree_cv": float(deg.std() / deg.mean()) if deg.mean() > 0 else float("nan"),
        "max_degree": float(deg.max()),
        "clustering": nx.average_clustering(G),
        "assortativity": float("nan"),
        "avg_path_length": float("nan"),
    }
    if deg.std() > 0:
        out["assortativity"] = nx.degree_assortativity_coefficient(G)
    if nx.is_connected(G) and G.number_of_nodes() <= 2000:
        out["avg_path_length"] = nx.average_shortest_path_length(G)
    return out


# ------------------------------------------------- Tsang & Larson (2016) graphs
# Ported from Tsang's D code (randomgraph.d, roulette.d) via the team's verified Python port
# (CLS-comsoc-draft/tl_repro). The random-number order is kept, so the replication tests of
# the Tsang & Larson model can require results identical to that port.

Graph = list[list[int]]
"""Out-neighbour lists: ``graph[i]`` are the voters that ``i`` observes."""

PAPER_DEGREES = [8, 12, 16, 20, 24, 28]
"""Mean out-degrees used in the paper (thesis fn. 3)."""

PAPER_PARAMS: dict[str, dict[int, float]] = {
    "ER": dict(zip(PAPER_DEGREES, [0.045, 0.07, 0.095, 0.12, 0.145, 0.17], strict=True)),
    "hER": dict(zip(PAPER_DEGREES, [0.09, 0.14, 0.19, 0.24, 0.29, 0.34], strict=True)),
    "BA": dict(zip(PAPER_DEGREES, [4, 6, 8, 10, 12, 14], strict=True)),
    "hBA": dict(zip(PAPER_DEGREES, [4, 6, 8, 10, 12, 14], strict=True)),
}
"""Generator parameter per graph and mean out-degree: arc probability (ER, hER; the paper
doubles it for hER) or attachments per new vertex (BA, hBA)."""


def _homophily(positions: npt.ArrayLike, span: int) -> np.ndarray:
    """Homophily factor ``h_ij = (span - |p_i - p_j|) / span`` for 1-D voter positions."""
    p = np.asarray(positions, float)
    return (span - np.abs(p[:, None] - p[None, :])) / span


def er_directed(n: int, pr: float, rng: np.random.Generator) -> Graph:
    """Directed ER: each arc ``i -> j`` independently with probability ``pr``."""
    A = rng.random((n, n)) < pr
    np.fill_diagonal(A, False)
    return [list(np.nonzero(A[i])[0]) for i in range(n)]


def her_directed(
    n: int, pr: float, rng: np.random.Generator, positions: npt.ArrayLike, span: int = 100
) -> Graph:
    """Directed homophilous ER: arc ``i -> j`` with probability ``pr * h_ij``."""
    A = rng.random((n, n)) < pr * _homophily(positions, span)
    np.fill_diagonal(A, False)
    return [list(np.nonzero(A[i])[0]) for i in range(n)]


def _roulette_int(weights: np.ndarray, k: int, rng: np.random.Generator) -> list[int]:
    """Draw ``k`` distinct indices with probability proportional to weight (D ``Roulette!int``)."""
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
    """D ``Roulette!double``: stops early once the drawn weight exceeds the weight left.

    This quirk of the original code means new hBA vertices sometimes get fewer edges.
    """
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


def ba_undirected(
    n: int,
    attach: int,
    rng: np.random.Generator,
    positions: npt.ArrayLike | None = None,
    span: int = 100,
    homophily: bool = False,
) -> Graph:
    """Barabási–Albert from a single seed edge 0-1 (as in the D code), ``attach`` edges per node.

    With ``homophily`` the attachment weight is ``degree * h`` (the hBA model).
    """
    deg = np.zeros(n)
    adj: list[set[int]] = [set() for _ in range(n)]
    adj[0].add(1)
    adj[1].add(0)
    deg[0] = deg[1] = 1
    p = None if positions is None else np.asarray(positions, float)
    for x in range(2, n):
        w = deg[:x].copy()
        if homophily:
            assert p is not None
            targets = _roulette_double(w * (span - np.abs(p[:x] - p[x])) / span, attach, rng)
        else:
            targets = _roulette_int(w, attach, rng)
        for t in targets:
            adj[x].add(t)
            adj[t].add(x)
            deg[x] += 1
            deg[t] += 1
    return [sorted(a) for a in adj]


def make_paper_graph(
    model: str,
    n: int,
    param: float,
    rng: np.random.Generator,
    positions: npt.ArrayLike | None = None,
    span: int = 100,
) -> Graph:
    """Paper graph by name: ``param`` is ``pr`` (ER, hER) or the attachment count (BA, hBA).

    hER and hBA need the voters' 1-D ``positions`` in ``[0, span)``.
    """
    if model == "ER":
        return er_directed(n, param, rng)
    if model == "hER":
        if positions is None:
            raise ValueError("hER needs voter positions")
        return her_directed(n, param, rng, positions, span)
    if model == "BA":
        return ba_undirected(n, int(param), rng)
    if model == "hBA":
        if positions is None:
            raise ValueError("hBA needs voter positions")
        return ba_undirected(n, int(param), rng, positions, span, homophily=True)
    raise ValueError(f"unknown graph {model!r}; choose ER, hER, BA or hBA")


def to_matrix(graph: Graph) -> np.ndarray:
    """0/1 observation matrix ``A[i, j] = 1`` if ``i`` observes ``j`` (the ``W`` layout)."""
    n = len(graph)
    A = np.zeros((n, n))
    for i, out in enumerate(graph):
        A[i, out] = 1.0
    return A
