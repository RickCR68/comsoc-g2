"""Network topologies, built by name with :func:`make_graph`.

Every graph is directed:
    - an arc i -> j means "i observes j";
    - undirected shapes have both arcs.

Two families:
    - ``tl_*``: Tsang & Larson's (2016) graphs, ported from Tsang's D code with the same
      random-number order; drawn once, as there, so they may be disconnected;
    - the general shapes: networkx generators at a given mean degree, redrawn until connected.

Adding a shape:
    - add its name to ``Topology`` and a case to ``make_graph``;
    - add its parameters to ``make_graph``'s keywords;
    - put group or role labels on the nodes, as ``sbm`` does with "block";
    - add it to docs/MODEL.md.
"""

from __future__ import annotations

from typing import Literal, assert_never

import networkx as nx
import numpy as np
import numpy.typing as npt

from .types import RNGLike

Topology = Literal[
    "tl_er",
    "tl_her",
    "tl_ba",
    "tl_hba",
    "er",
    "ws",
    "ba",
    "holme_kim",
    "sbm",
    "regular",
    "complete",
]
GENERAL: tuple[Topology, ...] = ("er", "ws", "ba", "holme_kim", "sbm", "regular", "complete")
PAPER: tuple[Topology, ...] = ("tl_er", "tl_her", "tl_ba", "tl_hba")
MAX_TRIES = 100  # attempts at a connected graph

PAPER_DEGREES = [8, 12, 16, 20, 24, 28]  # the paper's mean out-degrees (thesis fn. 3)
# the paper's exact generator parameters:
# make_graph("tl_er", 169, 8, **PAPER_PARAMS["tl_er"][8])
PAPER_PARAMS: dict[str, dict[int, dict[str, float]]] = {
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
    rewire: float = 0.1,
    triad_prob: float = 0.5,
    blocks: int = 2,
    mixing: float = 0.1,
) -> nx.DiGraph:
    """Build a topology by name, as a directed graph (arc i -> j: i observes j).

    Keywords, each for the topologies named:
    - ``positions``, ``span``: the voters' 1-D positions on ``0..span-1`` (tl_her, tl_hba);
    - ``pr``: arc probability, by default from ``avg_degree`` (tl_er, tl_her);
    - ``attach``: links of each new voter, by default ``avg_degree / 2`` (tl_ba, tl_hba);
    - ``rewire``: chance that a link is rewired (ws);
    - ``triad_prob``: chance that a link closes a triangle (holme_kim);
    - ``blocks``, ``mixing``: number of communities, share of links between them (sbm).
    """
    rng = np.random.default_rng(rng)
    for _ in range(MAX_TRIES):
        match topology:
            # Tsang & Larson's graphs: one draw, as in the D code
            case "tl_er":
                return tl_er(n, avg_degree, rng, pr)
            case "tl_her" if positions is not None:
                return tl_her(n, avg_degree, rng, positions=positions, pr=pr, span=span)
            case "tl_ba":
                return tl_ba(n, avg_degree, rng, attach).to_directed()
            case "tl_hba" if positions is not None:
                G = tl_hba(n, avg_degree, rng, positions=positions, attach=attach, span=span)
                return G.to_directed()
            case "tl_her" | "tl_hba":
                raise ValueError(f"topology {topology!r} needs the voters' positions")
            # the general shapes: redrawn until every voter is in one component (thesis §2.5.1)
            case "er":  # Erdős–Rényi G(n, p) with p = avg_degree / (n - 1)
                G = nx.gnp_random_graph(n, avg_degree / (n - 1), seed=rng)
            case "ws":  # Watts–Strogatz ring with avg_degree rounded to even
                G = nx.watts_strogatz_graph(n, max(2, 2 * round(avg_degree / 2)), rewire, seed=rng)
            case "ba":  # Barabási–Albert: each new voter links to avg_degree / 2 others
                G = nx.barabasi_albert_graph(n, max(1, round(avg_degree / 2)), seed=rng)
            case "holme_kim":  # Barabási–Albert where links close triangles
                G = nx.powerlaw_cluster_graph(
                    n, max(1, round(avg_degree / 2)), triad_prob, seed=rng
                )
            case "sbm":  # stochastic block model with equal communities
                sizes, P = sbm_blocks(n, avg_degree, blocks, mixing)
                # nx.Graph(...) drops the partition attribute but keeps the node attribute "block"
                G = nx.Graph(nx.stochastic_block_model(sizes, P, seed=rng))
            case "regular":  # random graph where every voter has degree round(avg_degree)
                G = nx.random_regular_graph(round(avg_degree), n, seed=rng)
            case "complete":  # avg_degree is ignored
                G = nx.complete_graph(n)
            case _:
                assert_never(topology)
        if nx.is_connected(G):
            return G.to_directed()
    raise RuntimeError(
        f"no connected {topology} graph after {MAX_TRIES} tries; increase avg_degree "
        "(ER needs roughly avg_degree > ln n)"
    )


def sbm_blocks(
    n: int, avg_degree: float, blocks: int, mixing: float
) -> tuple[list[int], list[list[float]]]:
    """Sizes and link probabilities of ``blocks`` equal communities with mean degree
    ``avg_degree``, a share ``mixing`` of whose links leave the community."""
    sizes = [n // blocks + (1 if b < n % blocks else 0) for b in range(blocks)]
    size = n / blocks
    P = np.full((blocks, blocks), avg_degree * mixing / (n - size))
    np.fill_diagonal(P, avg_degree * (1 - mixing) / (size - 1))
    return sizes, np.clip(P, 0.0, 1.0).tolist()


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


def _homophily(positions: npt.ArrayLike, span: int) -> np.ndarray:
    """Homophily factor ``h_ij = (span - |p_i - p_j|) / span``."""
    p = np.asarray(positions, float)
    return np.asarray((span - np.abs(p[:, None] - p[None, :])) / span, dtype=float)


def _arcs_from(A: np.ndarray) -> nx.DiGraph:
    """Directed graph on nodes 0..n-1 with an arc i -> j wherever ``A[i, j]``."""
    np.fill_diagonal(A, False)
    return nx.from_numpy_array(A, create_using=nx.DiGraph)


# The two roulettes and the two homophily formulas look alike, but each follows the D code's
# arithmetic, so the draws are identical to it.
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
