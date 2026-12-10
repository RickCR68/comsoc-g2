"""Matplotlib views of networks, edge weights and profiles, for the notebooks."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter, ScalarFormatter

from . import graphs, profiles
from .types import Profile, WeightMatrix

# Categorical colours, always assigned in this order.
CATEGORICAL = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
TEXT, TEXT_2, GRID, EDGE = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
BLUES = LinearSegmentedColormap.from_list(
    "wnv_blues", ["#f5f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)


def _ax(ax: Axes | None, size: tuple[float, float] = (5, 4)) -> Axes:
    return plt.subplots(figsize=size)[1] if ax is None else ax


def style(ax: Axes, grid: bool = True) -> Axes:
    """Recessive axes: no top/right spines, light grid, grey tick labels."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(EDGE)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.title.set_color(TEXT)
    if grid:
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    return ax


def layout(
    G: nx.Graph, seed: int = 0, circular: bool = False
) -> dict[int, npt.NDArray[np.float64]]:
    """Node positions: on a circle (good for rings) or force-directed."""
    pos = nx.circular_layout(G) if circular else nx.spring_layout(G, seed=seed, iterations=100)
    return {i: np.array(p) for i, p in pos.items()}


# ------------------------------------------------------------------- networks


def draw_network(
    G: nx.Graph,
    W: WeightMatrix | None = None,
    groups: Sequence[int] | npt.ArrayLike | None = None,
    group_label: str = "group",
    ax: Axes | None = None,
    pos: dict[int, npt.NDArray[np.float64]] | None = None,
    seed: int = 0,
) -> Axes:
    """Draw a network: edge width and darkness show the weight, node size the degree.

    Drawn undirected; an edge shows the mean weight of the arcs it stands for.
    """
    ax = _ax(ax, (5, 5))
    U = G.to_undirected()
    pos = layout(U, seed) if pos is None else pos
    edges = np.array(U.edges(), dtype=int).reshape(-1, 2)
    segs = [(pos[i], pos[j]) for i, j in edges]
    if W is None:  # no weights: thin grey edges
        ax.add_collection(LineCollection(segs, linewidths=0.6, colors=EDGE, zorder=1))
    else:
        w_ij, w_ji = W[edges[:, 0], edges[:, 1]], W[edges[:, 1], edges[:, 0]]
        w = (w_ij + w_ji) / np.maximum((w_ij > 0).astype(int) + (w_ji > 0), 1)
        order = np.argsort(w)  # strong edges on top
        ax.add_collection(
            LineCollection(
                [segs[k] for k in order],
                linewidths=0.2 + 2.3 * w[order],
                colors=BLUES(0.25 + 0.75 * w[order]),
                zorder=1,
            )
        )
    deg = np.array([U.degree(i) for i in U.nodes])
    size = 8 + 45 * deg / max(deg.max(), 1)
    xy = np.array([pos[i] for i in U.nodes])
    has_groups = groups is not None
    g = np.asarray(groups, dtype=int) if has_groups else np.zeros(len(xy), dtype=int)
    k = int(g.max()) + 1
    for c in range(k):
        sel = g == c
        ax.scatter(
            xy[sel, 0],
            xy[sel, 1],
            s=size[sel],
            zorder=2,
            color=CATEGORICAL[c % 8] if has_groups else TEXT_2,
            marker=MARKERS[c % 8] if has_groups and k > 3 else "o",
            edgecolors="white",
            linewidths=0.6,
            label=f"{group_label} {c}",
        )
    if has_groups and k > 1:
        ax.legend(
            frameon=False,
            fontsize=8,
            loc="upper left",
            bbox_to_anchor=(1.0, 1.0),
            labelcolor=TEXT_2,
        )
    ax.set_aspect("equal")
    ax.axis("off")
    ax.autoscale_view()
    return ax


def describe_graph(G: nx.Graph, max_nodes_for_paths: int = 2000) -> dict[str, float]:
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


def topology_gallery(
    n: int = 60,
    avg_degree: float = 4,
    topologies: Sequence[graphs.Topology] | None = None,
    seed: int = 0,
) -> Figure:
    """Draw every topology at the same size and mean degree."""
    names = list(topologies or graphs.GENERAL)
    cols = 3
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.5 * rows))
    for ax, name in zip(axes.flat, names, strict=False):
        G = graphs.make_graph(name, n, avg_degree, rng=seed)
        groups = [G.nodes[i]["block"] for i in G] if name == "sbm" else None
        pos = layout(G, seed, circular=name in ("ws", "regular"))
        draw_network(G, groups=groups, group_label="block", ax=ax, pos=pos)
        d = describe_graph(G)
        ax.set_title(
            f"{name}\nclustering {d['clustering']:.2f} · degree CV {d['degree_cv']:.2f}",
            fontsize=9,
            color=TEXT,
        )
        if ax.get_legend():
            ax.get_legend().remove()
    for ax in list(axes.flat)[len(names) :]:
        ax.axis("off")
    fig.tight_layout()
    return fig


# -------------------------------------------------------------------- weights


def weight_matrix(
    W: WeightMatrix, order: npt.ArrayLike | None = None, ax: Axes | None = None
) -> Axes:
    """Heatmap of ``W`` (rows observe columns), optionally reordered."""
    ax = _ax(ax, (4.5, 4))
    idx = np.arange(len(W)) if order is None else np.asarray(order)
    im = ax.imshow(W[np.ix_(idx, idx)], cmap=BLUES, vmin=0, vmax=1, interpolation="nearest")
    ax.grid(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("w_ij = P(i observes j)", color=TEXT_2, fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=TEXT_2)
    ax.set_xlabel("observed voter j", color=TEXT_2, fontsize=8)
    ax.set_ylabel("observer i", color=TEXT_2, fontsize=8)
    ax.tick_params(labelsize=7, colors=TEXT_2)
    return ax


def weight_asymmetry(W: WeightMatrix, ax: Axes | None = None) -> Axes:
    """Plot ``w_ij`` against ``w_ji``; symmetric weights lie on the diagonal."""
    ax = style(_ax(ax, (4, 4)))
    i, j = np.nonzero(np.triu(W + W.T))
    ax.plot([0, 1], [0, 1], color=EDGE, linewidth=1, linestyle="--", zorder=1)
    ax.scatter(W[i, j], W[j, i], s=10, color=CATEGORICAL[0], alpha=0.5, linewidths=0)
    ax.set(xlim=(0, 1.02), ylim=(0, 1.02), aspect="equal")
    ax.set_xlabel("w_ij (i observes j)", color=TEXT_2, fontsize=8)
    ax.set_ylabel("w_ji (j observes i)", color=TEXT_2, fontsize=8)
    return ax


def weight_vs_degree(G: nx.Graph, W: WeightMatrix, ax: Axes | None = None) -> Axes:
    """Plot each voter's mean arc weight against its degree."""
    ax = style(_ax(ax, (4.5, 3.5)))
    deg = np.array([G.out_degree(i) for i in range(len(W))])
    mean_out = np.where(deg > 0, W.sum(axis=1) / np.maximum(deg, 1), np.nan)
    ax.scatter(deg, mean_out, s=12, color=CATEGORICAL[0], alpha=0.6, linewidths=0)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500) if deg.min() <= t <= deg.max()]
    ax.set_xticks(ticks)
    ax.set_xlabel("degree (log scale)", color=TEXT_2, fontsize=8)
    ax.set_ylabel("mean weight of own arcs", color=TEXT_2, fontsize=8)
    return ax


# ------------------------------------------------------------------- profiles


def position_heatmap(profile: Profile, ax: Axes | None = None, annotate: bool = True) -> Axes:
    """Share of voters placing each alternative (row) at each position (column)."""
    ax = _ax(ax, (3.6, 3))
    m = profile.shape[1]
    pos = profiles.positions(profile)
    share = np.stack([np.bincount(pos[:, a], minlength=m) for a in range(m)]) / len(profile)
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    ax.grid(False)
    if annotate and m <= 8:
        for a in range(m):
            for k in range(m):
                colour = "white" if share[a, k] > 0.55 else TEXT
                ax.text(
                    k, a, f"{share[a, k]:.2f}", ha="center", va="center", fontsize=7, color=colour
                )
    ax.set_xticks(range(m), [f"{k + 1}" for k in range(m)])
    ax.set_yticks(range(m), [f"alt {a}" for a in range(m)])
    ax.set_xlabel("position in ranking (1 = top)", color=TEXT_2, fontsize=8)
    ax.tick_params(labelsize=7, colors=TEXT_2, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax
