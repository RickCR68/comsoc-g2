import networkx as nx
import numpy as np
import pytest

from wnv import graphs

N, K = 200, 8


@pytest.mark.parametrize("topology", sorted(graphs.TOPOLOGIES))
def test_every_topology_is_simple_connected_on_n_nodes(topology):
    G = graphs.make_graph(topology, N, K, rng=1)
    assert G.number_of_nodes() == N
    assert sorted(G.nodes) == list(range(N))
    assert nx.is_connected(G)
    assert nx.number_of_selfloops(G) == 0
    assert not G.is_directed()


@pytest.mark.parametrize("topology", ["er", "ws", "ba", "holme_kim", "sbm", "regular"])
def test_mean_degree_matches_target(topology):
    degs = [
        graphs.describe(graphs.make_graph(topology, N, K, rng=s))["mean_degree"] for s in range(5)
    ]
    assert np.mean(degs) == pytest.approx(K, rel=0.1)


def test_exact_degrees_for_lattice_like_models():
    assert set(dict(graphs.make_graph("regular", N, K, rng=0).degree()).values()) == {K}
    assert graphs.make_graph("ws", N, K, rng=0).number_of_edges() == N * K // 2


def test_same_seed_same_graph():
    a = graphs.make_graph("ba", N, K, rng=42)
    b = graphs.make_graph("ba", N, K, rng=42)
    assert set(a.edges) == set(b.edges)


def test_sbm_mixing_parameter_is_respected():
    mixing = 0.2
    G = graphs.make_graph("sbm", 400, 10, rng=3, blocks=2, mixing=mixing)
    block = nx.get_node_attributes(G, "block")
    between = np.mean([block[i] != block[j] for i, j in G.edges])
    assert between == pytest.approx(mixing, abs=0.04)


def test_ba_is_more_heterogeneous_than_er():
    er = graphs.describe(graphs.make_graph("er", 500, K, rng=0))
    ba = graphs.describe(graphs.make_graph("ba", 500, K, rng=0))
    assert ba["degree_cv"] > 2 * er["degree_cv"]


def test_unknown_topology_raises():
    with pytest.raises(ValueError, match="unknown topology"):
        graphs.make_graph("nope", 10, 2)


# ------------------------------------------------- Tsang & Larson (2016) graphs


@pytest.mark.parametrize("model", ["ER", "hER", "BA", "hBA"])
def test_paper_graphs_have_the_paper_mean_out_degree(model):
    n, deg = 169, 12
    positions = np.random.default_rng(1).integers(0, 100, size=n)
    g = graphs.make_paper_graph(
        model, n, graphs.PAPER_PARAMS[model][deg], np.random.default_rng(0), positions=positions
    )
    assert len(g) == n
    assert all(i not in out for i, out in enumerate(g))  # no self-loops
    # The paper doubles the arc probability for hER to compensate for homophily, but the mean
    # homophily factor is 2/3 for uniform positions, so hER ends up with 4/3 of the degree.
    expected = deg * 4 / 3 if model == "hER" else deg
    assert np.mean([len(out) for out in g]) == pytest.approx(expected, rel=0.15)


def test_paper_er_is_directed_and_ba_undirected():
    A = graphs.to_matrix(graphs.make_paper_graph("ER", 100, 0.1, np.random.default_rng(0)))
    B = graphs.to_matrix(graphs.make_paper_graph("BA", 100, 4, np.random.default_rng(0)))
    assert not np.array_equal(A, A.T)
    assert np.array_equal(B, B.T)


def test_paper_her_links_similar_voters_more_often():
    n = 300
    positions = np.random.default_rng(2).integers(0, 100, size=n)
    g = graphs.make_paper_graph("hER", n, 0.2, np.random.default_rng(0), positions=positions)
    linked = [abs(positions[i] - positions[j]) for i, out in enumerate(g) for j in out]
    all_pairs = np.abs(positions[:, None] - positions[None, :])[~np.eye(n, dtype=bool)]
    assert np.mean(linked) < np.mean(all_pairs)


def test_paper_homophilous_graphs_need_positions():
    with pytest.raises(ValueError, match="positions"):
        graphs.make_paper_graph("hBA", 50, 4, np.random.default_rng(0))
