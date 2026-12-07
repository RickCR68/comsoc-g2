import networkx as nx
import numpy as np
import pytest

from wnv import graphs

N, K = 200, 8
POSITIONS = np.random.default_rng(1).integers(0, 100, size=N)


def build(topology, n=N, k=K, rng=1, **params):
    if topology in ("tl_her", "tl_hba"):
        params.setdefault("positions", POSITIONS[:n])
    return graphs.make_graph(topology, n, k, rng=rng, **params)


@pytest.mark.parametrize("topology", sorted(graphs.TOPOLOGIES))
def test_every_topology_is_a_directed_graph_on_n_nodes(topology):
    G = build(topology)
    assert G.is_directed()
    assert sorted(G.nodes) == list(range(N))
    assert nx.number_of_selfloops(G) == 0


@pytest.mark.parametrize("topology", graphs.GENERAL)
def test_general_shapes_are_connected_with_both_arcs(topology):
    G = build(topology)
    assert nx.is_connected(G.to_undirected())
    assert all(G.has_edge(j, i) for i, j in G.edges)


@pytest.mark.parametrize("topology", ["er", "ws", "ba", "holme_kim", "sbm", "regular"])
def test_mean_degree_matches_target(topology):
    degs = [graphs.describe(build(topology, rng=s))["mean_degree"] for s in range(5)]
    assert np.mean(degs) == pytest.approx(K, rel=0.1)


def test_exact_degrees_for_lattice_like_models():
    assert set(dict(build("regular", rng=0).out_degree()).values()) == {K}
    assert build("ws", rng=0).number_of_edges() == N * K  # both arcs of every edge


def test_same_seed_same_graph():
    assert set(build("ba", rng=42).edges) == set(build("ba", rng=42).edges)


def test_sbm_mixing_parameter_is_respected():
    mixing = 0.2
    G = build("sbm", 400, 10, rng=3, blocks=2, mixing=mixing)
    block = nx.get_node_attributes(G, "block")
    between = np.mean([block[i] != block[j] for i, j in G.edges])
    assert between == pytest.approx(mixing, abs=0.04)


def test_ba_is_more_heterogeneous_than_er():
    er = graphs.describe(build("er", 500, rng=0))
    ba = graphs.describe(build("ba", 500, rng=0))
    assert ba["degree_cv"] > 2 * er["degree_cv"]


def test_unknown_topology_raises():
    with pytest.raises(ValueError, match="unknown topology"):
        graphs.make_graph("nope", 10, 2)


# ------------------------------------------------- Tsang & Larson (2016) graphs


@pytest.mark.parametrize("topology", graphs.PAPER)
def test_paper_graphs_have_the_paper_mean_out_degree(topology):
    n, deg = 169, 12
    G = build(topology, n, deg, rng=0, **graphs.PAPER_PARAMS[topology][deg])
    # The paper doubles the arc probability for hER to compensate for homophily, but the mean
    # homophily factor is 2/3 for uniform positions, so hER ends up with 4/3 of the degree.
    expected = deg * 4 / 3 if topology == "tl_her" else deg
    assert graphs.describe(G)["mean_degree"] == pytest.approx(expected, rel=0.15)


def test_paper_er_is_directed_and_ba_undirected():
    A = nx.to_numpy_array(build("tl_er", 100, rng=0, pr=0.1))
    B = nx.to_numpy_array(build("tl_ba", 100, rng=0, attach=4))
    assert not np.array_equal(A, A.T)
    assert np.array_equal(B, B.T)


def test_paper_her_links_similar_voters_more_often():
    positions = np.random.default_rng(2).integers(0, 100, 300)
    G = build("tl_her", 300, rng=0, pr=0.2, positions=positions)
    linked = [abs(positions[i] - positions[j]) for i, j in G.edges]
    all_pairs = np.abs(positions[:, None] - positions[None, :])[~np.eye(300, dtype=bool)]
    assert np.mean(linked) < np.mean(all_pairs)


def test_paper_homophilous_graphs_need_positions():
    with pytest.raises(TypeError, match="positions"):
        graphs.make_graph("tl_hba", 50, 8, rng=0)
