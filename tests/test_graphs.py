from typing import get_args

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


class TestMakeGraph:
    @pytest.mark.parametrize("topology", get_args(graphs.Topology))
    def test_gives_a_directed_graph_on_n_nodes_for_every_topology(self, topology):
        G = build(topology)
        assert G.is_directed()
        assert sorted(G.nodes) == list(range(N))
        assert nx.number_of_selfloops(G) == 0

    def test_gives_the_same_graph_for_the_same_seed(self):
        assert set(build("ba", rng=42).edges) == set(build("ba", rng=42).edges)

    def test_rejects_an_unknown_topology(self):
        with pytest.raises(AssertionError, match="nope"):
            graphs.make_graph("nope", 10, 2)


class TestGeneralShapes:
    @pytest.mark.parametrize("topology", graphs.GENERAL)
    def test_are_connected(self, topology):
        assert nx.is_connected(build(topology).to_undirected())

    @pytest.mark.parametrize("topology", graphs.GENERAL)
    def test_have_both_arcs_of_every_link(self, topology):
        G = build(topology)
        assert all(G.has_edge(j, i) for i, j in G.edges)

    @pytest.mark.parametrize("topology", ["er", "ws", "ba", "holme_kim", "sbm", "regular"])
    def test_hit_the_target_mean_degree(self, topology):
        degs = [graphs.describe(build(topology, rng=s))["mean_degree"] for s in range(5)]
        assert np.mean(degs) == pytest.approx(K, rel=0.1)

    def test_give_every_voter_the_target_degree_when_regular(self):
        assert set(dict(build("regular", rng=0).out_degree()).values()) == {K}

    def test_keep_the_lattices_number_of_links_when_small_world(self):
        assert build("ws", rng=0).number_of_edges() == N * K  # both arcs of every link

    def test_respect_the_sbm_mixing_parameter(self):
        mixing = 0.2
        G = build("sbm", 400, 10, rng=3, blocks=2, mixing=mixing)
        block = nx.get_node_attributes(G, "block")
        between = np.mean([block[i] != block[j] for i, j in G.edges])
        assert between == pytest.approx(mixing, abs=0.04)

    def test_make_ba_more_heterogeneous_than_er(self):
        er = graphs.describe(build("er", 500, rng=0))
        ba = graphs.describe(build("ba", 500, rng=0))
        assert ba["degree_cv"] > 2 * er["degree_cv"]


class TestSbmBlocks:
    def test_give_every_voter_the_target_mean_degree(self):
        sizes, P = graphs.sbm_blocks(120, 8, 3, 0.2)
        expected = np.array(P) @ sizes - np.diag(P)  # links to every other voter
        assert sum(sizes) == 120 and expected == pytest.approx(8)


class TestPaperGraphs:
    @pytest.mark.parametrize("topology", graphs.PAPER)
    def test_have_the_papers_mean_out_degree(self, topology):
        n, deg = 169, 12
        G = build(topology, n, deg, rng=0, **graphs.PAPER_PARAMS[topology][deg])
        # The paper doubles the arc probability for hER to compensate for homophily, but the mean
        # homophily factor is 2/3 for uniform positions, so hER ends up with 4/3 of the degree.
        expected = deg * 4 / 3 if topology == "tl_her" else deg
        assert graphs.describe(G)["mean_degree"] == pytest.approx(expected, rel=0.15)

    def test_are_directed_for_er(self):
        A = nx.to_numpy_array(build("tl_er", 100, rng=0, pr=0.1))
        assert not np.array_equal(A, A.T)

    def test_are_undirected_for_ba(self):
        B = nx.to_numpy_array(build("tl_ba", 100, rng=0, attach=4))
        assert np.array_equal(B, B.T)

    def test_link_similar_voters_more_often_under_homophily(self):
        positions = np.random.default_rng(2).integers(0, 100, 300)
        G = build("tl_her", 300, rng=0, pr=0.2, positions=positions)
        linked = [abs(positions[i] - positions[j]) for i, j in G.edges]
        all_pairs = np.abs(positions[:, None] - positions[None, :])[~np.eye(300, dtype=bool)]
        assert np.mean(linked) < np.mean(all_pairs)

    def test_need_positions_when_homophilous(self):
        with pytest.raises(ValueError, match="positions"):
            graphs.make_graph("tl_hba", 50, 8, rng=0)


class TestRoulettes:
    def test_draw_distinct_indices_with_positive_weight(self):
        picks = graphs.roulette_int(np.array([2.0, 0.0, 1.0, 3.0]), 3, np.random.default_rng(0))
        assert sorted(picks) == [0, 2, 3]

    def test_stop_when_the_weight_runs_out(self):
        assert graphs.roulette_int(np.array([1.0, 0.0]), 2, np.random.default_rng(0)) == [0]

    def test_draw_in_proportion_to_weight(self):
        rng = np.random.default_rng(0)
        firsts = [graphs.roulette_int(np.array([1.0, 3.0]), 1, rng)[0] for _ in range(4000)]
        assert np.mean(firsts) == pytest.approx(0.75, abs=0.03)

    def test_of_doubles_stop_once_the_drawn_weight_reaches_what_is_left(self):
        # after drawing index 0 (weight 3) only weight 1 is left, so it stops; after index 1
        # (weight 1) weight 3 is left, so it draws index 0 too
        draws = [
            graphs.roulette_double(np.array([3.0, 1.0]), 2, np.random.default_rng(s))
            for s in range(40)
        ]
        assert [0] in draws and all(d in ([0], [1, 0]) for d in draws)
