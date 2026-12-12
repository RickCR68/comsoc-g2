from typing import get_args

import networkx as nx
import numpy as np
import pytest

from wnv.scenario import graphs, profiles

N, K = 200, 8
POSITIONS = np.random.default_rng(1).integers(0, 100, size=N)


def mean_out_degree(network):
    return network.number_of_edges() / network.number_of_nodes()


def at(positions):
    """A spatial electorate with these voter positions on 0..99 (the graphs ignore candidates)."""
    return profiles.Spatial(np.asarray(positions), np.array([], dtype=int), span=100)


def build(topology, n=N, k=K, rng=1, **params):
    if topology in ("tl_her", "tl_hba"):
        params.setdefault("spatial", at(POSITIONS[:n]))
    return graphs.make_graph(topology, n, k, rng=rng, **params)


class TestMakeGraph:
    def test_rejects_an_unknown_topology_and_names_the_known_ones(self):
        with pytest.raises(ValueError, match="unknown topology 'er'.*tl_er"):
            graphs.make_graph("er", N, K, rng=1)

    @pytest.mark.parametrize("topology", get_args(graphs.Topology))
    def test_gives_a_directed_graph_on_n_nodes_for_every_topology(self, topology):
        network = build(topology)
        assert network.is_directed()
        assert sorted(network.nodes) == list(range(N))
        assert nx.number_of_selfloops(network) == 0

    def test_gives_the_same_graph_for_the_same_seed(self):
        assert set(build("ws", rng=42).edges) == set(build("ws", rng=42).edges)

    def test_rejects_shape_parameters_for_a_paper_graph(self):
        with pytest.raises(TypeError, match="rewire"):
            build("tl_er", rewire=0.2)

    def test_rejects_a_parameter_of_another_shape(self):
        with pytest.raises(TypeError, match="mixing"):
            build("ws", mixing=0.2)

    def test_rejects_a_paper_graph_parameter_for_a_shape(self):
        with pytest.raises(TypeError, match="attach"):
            build("regular", attach=4)


class TestGeneralShapes:
    @pytest.mark.parametrize("topology", get_args(graphs.Shape))
    def test_are_connected(self, topology):
        assert nx.is_connected(build(topology).to_undirected())

    def test_give_up_when_no_draw_is_connected(self):
        with pytest.raises(RuntimeError, match="no connected sbm graph"):
            build("sbm", 40, 0.3)

    @pytest.mark.parametrize("topology", get_args(graphs.Shape))
    def test_have_both_arcs_of_every_link(self, topology):
        network = build(topology)
        assert all(network.has_edge(j, i) for i, j in network.edges)

    @pytest.mark.parametrize("topology", get_args(graphs.Shape))
    def test_hit_the_target_mean_degree(self, topology):
        degs = [mean_out_degree(build(topology, rng=s)) for s in range(5)]
        assert np.mean(degs) == pytest.approx(K, rel=0.1)

    @pytest.mark.parametrize("blocks", [1, N])
    def test_reject_an_sbm_with_one_community_or_one_voter_per_community(self, blocks):
        with pytest.raises(ValueError, match="blocks"):
            build("sbm", blocks=blocks)

    def test_respect_the_sbm_mixing_parameter(self):
        mixing = 0.2
        network = build("sbm", 400, 10, rng=3, blocks=2, mixing=mixing)
        block = nx.get_node_attributes(network, "block")
        between = np.mean([block[i] != block[j] for i, j in network.edges])
        assert between == pytest.approx(mixing, abs=0.04)


class TestPaperGraphs:
    @pytest.mark.parametrize("topology", graphs.PAPER_PARAMS)
    def test_have_the_papers_mean_out_degree(self, topology):
        n, deg = 169, 12
        network = build(topology, n, deg, rng=0, **graphs.PAPER_PARAMS[topology][deg])
        # The paper doubles the arc probability for hER to compensate for homophily, but the mean
        # homophily factor is 2/3 for uniform positions, so hER ends up with 4/3 of the degree.
        expected = deg * 4 / 3 if topology == "tl_her" else deg
        assert mean_out_degree(network) == pytest.approx(expected, rel=0.15)

    def test_are_directed_for_er(self):
        adjacency = nx.to_numpy_array(build("tl_er", 100, rng=0, pr=0.1))
        assert not np.array_equal(adjacency, adjacency.T)

    def test_are_undirected_for_ba(self):
        adjacency = nx.to_numpy_array(build("tl_ba", 100, rng=0, attach=4))
        assert np.array_equal(adjacency, adjacency.T)

    def test_link_similar_voters_more_often_under_homophily(self):
        positions = np.random.default_rng(2).integers(0, 100, 300)
        network = build("tl_her", 300, rng=0, pr=0.2, spatial=at(positions))
        linked = [abs(positions[i] - positions[j]) for i, j in network.edges]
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
