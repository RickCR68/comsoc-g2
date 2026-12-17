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
    """A spatial electorate with these voter positions on 0..99 (the graphs ignore the alternatives)."""
    return profiles.Spatial(np.asarray(positions), np.array([], dtype=int))


def build(topology, n=N, k=K, rng=1, **params):
    if topology in ("tl_her", "tl_hba"):
        params.setdefault("spatial", at(POSITIONS[:n]))
    return graphs.make_graph(topology, n, k, rng=rng, **params)


class TestMakeGraph:
    @pytest.mark.parametrize("topology", get_args(graphs.Topology))
    def test_gives_a_directed_graph_on_n_nodes_for_every_topology(self, topology):
        network = build(topology)
        assert network.is_directed()
        assert sorted(network.nodes) == list(range(N))
        assert nx.number_of_selfloops(network) == 0

    @pytest.mark.parametrize("topology", get_args(graphs.Topology))
    def test_gives_the_same_graph_for_the_same_seed(self, topology):
        assert set(build(topology, rng=42).edges) == set(build(topology, rng=42).edges)

    class TestRejects:
        def test_an_unknown_topology_and_names_the_known_ones(self):
            with pytest.raises(ValueError, match="unknown topology 'er'.*tl_er"):
                graphs.make_graph("er", N, K, rng=1)

        @pytest.mark.parametrize("topology", get_args(graphs.Topology))
        def test_a_parameter_the_topology_does_not_take(self, topology):
            with pytest.raises(TypeError, match="bogus"):
                build(topology, bogus=1)

        def test_shape_parameters_for_a_paper_graph(self):
            with pytest.raises(TypeError, match="rewire"):
                build("tl_er", rewire=0.2)

        def test_a_parameter_of_another_shape(self):
            with pytest.raises(TypeError, match="mixing"):
                build("ws", mixing=0.2)

        def test_a_paper_graph_parameter_for_a_shape(self):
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

    class TestSbm:
        def test_splits_into_two_communities_by_default(self):
            network = graphs.sbm(N, K, np.random.default_rng(0))
            assert set(nx.get_node_attributes(network, "block").values()) == {0, 1}

        @pytest.mark.parametrize("blocks", [1, N], ids=["one community", "one voter each"])
        def test_rejects_one_community_or_one_voter_per_community(self, blocks):
            with pytest.raises(ValueError, match="blocks"):
                build("sbm", blocks=blocks)

        def test_respects_the_mixing_parameter(self):
            mixing = 0.2
            network = build("sbm", 400, 10, rng=3, blocks=2, mixing=mixing)
            block = nx.get_node_attributes(network, "block")
            between = np.mean([block[i] != block[j] for i, j in network.edges])
            assert between == pytest.approx(mixing, abs=0.04)

        def test_hits_the_mean_degree_with_communities_of_five_voters(self):
            # each voter has 4 possible neighbours inside her community, so p_in = 2 / 4
            network = graphs.sbm(1000, 2, np.random.default_rng(0), blocks=200, mixing=0)
            assert 2 * network.number_of_edges() / 1000 == pytest.approx(2, rel=0.05)

        def test_links_every_pair_when_the_degree_asks_for_more_than_n_minus_1_neighbours(self):
            network = graphs.sbm(20, 25, np.random.default_rng(0), mixing=0.5)
            assert network.number_of_edges() == 20 * 19 // 2


class TestPaperGraphs:
    @pytest.mark.parametrize("topology", graphs.PAPER_PARAMS)
    def test_have_the_papers_mean_out_degree(self, topology):
        n, deg = 169, 12
        network = build(topology, n, deg, rng=0, **graphs.PAPER_PARAMS[topology][deg])
        # The paper doubles the edge probability for hER to compensate for homophily, but the mean
        # homophily factor is 2/3 for uniform positions, so hER ends up with 4/3 of the degree.
        expected = deg * 4 / 3 if topology == "tl_her" else deg
        assert mean_out_degree(network) == pytest.approx(expected, rel=0.15)

    def test_link_similar_voters_more_often_under_homophily(self):
        positions = np.random.default_rng(2).integers(0, 100, 300)
        network = build("tl_her", 300, rng=0, pr=0.2, spatial=at(positions))
        adjacent = [abs(positions[i] - positions[j]) for i, j in network.edges]
        all_pairs = np.abs(positions[:, None] - positions[None, :])[~np.eye(300, dtype=bool)]
        assert np.mean(adjacent) < np.mean(all_pairs)

    def test_need_positions_when_homophilous(self):
        with pytest.raises(ValueError, match="positions"):
            graphs.make_graph("tl_hba", 50, 8, rng=0)

    class TestEr:
        def test_is_directed(self):
            adjacency = nx.to_numpy_array(build("tl_er", 100, rng=0, pr=0.1))
            assert not np.array_equal(adjacency, adjacency.T)

        @pytest.mark.parametrize("homophilous", [False, True], ids=["ER", "hER"])
        def test_defaults_the_probability_to_degree_over_n_minus_1_doubled_under_homophily(
            self, homophilous
        ):
            positions = {"positions": POSITIONS} if homophilous else {}
            pr = (2 if homophilous else 1) * K / (N - 1)
            derived = graphs.tl_er(N, K, np.random.default_rng(0), **positions)
            given = graphs.tl_er(N, K, np.random.default_rng(0), pr=pr, **positions)
            assert set(derived.edges) == set(given.edges)

    class TestBa:
        def test_is_undirected(self):
            adjacency = nx.to_numpy_array(build("tl_ba", 100, rng=0, attach=4))
            assert np.array_equal(adjacency, adjacency.T)

        @pytest.mark.parametrize("k, attach", [(8, 4), (1, 1)], ids=["degree 8", "degree 1"])
        def test_attaches_half_the_degree_by_default_at_least_one(self, k, attach):
            derived = graphs.tl_ba(N, k, np.random.default_rng(0))
            given = graphs.tl_ba(N, k, np.random.default_rng(0), attach=attach)
            assert set(derived.edges) == set(given.edges)

        def test_grows_from_a_link_between_the_first_two_voters(self):
            assert graphs.tl_ba(10, 4, np.random.default_rng(0)).has_edge(0, 1)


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

    class TestDouble:
        # weights 3 and 1: after index 0 only 1 is left, so it stops; after index 1, 3 is left,
        # so it draws index 0 too; equal weights: it stops after either index
        @pytest.mark.parametrize(
            "weights, outcomes",
            [([3.0, 1.0], {(0,), (1, 0)}), ([1.0, 1.0], {(0,), (1,)})],
            ids=["more", "equal"],
        )
        def test_stops_once_the_drawn_weight_reaches_what_is_left(self, weights, outcomes):
            draws = [
                tuple(graphs.roulette_double(np.array(weights), 2, np.random.default_rng(s)))
                for s in range(40)
            ]
            assert set(draws) == outcomes
