from typing import get_args

import networkx as nx
import numpy as np
import pytest

from wnv.scenario import graphs, profiles, weights


@pytest.fixture
def network():
    return graphs.make_graph("tl_er", 300, 8, rng=0)  # directed: one-way and reciprocal edges


@pytest.fixture
def rankings():
    return profiles.impartial_culture(300, 4, rng=2)  # the voters' true rankings


@pytest.fixture
def adjacency(network):
    return nx.to_numpy_array(network) > 0


class TestMakeWeights:
    @pytest.mark.parametrize("scheme", get_args(weights.Scheme))
    def test_puts_a_probability_on_every_arc_and_nothing_elsewhere(
        self, network, adjacency, rankings, scheme
    ):
        observation_weights = weights.make_weights(scheme, network, rng=1, rankings=rankings)
        assert np.array_equal(observation_weights > 0, adjacency) and observation_weights.max() <= 1

    class TestRejects:
        def test_an_unknown_scheme_and_names_the_known_ones(self, network):
            with pytest.raises(ValueError, match="unknown scheme 'overlap'.*constant"):
                weights.make_weights("overlap", network)

        @pytest.mark.parametrize("scheme", get_args(weights.Scheme))
        def test_a_parameter_the_scheme_does_not_take(self, network, rankings, scheme):
            with pytest.raises(TypeError, match="bogus"):
                weights.make_weights(scheme, network, rng=1, rankings=rankings, bogus=1)

        def test_a_parameter_of_another_scheme(self, network):
            with pytest.raises(TypeError, match="mean"):
                weights.make_weights("constant", network, mean=0.5)


class TestConstant:
    @pytest.mark.parametrize("p", [0.0, 1.5])
    def test_rejects_a_weight_outside_zero_and_one(self, network, p):
        with pytest.raises(ValueError, match="p must"):
            weights.constant(network, p=p)

    def test_puts_the_arcs_voter_i_observes_in_row_i_whatever_the_node_order(self):
        network = nx.DiGraph([(1, 0)])  # node 1 comes first
        assert weights.constant(network).tolist() == [[0.0, 0.0], [1.0, 0.0]]

    def test_ignores_weights_stored_on_the_edges(self):
        network = nx.DiGraph([(0, 1, {"weight": 5}), (1, 0)])
        assert weights.constant(network, p=0.5).tolist() == [[0.0, 0.5], [0.5, 0.0]]

    def test_with_weight_one_is_the_unweighted_model(self, network):
        assert np.array_equal(weights.constant(network, p=1.0), nx.to_numpy_array(network))


class TestBeta:
    def test_rejects_an_undirected_graph(self):
        with pytest.raises(ValueError, match="directed"):
            weights.beta(nx.cycle_graph(5))

    def test_rejects_a_mean_outside_zero_and_one(self, network):
        with pytest.raises(ValueError, match="mean"):
            weights.beta(network, mean=1.0)

    @pytest.fixture
    def w(self, network):
        observation_weights = weights.beta(network, rng=0, mean=0.3, concentration=5)
        return observation_weights[observation_weights > 0]

    def test_has_the_set_mean(self, w):
        assert w.mean() == pytest.approx(0.3, abs=0.02)

    def test_has_the_variance_of_its_concentration(self, w):
        assert w.var() == pytest.approx(0.3 * 0.7 / 6, rel=0.2)

    def test_has_concentration_four_by_default(self, network):
        observation_weights = weights.beta(network, rng=0, symmetric=False)
        w = observation_weights[observation_weights > 0]
        assert w.var() == pytest.approx(0.5 * 0.5 / 5, rel=0.08)  # concentration 5 would give 0.042

    def test_gives_no_weights_to_a_graph_without_arcs(self):
        network = nx.empty_graph(3, create_using=nx.DiGraph)
        assert np.array_equal(weights.beta(network, rng=0), np.zeros((3, 3)))

    def test_gives_reciprocal_arcs_one_weight(self, network, adjacency):
        observation_weights = weights.beta(network, rng=0)
        both = adjacency & adjacency.T
        assert both.any() and np.array_equal(observation_weights[both], observation_weights.T[both])

    def test_draws_each_arc_on_its_own_when_not_symmetric(self, network, adjacency):
        observation_weights = weights.beta(network, rng=0, symmetric=False)
        both = adjacency & adjacency.T
        assert not np.allclose(observation_weights[both], observation_weights.T[both])

    def test_keeps_an_arc_whose_draw_is_zero(self, network, adjacency):
        # most draws underflow to 0
        observation_weights = weights.beta(network, rng=0, mean=0.01, concentration=0.01)
        assert observation_weights[adjacency].min() > 0


class TestAttention:
    @pytest.fixture
    def observation_weights(self, network):
        return weights.attention(network, mean=0.3)

    def test_has_the_set_mean_over_the_arcs(self, observation_weights, adjacency):
        assert observation_weights[adjacency].mean() == pytest.approx(0.3)

    def test_splits_each_voters_attention_evenly_over_her_neighbours(
        self, observation_weights, adjacency
    ):
        # one weight per observer, and weight times out-degree the same for every voter below 1
        degree = adjacency.sum(axis=1)
        per_voter = observation_weights.max(axis=1)
        observes = degree > 0
        assert np.allclose(
            observation_weights[adjacency],
            np.broadcast_to(per_voter[:, None], observation_weights.shape)[adjacency],
        )
        budget = (per_voter * degree)[observes & (per_voter < 1)]
        assert np.allclose(budget, budget[0])

    def test_keeps_the_arc_of_a_voter_with_one_neighbour(self):
        network = nx.DiGraph([(0, 1), (1, 0), (1, 2), (2, 1)])  # voters 0 and 2 observe only 1
        assert np.all(weights.attention(network, mean=0.5)[nx.to_numpy_array(network) > 0] > 0)


class TestHomophily:
    def test_needs_the_voters_profile(self, network):
        with pytest.raises(ValueError, match="rankings"):
            weights.make_weights("homophily", network)

    def test_gives_voters_with_closer_rankings_more_weight(self, network, adjacency, rankings):
        observation_weights = weights.homophily(network, rankings, mean=0.3)
        m = rankings.shape[1]
        similarity = 1 - profiles.swap_distances(rankings, rankings) / (m * (m - 1) / 2)
        order = np.argsort(similarity[adjacency], kind="stable")
        assert np.all(np.diff(observation_weights[adjacency][order]) >= 0)

    def test_rejects_a_negative_strength(self, network, rankings):
        with pytest.raises(ValueError, match="strength"):
            weights.homophily(network, rankings, strength=-1.0)

    @pytest.mark.parametrize(
        "strength, ratio", [(None, 2 / 3), (2.0, 4 / 9)], ids=["default", "strength 2"]
    )
    def test_weighs_an_arc_by_similarity_to_the_power_strength(self, strength, ratio):
        # voter 0 observes voter 1 (her ranking, similarity 1) and voter 2 (one swap away, 2/3)
        network = nx.DiGraph([(0, 1), (0, 2)])
        rankings = np.array([[0, 1, 2], [0, 1, 2], [1, 0, 2]])
        params = {} if strength is None else {"strength": strength}
        observation_weights = weights.homophily(network, rankings, mean=0.1, **params)
        assert observation_weights[0, 2] / observation_weights[0, 1] == pytest.approx(ratio)

    def test_with_strength_zero_is_one_weight_everywhere(self, network, adjacency, rankings):
        assert np.allclose(
            weights.homophily(network, rankings, mean=0.3, strength=0.0)[adjacency], 0.3
        )


class TestCalibrateMean:
    @pytest.fixture
    def observation_weights(self, network):
        return weights.beta(network, rng=1, mean=0.4, concentration=1.0)  # widely spread weights

    @pytest.mark.parametrize("target", [0.0, weights.MIN_WEIGHT, 1.5])
    def test_rejects_a_target_outside_min_weight_and_one(self, observation_weights, target):
        with pytest.raises(ValueError, match="target"):
            weights.calibrate_mean(observation_weights, target)

    def test_with_target_one_gives_every_arc_weight_one(self, observation_weights, adjacency):
        assert np.all(weights.calibrate_mean(observation_weights, 1.0)[adjacency] == 1.0)

    @pytest.mark.parametrize("target", [0.2, 0.8])  # 0.8 pushes many weights against 1
    def test_hits_the_target_mean_over_the_arcs(self, observation_weights, target):
        assert weights.calibrate_mean(observation_weights, target)[
            observation_weights > 0
        ].mean() == pytest.approx(target)

    def test_keeps_every_arc_and_adds_none(self, observation_weights, adjacency):
        assert np.array_equal(weights.calibrate_mean(observation_weights, 0.8) > 0, adjacency)

    def test_keeps_the_order_of_the_weights(self, observation_weights):
        # one factor for every edge never swaps two of them (ties at 1 aside)
        before, after = (
            observation_weights[observation_weights > 0],
            weights.calibrate_mean(observation_weights, 0.2)[observation_weights > 0],
        )
        assert np.all(np.diff(after[np.argsort(before, kind="stable")]) >= 0)
