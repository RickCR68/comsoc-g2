from typing import get_args

import networkx as nx
import numpy as np
import pytest

from wnv import graphs, profiles, weights


@pytest.fixture
def G():
    return graphs.make_graph("ws", 300, 8, rng=0)


def _support_ok(G, W):
    A = nx.to_numpy_array(G, nodelist=range(G.number_of_nodes())) > 0
    assert np.all(np.diag(W) == 0)
    assert np.all((W > 0) == A), "weights must be positive exactly on edges, both directions"
    assert W[A].min() >= weights.W_MIN and W.max() <= 1


class TestMakeWeights:
    def test_rejects_an_unknown_scheme_and_names_the_known_ones(self, G):
        with pytest.raises(ValueError, match="unknown scheme 'overlap'.*constant"):
            weights.make_weights("overlap", G)

    @pytest.mark.parametrize("scheme", get_args(weights.Scheme))
    def test_stays_on_the_arcs_and_in_range_for_every_scheme(self, G, scheme):
        rankings = np.argsort(np.random.default_rng(0).random((300, 4)), axis=1)
        _support_ok(G, weights.make_weights(scheme, G, rng=1, rankings=rankings))

    def test_rejects_a_parameter_of_another_scheme(self, G):
        with pytest.raises(TypeError, match="mean"):
            weights.make_weights("constant", G, mean=0.5)

    def test_rejects_invalid_weights_instead_of_clipping(self, G):
        with pytest.raises(ValueError):
            weights.constant(G, p=0.0)


class TestSymmetry:
    def test_of_symmetric_schemes_gives_both_arcs_one_weight(self, G):
        for scheme in ["constant", "beta"]:
            W = weights.make_weights(scheme, G, rng=2)
            assert np.allclose(W, W.T), scheme

    def test_is_broken_by_the_asymmetric_options(self, G):
        assert not np.allclose(weights.beta(G, rng=0, symmetric=False), weights.beta(G, rng=0).T)
        Gb = graphs.make_graph("tl_ba", 300, 6, rng=0)
        W = weights.attention(Gb)
        assert not np.allclose(W, W.T)


class TestBeta:
    def test_rejects_an_undirected_graph(self):
        with pytest.raises(ValueError, match="directed"):
            weights.beta(nx.cycle_graph(5))

    def test_matches_its_mean_and_variance(self, G):
        W = weights.beta(G, rng=0, mean=0.3, concentration=5)
        w = W[np.triu(W) > 0]
        assert w.mean() == pytest.approx(0.3, abs=0.02)
        assert w.var() == pytest.approx(0.3 * 0.7 / 6, rel=0.2)


class TestAttention:
    @pytest.fixture
    def W(self):
        return weights.attention(graphs.make_graph("tl_er", 300, 8, rng=0), mean=0.3)

    def test_has_the_set_mean_over_the_arcs(self, W):
        assert W[W > 0].mean() == pytest.approx(0.3)

    def test_splits_each_voters_attention_evenly_over_her_neighbours(self, W):
        # one weight per observer, and weight times out-degree the same for every voter below 1
        A = W > 0
        degree = A.sum(axis=1)
        per_voter = W.max(axis=1)
        assert np.allclose(W[A], np.broadcast_to(per_voter[:, None], W.shape)[A])
        budget = (per_voter * degree)[(degree > 0) & (per_voter < 1)]
        assert np.allclose(budget, budget[0])


class TestHomophily:
    def test_needs_the_voters_rankings(self, G):
        with pytest.raises(ValueError, match="rankings"):
            weights.make_weights("homophily", G)

    def test_gives_voters_with_closer_rankings_more_weight(self, G):
        rankings = np.argsort(np.random.default_rng(0).random((300, 4)), axis=1)
        W = weights.homophily(G, rankings, mean=0.3)
        similarity = 1 - profiles.swap_distances(rankings, rankings) / 6
        A = W > 0
        order = np.argsort(similarity[A], kind="stable")
        assert np.all(np.diff(W[A][order]) >= 0)

    def test_rejects_a_negative_strength(self, G):
        with pytest.raises(ValueError, match="strength"):
            weights.homophily(G, np.tile(np.arange(4), (300, 1)), strength=-1.0)

    def test_with_strength_zero_is_one_weight_everywhere(self, G):
        rankings = np.argsort(np.random.default_rng(0).random((300, 4)), axis=1)
        W = weights.homophily(G, rankings, mean=0.3, strength=0.0)
        assert np.allclose(W[W > 0], 0.3)


class TestCalibrateMean:
    @pytest.fixture
    def W(self, G):
        return weights.beta(G, rng=1, mean=0.4, concentration=1.0)  # widely spread weights

    def test_rejects_a_target_outside_w_min_and_one(self, W):
        with pytest.raises(ValueError, match="target"):
            weights.calibrate_mean(W, 0.0)
        with pytest.raises(ValueError, match="target"):
            weights.calibrate_mean(W, 1.5)

    @pytest.mark.parametrize("target", [0.2, 0.8])  # 0.8 pushes many weights against 1
    def test_hits_the_target_mean_over_the_arcs(self, W, target):
        assert weights.calibrate_mean(W, target)[W > 0].mean() == pytest.approx(target)

    def test_keeps_every_arc_and_adds_none(self, W):
        assert np.array_equal(weights.calibrate_mean(W, 0.8) > 0, W > 0)

    def test_keeps_the_order_of_the_weights(self, W):
        # one factor for every arc never swaps two of them (ties at 1 aside)
        before, after = W[W > 0], weights.calibrate_mean(W, 0.2)[W > 0]
        assert np.all(np.diff(after[np.argsort(before, kind="stable")]) >= 0)


class TestConstant:
    def test_ignores_weights_stored_on_the_edges(self):
        G = nx.DiGraph([(0, 1, {"weight": 5}), (1, 0)])
        assert weights.constant(G, p=0.5).tolist() == [[0.0, 0.5], [0.5, 0.0]]


class TestPaperGraphs:
    def test_take_weights_and_keep_one_way_arcs_one_way(self):
        """The paper's directed ER takes weights like any shape; one-way arcs stay one-way."""
        D = graphs.make_graph("tl_er", 150, 10, rng=0)
        A = nx.to_numpy_array(D) > 0
        W = weights.beta(D, rng=1, mean=0.4)
        assert np.all((W > 0) == A)
        both = A & A.T
        assert np.allclose(W[both], W.T[both])  # reciprocal arcs share a weight
        assert np.all(W.T[A & ~A.T] == 0)  # no weight appears on a missing arc

    def test_with_weight_one_are_the_unweighted_model(self):
        D = graphs.make_graph("tl_ba", 100, 8, rng=0)
        assert np.array_equal(weights.constant(D, p=1.0), nx.to_numpy_array(D))
