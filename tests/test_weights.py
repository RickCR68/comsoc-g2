from typing import get_args

import networkx as nx
import numpy as np
import pytest

from wnv import graphs, weights


@pytest.fixture
def G():
    return graphs.make_graph("tl_er", 300, 8, rng=0)  # directed: one-way and reciprocal arcs


@pytest.fixture
def A(G):
    return nx.to_numpy_array(G) > 0


class TestMakeWeights:
    def test_rejects_an_unknown_scheme_and_names_the_known_ones(self, G):
        with pytest.raises(ValueError, match="unknown scheme 'overlap'.*constant"):
            weights.make_weights("overlap", G)

    @pytest.mark.parametrize("scheme", get_args(weights.Scheme))
    def test_puts_a_probability_on_every_arc_and_nothing_elsewhere(self, G, A, scheme):
        W = weights.make_weights(scheme, G, rng=1)
        assert np.array_equal(W > 0, A) and W.max() <= 1

    def test_rejects_a_parameter_of_another_scheme(self, G):
        with pytest.raises(TypeError, match="mean"):
            weights.make_weights("constant", G, mean=0.5)


class TestConstant:
    def test_rejects_a_weight_of_zero(self, G):
        with pytest.raises(ValueError, match="p must"):
            weights.constant(G, p=0.0)

    def test_ignores_weights_stored_on_the_edges(self):
        G = nx.DiGraph([(0, 1, {"weight": 5}), (1, 0)])
        assert weights.constant(G, p=0.5).tolist() == [[0.0, 0.5], [0.5, 0.0]]

    def test_with_weight_one_is_the_unweighted_model(self, G):
        assert np.array_equal(weights.constant(G, p=1.0), nx.to_numpy_array(G))


class TestBeta:
    def test_rejects_an_undirected_graph(self):
        with pytest.raises(ValueError, match="directed"):
            weights.beta(nx.cycle_graph(5))

    def test_rejects_a_mean_outside_zero_and_one(self, G):
        with pytest.raises(ValueError, match="mean"):
            weights.beta(G, mean=1.0)

    @pytest.fixture
    def w(self, G):
        W = weights.beta(G, rng=0, mean=0.3, concentration=5)
        return W[W > 0]

    def test_has_the_set_mean(self, w):
        assert w.mean() == pytest.approx(0.3, abs=0.02)

    def test_has_the_variance_of_its_concentration(self, w):
        assert w.var() == pytest.approx(0.3 * 0.7 / 6, rel=0.2)

    def test_gives_reciprocal_arcs_one_weight(self, G, A):
        W = weights.beta(G, rng=0)
        both = A & A.T
        assert both.any() and np.array_equal(W[both], W.T[both])

    def test_draws_each_arc_on_its_own_when_not_symmetric(self, G, A):
        W = weights.beta(G, rng=0, symmetric=False)
        both = A & A.T
        assert not np.allclose(W[both], W.T[both])

    def test_keeps_an_arc_whose_draw_is_zero(self, G, A):
        W = weights.beta(G, rng=0, mean=0.01, concentration=0.01)  # most draws underflow to 0
        assert W[A].min() > 0
