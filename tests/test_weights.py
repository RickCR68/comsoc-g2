from typing import get_args

import networkx as nx
import numpy as np
import pytest

from wnv import graphs, weights


@pytest.fixture
def G():
    return graphs.make_graph("ws", 300, 8, rng=0)


def _support_ok(G, W):
    A = nx.to_numpy_array(G, nodelist=range(G.number_of_nodes())) > 0
    assert np.all(np.diag(W) == 0)
    assert np.all((W > 0) == A), "weights must be positive exactly on edges, both directions"
    assert W[A].min() >= weights.W_MIN and W.max() <= 1


class TestMakeWeights:
    @pytest.mark.parametrize("scheme", get_args(weights.Scheme))
    def test_stays_on_the_arcs_and_in_range_for_every_scheme(self, G, scheme):
        _support_ok(G, weights.make_weights(scheme, G, rng=1))

    def test_rejects_a_parameter_of_another_scheme(self, G):
        with pytest.raises(TypeError, match="mean"):
            weights.make_weights("constant", G, mean=0.5)

    def test_rejects_a_weight_of_zero(self, G):
        with pytest.raises(ValueError):
            weights.constant(G, p=0.0)


class TestSymmetry:
    @pytest.mark.parametrize("scheme", ["constant", "beta"])
    def test_of_a_symmetric_scheme_gives_both_arcs_one_weight(self, G, scheme):
        W = weights.make_weights(scheme, G, rng=2)
        assert np.allclose(W, W.T)

    def test_is_broken_by_independent_beta_draws_per_arc(self, G):
        W = weights.beta(G, rng=0, symmetric=False)
        assert not np.allclose(W, W.T)


class TestBeta:
    def test_rejects_a_mean_outside_zero_and_one(self, G):
        with pytest.raises(ValueError, match="mean"):
            weights.beta(G, mean=1.0)

    @pytest.fixture
    def w(self, G):
        W = weights.beta(G, rng=0, mean=0.3, concentration=5)
        return W[np.triu(W) > 0]

    def test_has_the_set_mean(self, w):
        assert w.mean() == pytest.approx(0.3, abs=0.02)

    def test_has_the_variance_of_its_concentration(self, w):
        assert w.var() == pytest.approx(0.3 * 0.7 / 6, rel=0.2)


class TestPaperGraphs:
    @pytest.fixture
    def directed(self):
        D = graphs.make_graph("tl_er", 150, 10, rng=0)
        return nx.to_numpy_array(D) > 0, weights.beta(D, rng=1, mean=0.4)

    def test_keep_weights_on_their_arcs_one_way_arcs_included(self, directed):
        A, W = directed
        assert np.all((W > 0) == A)

    def test_give_reciprocal_arcs_one_weight(self, directed):
        A, W = directed
        both = A & A.T
        assert np.allclose(W[both], W.T[both])

    def test_with_weight_one_are_the_unweighted_model(self):
        D = graphs.make_graph("tl_ba", 100, 8, rng=0)
        assert np.array_equal(weights.constant(D, p=1.0), nx.to_numpy_array(D))
