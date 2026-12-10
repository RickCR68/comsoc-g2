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
    def test_rejects_an_unknown_scheme(self, G):
        with pytest.raises(ValueError, match="unknown weight scheme"):
            weights.make_weights("gravity", G)

    @pytest.mark.parametrize("scheme", sorted(weights.SCHEMES))
    def test_stays_on_the_arcs_and_in_range_for_every_scheme(self, G, scheme):
        _support_ok(G, weights.make_weights(scheme, G, rng=1))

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


class TestReciprocity:
    def test_is_undefined_for_constant_weights(self, G):
        assert np.isnan(weights.reciprocity(weights.constant(G, p=0.5)))

    def test_is_one_for_symmetric_weights(self, G):
        assert weights.reciprocity(weights.beta(G, rng=0)) == pytest.approx(1.0)

    def test_is_about_zero_for_independent_weights(self, G):
        assert abs(weights.reciprocity(weights.beta(G, rng=0, symmetric=False))) < 0.1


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


class TestDescribe:
    @pytest.fixture
    def summary(self, G):
        return weights.describe(weights.constant(G, p=0.5))  # mean degree 8

    def test_gives_the_mean_weight_and_the_expected_observations_per_round(self, summary):
        assert summary["mean_weight"] == 0.5 and summary["expected_observations"] == 4.0

    def test_gives_no_spread_or_asymmetry_for_constant_weights(self, summary):
        assert summary["weight_cv"] == 0.0 and summary["mean_asymmetry"] == 0.0
