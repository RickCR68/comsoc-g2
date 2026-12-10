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

    @pytest.mark.parametrize("scheme", sorted(set(weights.SCHEMES) - {"homophily"}))
    def test_stays_on_the_arcs_and_in_range_for_every_scheme(self, G, scheme):
        _support_ok(G, weights.make_weights(scheme, G, rng=1))

    def test_rejects_a_weight_of_zero(self, G):
        with pytest.raises(ValueError):
            weights.constant(G, p=0.0)

    def test_rejects_a_weight_above_one_instead_of_clipping_it(self, G):
        with pytest.raises(ValueError, match="at most 1"):
            weights.homophily(G, profile=np.tile(np.arange(4), (300, 1)), base=2.0)


@pytest.fixture
def hubs():
    return graphs.make_graph("tl_ba", 300, 6, rng=0)


class TestSymmetry:
    @pytest.mark.parametrize("scheme", ["constant", "beta", "contact_rate", "overlap"])
    def test_of_a_symmetric_scheme_gives_both_arcs_one_weight(self, G, scheme):
        W = weights.make_weights(scheme, G, rng=2)
        assert np.allclose(W, W.T)

    def test_is_broken_by_independent_beta_draws_per_arc(self, G):
        W = weights.beta(G, rng=0, symmetric=False)
        assert not np.allclose(W, W.T)

    def test_is_broken_by_attention_on_unequal_degrees(self, hubs):
        W = weights.attention(hubs, budget=2)
        assert not np.allclose(W, W.T)


class TestReciprocity:
    def test_is_undefined_for_constant_weights(self, G):
        assert np.isnan(weights.reciprocity(weights.constant(G, p=0.5)))

    def test_is_one_for_symmetric_weights(self, G):
        assert weights.reciprocity(weights.beta(G, rng=0)) == pytest.approx(1.0)

    def test_is_about_zero_for_independent_weights(self, G):
        assert abs(weights.reciprocity(weights.beta(G, rng=0, symmetric=False))) < 0.1

    def test_is_negative_for_attention_on_hubs(self, hubs):
        assert weights.reciprocity(weights.attention(hubs)) < 0  # strong one way, weak back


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


class TestContactRate:
    def test_is_constant_without_heterogeneity(self, G):
        W = weights.contact_rate(G, rng=0, rate=0.5, sigma=0.0)
        assert np.allclose(W[W > 0], 1 - np.exp(-0.5))


class TestAttention:
    def test_spends_the_budget_on_expected_observations(self):
        G = graphs.make_graph("regular", 100, 8, rng=0)
        W = weights.attention(G, budget=2)
        assert np.allclose(W.sum(axis=1), 2)


class TestOverlap:
    # triangle 0-1-2 plus pendant 3 attached to 2
    W = weights.overlap(nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3)]), floor=0.0)

    def test_is_one_for_a_link_whose_ends_share_all_neighbours(self):
        assert self.W[0, 1] == pytest.approx(1.0)  # c = 1, k0 = k1 = 2: 1 / (1 + 1 - 1)

    def test_is_the_share_of_neighbours_in_common(self):
        assert self.W[0, 2] == pytest.approx(0.5)  # c = 1, k0 = 2, k2 = 3: 1 / (1 + 2 - 1)

    def test_is_the_floor_for_a_bridge(self):
        assert self.W[2, 3] == pytest.approx(weights.W_MIN)  # no common neighbours


class TestHomophily:
    def test_gives_identical_voters_the_base_weight(self):
        G = graphs.make_graph("regular", 100, 6, rng=0)
        W = weights.homophily(G, profile=np.tile(np.arange(4), (100, 1)), base=0.7)
        assert np.allclose(W[W > 0], 0.7)  # identical rankings: similarity 1

    def test_stays_on_the_arcs_and_in_range(self, G):
        random_rankings = np.argsort(np.random.default_rng(0).random((300, 4)), axis=1)
        _support_ok(G, weights.homophily(G, profile=random_rankings))

    def test_needs_a_profile(self, G):
        with pytest.raises(TypeError, match="profile"):
            weights.homophily(G)


class TestCalibrateMean:
    def test_rejects_a_target_outside_zero_and_one(self, G):
        with pytest.raises(ValueError, match="target"):
            weights.calibrate_mean(weights.constant(G, p=0.5), 0.0)

    @pytest.fixture
    def weights_before_and_after(self, G):
        W = weights.contact_rate(G, rng=0, sigma=1.5)
        mask = W > 0
        return W[mask], weights.calibrate_mean(W, 0.2)[mask]

    def test_hits_the_target_mean(self, weights_before_and_after):
        _, after = weights_before_and_after
        assert after.mean() == pytest.approx(0.2, abs=1e-6)

    def test_keeps_the_order_of_the_weights(self, weights_before_and_after):
        # multiplicative rescaling never swaps two arcs (ties at the clip bounds aside)
        before, after = weights_before_and_after
        assert np.all(np.diff(after[np.argsort(before, kind="stable")]) >= -1e-12)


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
