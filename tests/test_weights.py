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


@pytest.mark.parametrize("scheme", sorted(set(weights.SCHEMES) - {"homophily"}))
def test_support_and_range(G, scheme):
    _support_ok(G, weights.make_weights(scheme, G, rng=1))


def test_homophily_support_and_identical_voters():
    G = graphs.make_graph("er", 100, 6, rng=0)
    same = np.tile(np.arange(4), (100, 1))
    W = weights.homophily(G, profile=same, base=0.7)
    _support_ok(G, W)
    assert np.allclose(W[W > 0], 0.7)  # identical rankings => similarity 1


def test_symmetric_schemes_are_symmetric(G):
    for scheme in ["constant", "beta", "contact_rate", "overlap"]:
        W = weights.make_weights(scheme, G, rng=2)
        assert np.allclose(W, W.T), scheme


def test_asymmetric_options(G):
    assert not np.allclose(weights.beta(G, rng=0, symmetric=False), weights.beta(G, rng=0).T)
    Gb = graphs.make_graph("ba", 300, 6, rng=0)
    W = weights.attention(Gb, budget=2)
    assert not np.allclose(W, W.T)


def test_beta_moments(G):
    W = weights.beta(G, rng=0, mean=0.3, concentration=5)
    w = W[np.triu(W) > 0]
    assert w.mean() == pytest.approx(0.3, abs=0.02)
    assert w.var() == pytest.approx(0.3 * 0.7 / 6, rel=0.2)


def test_contact_rate_without_heterogeneity_is_constant(G):
    W = weights.contact_rate(G, rng=0, rate=0.5, sigma=0.0)
    assert np.allclose(W[W > 0], 1 - np.exp(-0.5))


def test_attention_expected_observations_equal_budget():
    G = graphs.make_graph("regular", 100, 8, rng=0)
    W = weights.attention(G, budget=2)
    assert np.allclose(W.sum(axis=1), 2)


def test_overlap_hand_example():
    # triangle 0-1-2 plus pendant 3 attached to 2
    G = nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3)])
    W = weights.overlap(G, floor=0.0)
    # edge (0,1): c=1, k0=k1=2 -> O = 1/(1+1-1) = 1
    assert W[0, 1] == pytest.approx(1.0)
    # edge (0,2): c=1, k0=2,k2=3 -> O = 1/(1+2-1) = 0.5
    assert W[0, 2] == pytest.approx(0.5)
    # bridge (2,3): no common neighbours -> floor (clipped to W_MIN)
    assert W[2, 3] == pytest.approx(weights.W_MIN)


def test_calibrate_mean_hits_target_and_keeps_order(G):
    W = weights.contact_rate(G, rng=0, sigma=1.5)
    C = weights.calibrate_mean(W, 0.2)
    mask = W > 0
    assert C[mask].mean() == pytest.approx(0.2, abs=1e-6)
    # multiplicative rescaling never swaps the order of two edges (ties at the clip bounds aside)
    order = np.argsort(W[mask], kind="stable")
    assert np.all(np.diff(C[mask][order]) >= -1e-12)


def test_kendall_tau_pairs():
    prof = np.array([[0, 1, 2, 3], [3, 2, 1, 0], [1, 0, 2, 3]])
    d = weights.kendall_tau_pairs(prof, np.array([[0, 1], [0, 2], [0, 0]]))
    assert d.tolist() == [6, 1, 0]


def test_homophily_needs_profile(G):
    with pytest.raises(TypeError, match="profile"):
        weights.homophily(G)
    random_rankings = np.argsort(np.random.default_rng(0).random((300, 4)), axis=1)
    W = weights.homophily(G, profile=random_rankings)
    _support_ok(G, W)


def test_reciprocity(G):
    assert weights.reciprocity(weights.beta(G, rng=0)) == pytest.approx(1.0)
    assert abs(weights.reciprocity(weights.beta(G, rng=0, symmetric=False))) < 0.1
    Gb = graphs.make_graph("ba", 300, 6, rng=0)
    assert weights.reciprocity(weights.attention(Gb)) < 0  # hubs: strong one way, weak back


def test_weights_on_a_directed_paper_graph():
    """The paper's directed ER takes weights like any shape; one-way arcs stay one-way."""
    D = graphs.make_graph("tl_er", 150, 10, rng=0)
    A = nx.to_numpy_array(D) > 0
    W = weights.beta(D, rng=1, mean=0.4)
    assert np.all((W > 0) == A)
    both = A & A.T
    assert np.allclose(W[both], W.T[both])  # reciprocal arcs share a weight
    assert np.all(W.T[A & ~A.T] == 0)  # no weight appears on a missing arc


def test_weight_one_on_paper_graph_is_the_unweighted_model():
    D = graphs.make_graph("tl_ba", 100, 8, rng=0)
    assert np.array_equal(weights.constant(D, p=1.0), nx.to_numpy_array(D))


def test_invalid_weights_are_rejected_not_clipped(G):
    with pytest.raises(ValueError):
        weights.constant(G, p=0.0)
    with pytest.raises(ValueError, match="at most 1"):
        weights.homophily(G, profile=np.tile(np.arange(4), (300, 1)), base=2.0)
