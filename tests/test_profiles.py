import itertools
from collections import Counter
from typing import get_args

import numpy as np
import pytest

from wnv import profiles


def _is_profile(P, n, m):
    assert P.shape == (n, m)
    assert np.all(np.sort(P, axis=1) == np.arange(m)), "every row must be a permutation"


def _kt_to(P, center):
    return profiles.swap_distances(P, np.asarray(center)[None, :])[:, 0]


class TestMakeProfile:
    def test_rejects_an_unknown_culture_and_names_the_known_ones(self):
        with pytest.raises(ValueError, match="unknown culture 'euclidean'.*mallows"):
            profiles.make_profile("euclidean", 20, 4)

    @pytest.mark.parametrize("culture", get_args(profiles.Culture))
    @pytest.mark.parametrize("m", [1, 2, 5, 10])
    def test_draws_a_valid_profile_for_every_culture(self, culture, m):
        params = {"norm_phi": 0.4} if culture == "mallows" else {}
        _is_profile(profiles.make_profile(culture, 50, m, rng=0, **params), 50, m)

    def test_rejects_a_parameter_of_another_culture(self):
        with pytest.raises(TypeError, match="norm_phi"):
            profiles.make_profile("ic", 20, 4, norm_phi=0.5)


class TestMallows:
    def test_with_phi_zero_is_the_centre(self):
        center = [2, 0, 3, 1]
        P = profiles.mallows(100, 4, rng=0, phi=0.0, center=center)
        assert np.all(np.asarray(center) == P)

    @pytest.mark.slow
    @pytest.mark.parametrize("phi", [0.3, 0.8, 1.0])
    def test_matches_the_exact_distribution(self, phi):
        """RIM sampler vs the exact Mallows pmf phi^KT / Z, by enumeration (m = 4)."""
        m, n = 4, 60_000
        center = np.array([1, 3, 0, 2])
        P = profiles.mallows(n, m, rng=1, phi=phi, center=center)
        perms = np.array(list(itertools.permutations(range(m))))
        pmf = phi ** _kt_to(perms, center).astype(float)
        pmf /= pmf.sum()
        counts = Counter(map(tuple, P))
        emp = np.array([counts[tuple(p)] / n for p in perms])
        assert 0.5 * np.abs(emp - pmf).sum() < 0.015  # total-variation distance

    @pytest.mark.parametrize("m", [3, 5, 8])
    @pytest.mark.parametrize("norm_phi", [0.1, 0.5, 0.9])
    def test_with_norm_phi_gives_the_intended_expected_distance(self, m, norm_phi):
        P = profiles.mallows(20_000, m, rng=2, norm_phi=norm_phi)
        observed = _kt_to(P, np.arange(m)).mean()
        assert observed == pytest.approx(norm_phi * m * (m - 1) / 4, rel=0.05)

    @pytest.mark.parametrize(
        "dispersion", [{}, {"phi": 0.5, "norm_phi": 0.5}], ids=["none", "both"]
    )
    def test_needs_exactly_one_dispersion(self, dispersion):
        with pytest.raises(ValueError, match="exactly one"):
            profiles.mallows(5, 3, **dispersion)

    def test_rejects_a_phi_outside_zero_and_one(self):
        with pytest.raises(ValueError, match="phi must be"):
            profiles.mallows(5, 3, phi=1.5)


class TestPhiFromNormPhi:
    def test_keeps_the_endpoints_and_increases(self):
        assert profiles.phi_from_norm_phi(0.0, 5) == 0.0
        assert profiles.phi_from_norm_phi(1.0, 5) == 1.0
        phis = [profiles.phi_from_norm_phi(x, 6) for x in np.linspace(0.05, 0.95, 10)]
        assert np.all(np.diff(phis) > 0)


class TestMallowsByBlock:
    def test_draws_each_block_around_its_centre(self):
        m = 5
        rev = list(range(m))[::-1]
        blocks = np.repeat([0, 1], 50)
        Q = profiles.mallows_by_block(blocks, m, rng=0, norm_phi=0.0, centers=[range(m), rev])
        assert np.all(Q[:50] == np.arange(m)) and np.all(Q[50:] == rev)


class TestSwapDistances:
    def test_count_the_pairs_two_rankings_order_differently(self):
        rankings = np.array([[0, 1, 2], [2, 1, 0], [1, 0, 2]])
        assert profiles.swap_distances(rankings[:1], rankings).tolist() == [[0, 3, 1]]


class TestFromUtilities:
    def test_breaks_ties_by_index(self):
        U = np.array([[0.0, 2.0, 1.0], [1.0, 1.0, 0.0]])
        assert profiles.from_utilities(U).tolist() == [[1, 2, 0], [0, 1, 2]]


class TestTlSpatial:
    def test_utilities_are_minus_the_squared_distance(self):
        sp = profiles.Spatial(voters=np.array([0, 10]), candidates=np.array([5, 20]), span=100)
        assert sp.utilities().tolist() == [[-25.0, -400.0], [-25.0, -100.0]]

    SP = profiles.tl_spatial(169, 4, np.random.default_rng(7))

    def test_draws_candidates_then_voters_like_the_paper(self):
        rng = np.random.default_rng(7)
        assert np.array_equal(self.SP.candidates, rng.integers(0, 100, size=4))
        assert np.array_equal(self.SP.voters, rng.integers(0, 100, size=169))

    def test_ranks_the_nearest_candidates_first(self):
        P = profiles.make_profile("tl_spatial", 169, 4, 7)
        d = np.abs(self.SP.voters[:, None] - self.SP.candidates[None, :])
        assert np.array_equal(np.take_along_axis(d, P, axis=1), np.sort(d, axis=1))


class TestRankDistances:
    def test_give_each_place_as_a_share_of_the_last(self):
        d = profiles.rank_distances(np.array([[2, 0, 1]]))
        assert d.tolist() == [[0.5, 1.0, 0.0]]


class TestBordaUtilities:
    def test_give_one_to_the_top_and_zero_to_the_bottom(self):
        P = np.array([[0, 1, 2], [2, 1, 0]])
        assert profiles.borda_utilities(P).tolist() == [[1.0, 0.5, 0.0], [0.0, 0.5, 1.0]]


class TestUtilities:
    def test_with_gamma_one_are_borda(self):
        prof = np.array([[2, 0, 1, 3], [0, 1, 2, 3]])
        U = profiles.utilities(profiles.rank_distances(prof), gamma=1)
        assert np.allclose(U, profiles.borda_utilities(prof))

    def test_with_gamma_two_are_the_papers_up_to_an_affine_map(self):
        sp = profiles.tl_spatial(50, 4, np.random.default_rng(3))
        paper = sp.utilities()
        assert np.allclose(profiles.utilities(sp.distances, gamma=2), 1 + paper / sp.span**2)

    def test_need_a_positive_gamma(self):
        with pytest.raises(ValueError, match="gamma"):
            profiles.utilities(np.zeros((1, 2)), gamma=0)
