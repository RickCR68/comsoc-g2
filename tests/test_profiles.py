import itertools
from collections import Counter
from typing import get_args

import numpy as np
import pytest

from wnv.scenario import profiles


def _is_profile(rankings, n, m):
    assert rankings.shape == (n, m)
    assert np.all(np.sort(rankings, axis=1) == np.arange(m)), "every row must be a permutation"


def kendall_tau_to(rankings, centre):
    """Kendall-tau distance from each ranking in `rankings` to `centre`."""
    # where each voter puts the centre's 1st, 2nd, ... item
    pos = profiles.positions(rankings)[:, centre]
    i, j = np.triu_indices(rankings.shape[1], 1)
    return (pos[:, i] > pos[:, j]).sum(axis=1)  # pairs the voter orders against the centre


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
        rankings = profiles.mallows(100, 4, rng=0, phi=0.0, center=center)
        assert np.all(np.asarray(center) == rankings)

    @pytest.mark.slow
    @pytest.mark.parametrize("phi", [0.3, 0.8, 1.0])
    def test_matches_the_exact_distribution(self, phi):
        """RIM sampler vs the exact Mallows pmf phi^KT / Z, by enumeration (m = 4)."""
        m, n = 4, 60_000
        center = np.array([1, 3, 0, 2])
        rankings = profiles.mallows(n, m, rng=1, phi=phi, center=center)
        perms = np.array(list(itertools.permutations(range(m))))
        pmf = phi ** kendall_tau_to(perms, center).astype(float)
        pmf /= pmf.sum()
        counts = Counter(map(tuple, rankings))
        emp = np.array([counts[tuple(p)] / n for p in perms])
        assert 0.5 * np.abs(emp - pmf).sum() < 0.015  # total-variation distance

    @pytest.mark.parametrize("m", [3, 5, 8])
    @pytest.mark.parametrize("norm_phi", [0.1, 0.5, 0.9])
    def test_with_norm_phi_gives_the_intended_expected_distance(self, m, norm_phi):
        rankings = profiles.mallows(20_000, m, rng=2, norm_phi=norm_phi)
        observed = kendall_tau_to(rankings, np.arange(m)).mean()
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
    def test_rejects_a_norm_phi_outside_zero_and_one(self):
        with pytest.raises(ValueError, match="norm_phi"):
            profiles.phi_from_norm_phi(1.5, 5)

    def test_keeps_the_endpoints(self):
        assert (profiles.phi_from_norm_phi(0.0, 5), profiles.phi_from_norm_phi(1.0, 5)) == (0, 1)


class TestFromUtilities:
    def test_breaks_ties_by_index(self):
        utilities = np.array([[0.0, 2.0, 1.0], [1.0, 1.0, 0.0]])
        assert profiles.from_utilities(utilities).tolist() == [[1, 2, 0], [0, 1, 2]]


class TestTlSpatial:
    def test_utilities_are_minus_the_squared_distance(self):
        sp = profiles.Spatial(voters=np.array([0, 10]), candidates=np.array([5, 20]), span=100)
        assert sp.utilities().tolist() == [[-25.0, -400.0], [-25.0, -100.0]]

    def test_utility_exponent_sets_the_power_of_the_distance(self):
        sp = profiles.Spatial(voters=np.array([0]), candidates=np.array([4, 9]), span=100)
        assert sp.utilities(utility_exponent=0.5).tolist() == [[-2.0, -3.0]]

    SP = profiles.tl_spatial(169, 4, np.random.default_rng(7))

    def test_draws_candidates_then_voters_like_the_paper(self):
        rng = np.random.default_rng(7)
        assert np.array_equal(self.SP.candidates, rng.integers(0, 100, size=4))
        assert np.array_equal(self.SP.voters, rng.integers(0, 100, size=169))

    def test_ranks_the_nearest_candidates_first(self):
        rankings = profiles.make_profile("tl_spatial", 169, 4, 7)
        d = np.abs(self.SP.voters[:, None] - self.SP.candidates[None, :])
        assert np.array_equal(np.take_along_axis(d, rankings, axis=1), np.sort(d, axis=1))


class TestRankUtilities:
    def test_are_normalised_borda_by_default(self):
        rankings = np.array([[0, 1, 2], [2, 1, 0]])
        assert profiles.rank_utilities(rankings).tolist() == [[1.0, 0.5, 0.0], [0.0, 0.5, 1.0]]

    def test_utility_exponent_bends_them_between_the_top_and_the_bottom(self):
        rankings = np.array([[0, 1, 2]])
        assert profiles.rank_utilities(rankings, utility_exponent=2).tolist() == [[1.0, 0.75, 0.0]]


class TestSwapDistances:
    def test_count_the_pairs_two_rankings_order_differently(self):
        rankings = np.array([[0, 1, 2], [2, 1, 0], [1, 0, 2]])
        assert profiles.swap_distances(rankings[:1], rankings).tolist() == [[0, 3, 1]]


class TestExpectedSwapDistance:
    def test_is_a_quarter_of_m_times_m_minus_one_for_phi_one(self):
        assert profiles.expected_swap_distance(1.0, 5) == 5 * 4 / 4  # uniform rankings
