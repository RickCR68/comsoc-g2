import itertools
from collections import Counter

import numpy as np
import pytest

from wnv import profiles


def _is_profile(P, n, m):
    assert P.shape == (n, m)
    assert np.all(np.sort(P, axis=1) == np.arange(m)), "every row must be a permutation"


def _kt_to(P, center):
    stacked = np.vstack([np.asarray(center)[None, :], P])
    pairs = np.column_stack([np.zeros(len(P), int), np.arange(1, len(P) + 1)])
    return profiles.kendall_tau_pairs(stacked, pairs)


class TestCultures:
    @pytest.mark.parametrize(
        "draw",
        [
            profiles.impartial_culture,
            lambda n, m, rng: profiles.mallows(n, m, rng=rng, norm_phi=0.4),
            profiles.euclidean,
        ],
        ids=["impartial culture", "mallows", "euclidean"],
    )
    def test_return_valid_profiles_for_any_number_of_alternatives(self, draw):
        for m in [1, 2, 5, 10]:
            _is_profile(draw(50, m, rng=0), 50, m)


class TestMakeProfile:
    def test_builds_a_registered_culture(self):
        _is_profile(profiles.make_profile("mallows", 20, 4, rng=0, norm_phi=0.5), 20, 4)

    def test_rejects_an_unknown_culture(self):
        with pytest.raises(ValueError, match="culture"):
            profiles.make_profile("nope", 20, 4)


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

    def test_needs_a_dispersion(self):
        with pytest.raises(ValueError):
            profiles.mallows(5, 3)

    def test_takes_only_one_dispersion(self):
        with pytest.raises(ValueError):
            profiles.mallows(5, 3, phi=0.5, norm_phi=0.5)

    def test_rejects_a_phi_outside_zero_and_one(self):
        with pytest.raises(ValueError, match="phi must be"):
            profiles.mallows(5, 3, phi=1.5)


class TestPhiFromNormPhi:
    def test_rejects_a_norm_phi_outside_zero_and_one(self):
        with pytest.raises(ValueError, match="norm_phi"):
            profiles.phi_from_norm_phi(1.5, 5)

    def test_keeps_the_endpoints(self):
        assert (profiles.phi_from_norm_phi(0.0, 5), profiles.phi_from_norm_phi(1.0, 5)) == (0, 1)

    def test_increases_with_norm_phi(self):
        phis = [profiles.phi_from_norm_phi(x, 6) for x in np.linspace(0.05, 0.95, 10)]
        assert np.all(np.diff(phis) > 0)


M = 5
CENTRES = [list(range(M)), list(range(M))[::-1]]


class TestMallowsMixture:
    def test_draws_around_each_centre(self):
        P = profiles.mallows_mixture(400, M, rng=0, norm_phi=0.0, centers=CENTRES)
        _is_profile(P, 400, M)
        assert {tuple(r) for r in P} == {tuple(c) for c in CENTRES}


class TestMallowsByBlock:
    def test_draws_one_centre_per_block_when_none_is_given(self):
        Q = profiles.mallows_by_block(np.repeat([0, 1], 50), M, rng=0, norm_phi=0.0)
        assert len({tuple(r) for r in Q[:50]}) == 1 and len({tuple(r) for r in Q[50:]}) == 1

    def test_draws_each_block_around_its_centre(self):
        blocks = np.repeat([0, 1], 50)
        Q = profiles.mallows_by_block(blocks, M, rng=0, norm_phi=0.0, centers=CENTRES)
        assert np.all(Q[:50] == CENTRES[0]) and np.all(Q[50:] == CENTRES[1])


@pytest.fixture
def toy_soc(tmp_path):
    f = tmp_path / "toy.soc"
    f.write_text(
        "# FILE NAME: toy.soc\n# DATA TYPE: soc\n# NUMBER ALTERNATIVES: 3\n"
        "# ALTERNATIVE NAME 1: Apple\n# ALTERNATIVE NAME 2: Banana\n"
        "# ALTERNATIVE NAME 3: Cherry\n"
        "5: 1,2,3\n3: 3,1,2\n"
    )
    return f


class TestPreflib:
    def test_skips_blank_lines(self, tmp_path):
        f = tmp_path / "blank.soc"
        f.write_text("# NUMBER ALTERNATIVES: 2\n\n4: 1,2\n\n1: 2,1\n")
        assert profiles.load_preflib(f)[1].tolist() == [4, 1]

    def test_rejects_orders_of_different_lengths(self, tmp_path):
        f = tmp_path / "short.soc"
        f.write_text("# NUMBER ALTERNATIVES: 3\n5: 1,2,3\n3: 1,2\n")
        with pytest.raises(ValueError, match="complete"):
            profiles.load_preflib(f)

    def test_reads_the_names_orders_and_counts(self, toy_soc):
        orders, counts, names = profiles.load_preflib(toy_soc)
        assert names == ["Apple", "Banana", "Cherry"]
        assert orders.tolist() == [[0, 1, 2], [2, 0, 1]]
        assert counts.tolist() == [5, 3]

    def test_rejects_ties(self, tmp_path):
        f = tmp_path / "ties.soi"
        f.write_text("# NUMBER ALTERNATIVES: 3\n2: 1,{2,3}\n")
        with pytest.raises(ValueError):
            profiles.load_preflib(f)


class TestResample:
    def test_draws_rankings_in_proportion_to_their_counts(self, toy_soc):
        orders, counts, _ = profiles.load_preflib(toy_soc)
        P = profiles.resample(orders, counts, 1000, rng=0)
        _is_profile(P, 1000, 3)
        assert (P[:, 0] == 0).mean() == pytest.approx(5 / 8, abs=0.05)


class TestRestrict:
    def test_keeps_the_order_of_the_chosen_alternatives(self):
        P = np.array([[3, 0, 2, 1], [1, 2, 3, 0]])
        assert profiles.restrict(P, [1, 3]).tolist() == [[1, 0], [0, 1]]


class TestKendallTauPairs:
    def test_counts_the_swaps_between_two_rankings(self):
        prof = np.array([[0, 1, 2, 3], [3, 2, 1, 0], [1, 0, 2, 3]])
        d = profiles.kendall_tau_pairs(prof, np.array([[0, 1], [0, 2], [0, 0]]))
        assert d.tolist() == [6, 1, 0]


class TestFromUtilities:
    def test_breaks_ties_by_index(self):
        U = np.array([[0.0, 2.0, 1.0], [1.0, 1.0, 0.0]])
        assert profiles.from_utilities(U).tolist() == [[1, 2, 0], [0, 1, 2]]


class TestTlSpatial:
    def test_utilities_are_minus_the_squared_distance(self):
        sp = profiles.Spatial(voters=np.array([0, 10]), candidates=np.array([5, 20]), span=100)
        assert sp.utilities.tolist() == [[-25.0, -400.0], [-25.0, -100.0]]

    SP = profiles.tl_spatial(169, 4, np.random.default_rng(7))

    def test_draws_candidates_then_voters_like_the_paper(self):
        rng = np.random.default_rng(7)
        assert np.array_equal(self.SP.candidates, rng.integers(0, 100, size=4))
        assert np.array_equal(self.SP.voters, rng.integers(0, 100, size=169))

    def test_ranks_the_nearest_candidates_first(self):
        assert np.array_equal(self.SP.profile, profiles.from_utilities(self.SP.utilities))

    def test_is_the_profile_make_profile_draws(self):
        assert np.array_equal(profiles.make_profile("tl_spatial", 169, 4, 7), self.SP.profile)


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
        paper = sp.utilities
        assert np.allclose(profiles.utilities(sp.distances, gamma=2), 1 + paper / sp.span**2)

    def test_need_a_positive_gamma(self):
        with pytest.raises(ValueError, match="gamma"):
            profiles.utilities(np.zeros((1, 2)), gamma=0)


class TestExpectedSwapDistance:
    def test_is_a_quarter_of_m_times_m_minus_one_for_phi_one(self):
        assert profiles.expected_swap_distance(1.0, 5) == 5 * 4 / 4  # uniform rankings
