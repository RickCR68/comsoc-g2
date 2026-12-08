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


@pytest.mark.parametrize("m", [1, 2, 5, 10])
def test_cultures_return_valid_profiles(m):
    _is_profile(profiles.impartial_culture(50, m, rng=0), 50, m)
    _is_profile(profiles.mallows(50, m, rng=0, norm_phi=0.4), 50, m)
    _is_profile(profiles.euclidean(50, m, rng=0), 50, m)


def test_make_profile():
    _is_profile(profiles.make_profile("mallows", 20, 4, rng=0, norm_phi=0.5), 20, 4)
    with pytest.raises(ValueError, match="culture"):
        profiles.make_profile("nope", 20, 4)


def test_mallows_extremes():
    center = [2, 0, 3, 1]
    P = profiles.mallows(100, 4, rng=0, phi=0.0, center=center)
    assert np.all(np.asarray(center) == P)


@pytest.mark.slow
@pytest.mark.parametrize("phi", [0.3, 0.8, 1.0])
def test_mallows_matches_exact_distribution(phi):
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
def test_norm_phi_gives_intended_expected_distance(m, norm_phi):
    P = profiles.mallows(20_000, m, rng=2, norm_phi=norm_phi)
    observed = _kt_to(P, np.arange(m)).mean()
    assert observed == pytest.approx(norm_phi * m * (m - 1) / 4, rel=0.05)


def test_phi_conversion_endpoints_and_monotone():
    assert profiles.phi_from_norm_phi(0.0, 5) == 0.0
    assert profiles.phi_from_norm_phi(1.0, 5) == 1.0
    phis = [profiles.phi_from_norm_phi(x, 6) for x in np.linspace(0.05, 0.95, 10)]
    assert np.all(np.diff(phis) > 0)


def test_mallows_requires_exactly_one_dispersion():
    with pytest.raises(ValueError):
        profiles.mallows(5, 3)
    with pytest.raises(ValueError):
        profiles.mallows(5, 3, phi=0.5, norm_phi=0.5)


def test_mixture_and_by_block():
    m = 5
    rev = list(range(m))[::-1]
    P = profiles.mallows_mixture(400, m, rng=0, norm_phi=0.0, centers=[range(m), rev])
    _is_profile(P, 400, m)
    assert {tuple(r) for r in P} == {tuple(range(m)), tuple(rev)}
    blocks = np.repeat([0, 1], 50)
    Q = profiles.mallows_by_block(blocks, m, rng=0, norm_phi=0.0, centers=[range(m), rev])
    assert np.all(Q[:50] == np.arange(m)) and np.all(Q[50:] == rev)


def test_preflib_roundtrip(tmp_path):
    f = tmp_path / "toy.soc"
    f.write_text(
        "# FILE NAME: toy.soc\n# DATA TYPE: soc\n# NUMBER ALTERNATIVES: 3\n"
        "# ALTERNATIVE NAME 1: Apple\n# ALTERNATIVE NAME 2: Banana\n# ALTERNATIVE NAME 3: Cherry\n"
        "5: 1,2,3\n3: 3,1,2\n"
    )
    orders, counts, names = profiles.load_preflib(f)
    assert names == ["Apple", "Banana", "Cherry"]
    assert orders.tolist() == [[0, 1, 2], [2, 0, 1]]
    assert counts.tolist() == [5, 3]
    P = profiles.resample(orders, counts, 1000, rng=0)
    _is_profile(P, 1000, 3)
    assert (P[:, 0] == 0).mean() == pytest.approx(5 / 8, abs=0.05)


def test_preflib_rejects_ties(tmp_path):
    f = tmp_path / "ties.soi"
    f.write_text("# NUMBER ALTERNATIVES: 3\n2: 1,{2,3}\n")
    with pytest.raises(ValueError):
        profiles.load_preflib(f)


def test_restrict():
    P = np.array([[3, 0, 2, 1], [1, 2, 3, 0]])
    assert profiles.restrict(P, [1, 3]).tolist() == [[1, 0], [0, 1]]


def test_kendall_tau_pairs():
    prof = np.array([[0, 1, 2, 3], [3, 2, 1, 0], [1, 0, 2, 3]])
    d = profiles.kendall_tau_pairs(prof, np.array([[0, 1], [0, 2], [0, 0]]))
    assert d.tolist() == [6, 1, 0]


def test_from_utilities_breaks_ties_by_index():
    U = np.array([[0.0, 2.0, 1.0], [1.0, 1.0, 0.0]])
    assert profiles.from_utilities(U).tolist() == [[1, 2, 0], [0, 1, 2]]


def test_tl_spatial_draws_candidates_then_voters_like_the_paper():
    sp = profiles.tl_spatial(169, 4, np.random.default_rng(7))
    rng = np.random.default_rng(7)
    assert np.array_equal(sp.candidates, rng.integers(0, 100, size=4))
    assert np.array_equal(sp.voters, rng.integers(0, 100, size=169))
    U = -((sp.voters[:, None] - sp.candidates[None, :]) ** 2).astype(float)
    assert np.array_equal(sp.profile, profiles.from_utilities(U))
    assert np.array_equal(profiles.make_profile("tl_spatial", 169, 4, 7), sp.profile)


def test_rank_distances():
    d = profiles.rank_distances(np.array([[2, 0, 1]]))
    assert d.tolist() == [[0.5, 1.0, 0.0]]
