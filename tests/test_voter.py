import numpy as np

from wnv import rules, voter


def test_poll_counts_seen_ballots_and_her_own():
    seen = np.array([2, -1, 2, 0])
    assert voter.poll(seen, 1, 4, include_self=True).tolist() == [1, 1, 2, 0]
    assert voter.poll(seen, 1, 4, include_self=False).tolist() == [1, 0, 2, 0]


def test_choose_keeps_the_fallback_unless_strictly_beaten():
    assert voter.choose(np.array([1.0, 3.0, 3.0]), fallback=2) == 2
    assert voter.choose(np.array([1.0, 3.0, 3.0]), fallback=0) == 1  # first best


UTIL = np.array([1.0, 2 / 3, 1 / 3, 0.0])  # Borda utilities of the ranking 0 > 1 > 2 > 3
PLURALITY = rules.ballot_classes("plurality", 4)


def sampled(seen, own, n, **kw):
    params = {"kappa": 4.0, "samples": 200, "tie_break": "lex", "rng": np.random.default_rng(0)}
    return voter.sampled_vote(np.array(seen), own, UTIL, PLURALITY, n=n, **params | kw)


def test_she_compromises_when_her_favourite_cannot_win():
    # everyone else seen: three for 2, two for 1; voting 1 ties it 3-3 and 1 wins on index
    assert sampled([2, 2, 2, 1, 1], own=0, n=6) == 1


def test_she_keeps_her_ballot_when_nothing_she_does_matters():
    assert sampled([3] * 9, own=0, n=10) == 0
    assert sampled([3] * 9, own=2, n=10) == 2


def test_random_ties_are_averaged_exactly():
    scores = np.array([[2.0, 2.0, 1.0, 0.0]])
    assert voter.winner_utility(scores, UTIL, "lex").tolist() == [1.0]
    assert voter.winner_utility(scores, UTIL, "random").tolist() == [(1 + 2 / 3) / 2]


def test_unseen_voters_follow_the_poll():
    # nobody seen, huge kappa: the others vote almost uniformly at random, so voting for
    # her favourite is best
    assert sampled([-1] * 9, own=0, n=10, kappa=1e6, samples=2000) == 0
