import numpy as np

from wnv import voter


def test_poll_counts_seen_ballots_and_her_own():
    seen = np.array([2, -1, 2, 0])
    assert voter.poll(seen, 1, 4, include_self=True).tolist() == [1, 1, 2, 0]
    assert voter.poll(seen, 1, 4, include_self=False).tolist() == [1, 0, 2, 0]


def test_choose_keeps_the_fallback_unless_strictly_beaten():
    assert voter.choose(np.array([1.0, 3.0, 3.0]), fallback=2) == 2
    assert voter.choose(np.array([1.0, 3.0, 3.0]), fallback=0) == 1  # first best
