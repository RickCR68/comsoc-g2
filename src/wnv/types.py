"""Shared conventions.

A profile is an (n, m) array of rankings, best first; ``W[i, j]`` is the chance that voter i
sees voter j's ballot in a round; every random function takes ``rng``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Profile = npt.NDArray[np.int_]
"""``(n, m)`` integer array of rankings, best alternative first."""

Utilities = npt.NDArray[np.float64]
"""``(n, m)``: ``U[i, a]`` is the utility of voter i for alternative a."""

WeightMatrix = npt.NDArray[np.float64]
"""``(n, n)`` matrix of per-round observation probabilities."""

RNGLike = int | np.random.Generator | np.random.SeedSequence | None
"""Anything accepted by :func:`numpy.random.default_rng`."""


def spawn(rng: RNGLike, k: int) -> list[np.random.Generator]:
    """Split a seed into ``k`` independent generators, one per model part."""
    if isinstance(rng, np.random.SeedSequence):
        seq = rng
    elif isinstance(rng, np.random.Generator):
        seq = np.random.SeedSequence(int(rng.integers(2**63)))
    else:  # int or None
        seq = np.random.SeedSequence(rng)
    return [np.random.default_rng(s) for s in seq.spawn(k)]
