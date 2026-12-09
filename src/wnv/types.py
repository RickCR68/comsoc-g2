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
