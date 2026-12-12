"""Shared conventions.

Conventions:
    - a profile is an (n, m) array of rankings, best first;
    - `observation_weights[i, j]` is the chance that voter i sees voter j's ballot in a round;
    - every random function takes `rng`.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

# (n, m) integer array of rankings, best alternative first
Profile = npt.NDArray[np.int_]
# (n, m): `utilities[i, a]` is the utility of voter i for alternative a
Utilities = npt.NDArray[np.float64]
# (n, n) matrix of per-round observation probabilities
WeightMatrix = npt.NDArray[np.float64]
# anything `numpy.random.default_rng` accepts
RNGLike = int | np.random.Generator | np.random.SeedSequence | None
