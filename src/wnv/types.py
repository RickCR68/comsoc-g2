"""Shared type aliases and data conventions.

Conventions used everywhere in the package
------------------------------------------
* Voters are ``0..n-1`` and alternatives are ``0..m-1``.
* A **profile** is an integer array of shape ``(n, m)``. Row ``i`` is voter ``i``'s
  ranking, best first: ``profile[i, 0]`` is voter ``i``'s favourite alternative.
* A **weight matrix** ``W`` is a float array of shape ``(n, n)``. ``W[i, j]`` is the
  probability that, in one round, voter ``i`` observes voter ``j``'s current ballot.
  ``W[i, j] > 0`` only if ``{i, j}`` is an edge of the network, and the diagonal is 0.
  Edges are bidirectional (both ``W[i, j]`` and ``W[j, i]`` may be positive), but the
  two directions can carry different weights.
* Every random function takes ``rng`` (a seed, a ``numpy.random.Generator`` or ``None``).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Profile = npt.NDArray[np.int_]
"""``(n, m)`` integer array of rankings, best alternative first."""

WeightMatrix = npt.NDArray[np.float64]
"""``(n, n)`` matrix of per-round observation probabilities."""

RNGLike = int | np.random.Generator | np.random.SeedSequence | None
"""Anything accepted by :func:`numpy.random.default_rng`."""


def as_rng(rng: RNGLike) -> np.random.Generator:
    """Return a ``numpy.random.Generator`` for a seed, generator or ``None``.

    Passing an existing generator returns it unchanged, so callers can share one stream.
    """
    return np.random.default_rng(rng)


def spawn(rng: RNGLike, k: int) -> list[np.random.Generator]:
    """Split one seed into ``k`` statistically independent generators.

    Used so that the network, the edge weights, the profile and the dynamics each get their
    own stream: changing the topology then does not change the sampled profile (common random
    numbers, which reduce variance when comparing parameter settings).
    """
    if isinstance(rng, np.random.SeedSequence):
        seq = rng
    elif isinstance(rng, np.random.Generator):
        seq = np.random.SeedSequence(int(rng.integers(2**63)))
    else:  # int or None
        seq = np.random.SeedSequence(rng)
    return [np.random.default_rng(s) for s in seq.spawn(k)]
