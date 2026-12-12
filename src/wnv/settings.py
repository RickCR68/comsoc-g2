"""The settings of one trial: Tsang & Larson's setup by default."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import profiles


@dataclass
class Settings:
    """One cell of the design."""

    n: int = 169
    m: int = 4
    culture: profiles.Culture = "tl_spatial"
    """``"tl_spatial"`` (the paper's voters and candidates on ``[0, span)``) or a
    ``profiles.make_profile`` culture, whose voters get Borda utilities."""
    culture_params: dict[str, Any] = field(default_factory=dict)
    rule: str = "plurality"
    """Voting rule of the election (``rules.RULES``); ballots are its ballot classes."""
    topology: str = "tl_er"
    degree: float = 8
    graph_params: dict[str, Any] = field(default_factory=dict)
    """Extra generator parameters, e.g. the paper's exact ones from ``graphs.PAPER_PARAMS``;
    without them the generator derives its parameters from ``degree``."""
    weighting: str = "constant"
    weight_params: dict[str, Any] = field(default_factory=lambda: {"p": 1.0})
    """Scheme and parameters for ``weights.make_weights``; weight 1 everywhere is the paper."""
    update: str = "sequential"  # or "simultaneous"
    order: str = "index"
    """Sequential turn order: ``"index"`` (the paper) or ``"random"`` (drawn once per run)."""
    voter: str = "tl"
    """``"tl"`` (Tsang & Larson's voter, plurality only), or our best response, ``"sampled"``
    or ``"exact"`` (the fields below up to ``tie_break``)."""
    gamma: float = 1.0
    """Utilities ``1 - delta**gamma`` for the sampled voter (1: Borda; 2 with spatial voters:
    the paper's quadratic utilities, rescaled)."""
    samples: int = 100
    """Sampled profiles per vote of the sampled voter."""
    resample: str = "per_turn"
    """The sampled voter draws new profiles at every vote (``"per_turn"``), or once per view,
    so the same information always gives the same vote (``"per_information"``)."""
    tie_break: str = "lex"
    """Ties in the election, known to the voters: ``"lex"`` (lowest index) or ``"random"``."""
    ties: str = "lex"
    """The T&L voter's tie formula (see :func:`voter.ratings`)."""
    include_self: bool = True
    """Count the voter's own current ballot in her poll (both voters; the paper does)."""
    smoothing: float = 1.0
    """Poll smoothing: +``smoothing`` per candidate (the paper); our voter spreads
    ``smoothing * m`` over the ballot classes."""
    switch_threshold: float = 0.0
    """A voter switches only for a gain above this share of her utility range (0: any gain,
    the paper)."""
    span: int = 100
    stopping: str = "paper"
    """``"paper"``: stop after ``quiet_rounds`` rounds in a row without changes (at most
    ``max_rounds``). ``"adaptive"``: for weighted runs, where a quiet round can be a false
    alarm."""
    quiet_rounds: int = 1
    """1 in the paper; more lets late observations of earlier changes still count."""
    max_rounds: int = 25
    adaptive_max_rounds: int = 200
    patience: int = 5
    max_patience: int = 100
    burn_in: int = 5
    outcome_utility: str = "paper"
    """Utilities of every welfare measure (PoH, PoS, regret, Condorcet): ``"paper"`` (the
    electorate's: -distance**2, or Borda for ordinal cultures), ``"borda"`` (Borda utilities of
    the true rankings) or ``"voter"`` (the utilities the voter acts on)."""
    replay: bool = False
    """Replay every strategic change with that voter sincere at that turn (one more election
    per change)."""
