"""The settings of one trial: Tsang & Larson's setup by default."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, get_args, get_origin, get_type_hints

from . import campaign, graphs, profiles, rules, voter, weights

# sequential turn order: by index (the paper) or drawn per run
TurnOrder = Literal["index", "random"]
# the utilities of every welfare measure (PoH, PoS, regret, Condorcet): `paper`, the
# voters' own, so they follow `utility_exponent`; `borda`, normalised Borda utilities of the
# true rankings
OutcomeUtility = Literal["paper", "borda"]


@dataclass(frozen=True)
class Settings:
    """One cell of the design: unknown option values are rejected when it is created, and it
    cannot change afterwards (use ``dataclasses.replace``)."""

    n: int = 169
    m: int = 4
    culture: profiles.Culture = "tl_spatial"
    """``"tl_spatial"`` (the paper's voters and candidates on ``0..99``) or a
    ``profiles.make_profile`` culture, whose voters get Borda utilities."""
    culture_params: dict[str, Any] = field(default_factory=dict)
    # the shape of the utilities: `-d**utility_exponent` for `tl_spatial` (d the distance in
    # position units), `1 - (position / (m - 1))**utility_exponent` for other cultures; `None`:
    # the culture's own, 2 for `tl_spatial` (the paper's -d**2) and 1 for others (normalised Borda)
    utility_exponent: float | None = None
    rule: rules.Rule = "plurality"
    """Voting rule of the election (``rules.Rule``); ballots are its ballot classes."""
    topology: graphs.Topology = "tl_er"
    mean_out_degree: float = 8
    topology_params: dict[str, Any] = field(default_factory=dict)
    """Extra generator parameters, e.g. the paper's exact ones from ``graphs.PAPER_PARAMS``;
    without them the generator derives its parameters from ``mean_out_degree``."""
    weighting: weights.Scheme = "constant"
    weighting_params: dict[str, Any] = field(default_factory=lambda: {"p": 1.0})
    """Scheme and parameters for ``weights.make_weights``; weight 1 everywhere is the paper."""
    update: campaign.Update = "sequential"
    turn_order: TurnOrder = "index"
    voter_type: voter.VoterType = "tl"
    """``"tl"`` (Tsang & Larson's voter, plurality only), or our best response, ``"sampled"``
    or ``"exact"`` (the fields below up to ``tie_break``)."""
    scenario_count: int = 100
    """Sampled profiles per vote of the sampled voter."""
    resample: voter.Resample = "per_turn"
    """The sampled voter draws new profiles at every vote (``"per_turn"``), or once per view,
    so the same information always gives the same vote (``"per_information"``)."""
    tie_break: rules.TieBreak = "lex"
    """Ties in the election, known to both voters: ``"lex"`` (lowest index) or ``"random"``."""
    weighs_near_ties: bool = True
    """The ``"tl"`` voter also weighs near ties, by the thesis's formula for ``tie_break``;
    ``False`` weighs ties only, as the D code does by default."""
    counts_own_ballot: bool = True
    """Count the voter's own current ballot in her poll (both voters; the paper does)."""
    poll_smoothing: float = 1.0
    """Poll smoothing: +``poll_smoothing`` per candidate (the paper); our voter spreads
    ``poll_smoothing * m`` over the ballot classes."""
    switch_threshold: float = 0.0
    """A voter switches only for a gain above this share of her utility range (0: any gain,
    the paper)."""
    quiet_rounds: int = 1
    """1 in the paper; below weight 1 a quiet round can mean nobody looked yet, so weighted runs
    need more."""
    max_rounds: int = 25
    outcome_utility: OutcomeUtility = "paper"
    replay: bool = False
    """Replay every strategic change with that voter sincere at that turn (one more election
    per change)."""

    def __post_init__(self) -> None:
        for name, allowed in OPTIONS.items():
            value = getattr(self, name)
            if value not in allowed:
                raise ValueError(f"unknown {name} {value!r}; choose from {sorted(allowed)}")
        if self.utility_exponent is not None and self.utility_exponent <= 0:
            raise ValueError("utility_exponent must be positive")
        if self.voter_type == "tl" and self.rule != "plurality":
            raise ValueError(f"the T&L voter needs rule 'plurality', not {self.rule!r}")


# the values each named option of `Settings` accepts, read from the `Literal` of its field
OPTIONS: dict[str, tuple[str, ...]] = {
    name: get_args(hint)
    for name, hint in get_type_hints(Settings).items()
    if get_origin(hint) is Literal
}


def baseline(**changes: Any) -> Settings:
    """Our model's main setup, with `changes` to any field.

    - 100 voters on a small-world graph with 600 links, every weight 0.5;
    - our sampled best response, reusing its scenarios while her view stays the same, and a random turn order;
    - 50 quiet rounds, at most 1000 rounds (the draft stops after "a specified number" of quiet rounds).
    """
    setup: dict[str, Any] = {
        "n": 100,
        "topology": "ws",
        "mean_out_degree": 6,
        "weighting_params": {"p": 0.5},
        "voter_type": "sampled",
        "resample": "per_information",
        "turn_order": "random",
        "quiet_rounds": 50,
        "max_rounds": 1000,
    }
    return Settings(**(setup | changes))
