# Modelling choices

Every choice with more than one reasonable answer is a setting of a run (`trial.Settings`), not a fixed decision.
Defaults follow Tsang & Larson (AAMAS 2016) and Tsang's D code; with every default, a trial is the paper's (`tests/test_trial.py` checks this against the team's verified port).
"Draft" is our draft paper; "ours" is a choice or finding of this project.
`trial.Settings()` is the T&L paper's setup; `trial.baseline()` ours (100 voters, small-world graph with 600 links, weights 0.5, our sampled voter reusing its samples per view, random order, a stop after 20 quiet rounds), and both take changes to any field.
A **factor** is varied across our experiments or the paper's replication; **fixed** has one value per study.

This file describes the current code; it changes in the same pull request as the settings it lists.
`Settings` rejects unknown option values when it is created (`trial.OPTIONS`).

## Electorate

| Setting | Options | Default | Factor or fixed | Source | Notes |
|---|---|---|---|---|---|
| `n`, `m` | voters, alternatives | 169, 4 | fixed (n), factor (m) | T&L | Draft: 100 voters. |
| `culture` | `tl_spatial`, `ic`, `mallows` | `tl_spatial` | factor | T&L | Voters and candidates at integer positions 0–99, utility −d² (the D code; the thesis says 0–100). Ordinal cultures give Borda utilities. |
| `culture_params` | e.g. `norm_phi` | | factor | | Mallows dispersion is normalised (Boehmer et al.); the draft's φ = 0.85 / 0.55 would be 0.88 / 0.60 if read as raw φ. Open. |
| `gamma` | > 0, or none | none | factor | T&L, draft | Utility shape: −d^γ for `tl_spatial` (d in position units) and 1 − (position / (m − 1))^γ for ordinal cultures. None is the culture's own: 2 for `tl_spatial` (T&L's −d², welfare included) and 1 for ordinal cultures (normalised Borda, our assumption). It sets how much a voter values alternatives below her favourite, and so how readily she compromises. Across γ, compare welfare with a fixed yardstick: `outcome_utility = borda` on ordinal cultures; on `tl_spatial`, γ ≠ 2 changes T&L's welfare scale. |

## Network and weights

| Setting | Options | Default | Factor or fixed | Source | Notes |
|---|---|---|---|---|---|
| `topology` | `tl_er`, `tl_her`, `tl_ba`, `tl_hba`, `ws`, `sbm`, `regular` | `tl_er` | factor | T&L | An arc i → j means i observes j; undirected shapes have both arcs. |
| `degree`, `graph_params` | mean degree; exact generator parameters | 8, none | factor | T&L | Without `graph_params` the generator derives them from `degree` (ER: pr = 8/168, not the paper's 0.045); `graphs.PAPER_PARAMS` has the paper's exact values. |
| connectivity | (fixed) | general shapes: redrawn until connected; `tl_*`: drawn once | fixed | T&L thesis, D code | The general shapes have all n voters in one component (thesis §2.5.1); the `tl_*` graphs are drawn once, as in the D code, so they may be disconnected. |
| `weighting`, `weight_params` | `constant`, `beta` | `constant`, p = 1 | factor | T&L (w = 1) | `W[i, j]` = chance i sees j's ballot in a round: the core extension. |
| `symmetric` (in `weight_params` of `beta`) | `True`, `False` | `True` | fixed | ours | Reciprocal arcs share one draw; `False` draws each direction on its own. Team decision (30 Nov): measure both. It matters only with reciprocal links and unequal weights (WS, BA); the paper's ER has few reciprocal arcs. Open. |

## Election

| Setting | Options | Default | Factor or fixed | Source | Notes |
|---|---|---|---|---|---|
| `rule` | `plurality`, `veto`, `borda`, `copeland` | `plurality` | factor | T&L | Ballots are the rule's ballot classes (4, 4, 24, 24 for m = 4). |
| `update` | `sequential`, `simultaneous` | `sequential` | factor | T&L | |
| `order` | `index`, `random` | `index` | factor | T&L | Draft: random, drawn once per run. |
| `tie_break` | `lex`, `random` | `lex` | fixed | T&L (`lex`), draft (both) | How the election breaks a tie for first: `lex` gives it to the lowest-numbered alternative (the paper), `random` to one drawn uniformly among the tied, from its own random stream so the other draws stay the same. Both voters know it: under `random` our voter counts a tie as a shared chance to win, and the `tl` voter uses the thesis's formula for random tie-breaking (Table 1's `prob`). The D code always breaks the election's ties by index; in 180 paper trials no count was ever tied for first, so the replication is unchanged. A robustness choice, since `lex` favours alternative 0: in a first look (the draft setup with adaptive stopping, 20 paired seeds) it changed the share of strategic voters neither under plurality nor under veto. |
| memory | (fixed) | last ballot seen of each neighbour | fixed | ours | Identical to the paper at w = 1. |

## Voter

| Setting | Options | Default | Factor or fixed | Source | Notes |
|---|---|---|---|---|---|
| `voter` | `tl`, `sampled`, `exact` | `tl` | factor | T&L | `tl`: prospective ratings, plurality only. `sampled` / `exact`: our expected-utility best response (draft), on the electorate's utilities (−d² for spatial voters, Borda for ordinal cultures); `exact` enumerates every split of the unseen voters: plurality and veto only (Borda and Copeland allow at most 6 unseen voters), and slow beyond about 60 voters (the draft setup at n = 100: 42 s per trial, against 0.7 s sampled). Without sampling noise it is the yardstick for `samples` and `resample`: in a first look it converged in fewer rounds, with fewer strategic voters. |
| no neighbours | (fixed) | votes from her own ballot plus smoothing | fixed | T&L D code | The thesis freezes her ballot (p. 69); the D code still lets her respond. |
| `near_ties` | `True`, `False` | `True` | fixed | T&L thesis, D code | The `tl` voter also weighs near ties (a candidate one vote short), by the thesis's formula for the election's `tie_break` (§5.1.2); `False` weighs ties only, the D code's default (`--ties=none`). The D code's own lexicographic and probabilistic modes differ from the thesis in their index conventions and are not modelled: the reference port found the same numbers within noise for all of them, and its Table 1 uses the thesis's formulas, as notebook 01 does. |
| `include_self` | `True`, `False` | `True` | fixed | T&L, draft | Count her own ballot in her poll. For our voter her ballot then shapes both her prediction of the unseen voters and the tally, which made veto runs cycle. Open for our experiments. |
| `smoothing` | ≥ 0 | 1 | fixed | T&L | +1 per candidate. Our voter spreads `smoothing · m` over the B classes (the draft's κ), so plurality is the paper's poll for any m. The voter's prior: towards 0 the unseen voters vote like the seen ones, towards ∞ at random. It matters: in a first look (the draft setup with adaptive stopping, 12 seeds) 4 instead of 1 raised the share of strategic voters by about 5 points and stopped half the elections at weight 1 from converging. Open. |
| `samples` | positive integer | 100 | fixed | draft | Sampled profiles per vote. |
| `resample` | `per_turn`, `per_information` | `per_turn` | fixed | ours | New samples at every vote, or once per view (the same information gives the same vote). With `per_turn`, near-indifferent voters flip on sampling noise: 0–50% of runs converged against 80–100% with `per_information` (10 seeds × 4 rules). Open for our experiments. |
| `switch_threshold` | ≥ 0 | 0 | fixed | T&L (any strict gain) | Switch only for a gain above this share of her utility range. The `tl` voter compares with her truthful ballot (as the paper), ours with her current one. |
| rounding | (fixed) | 1e-9 of her utility range | fixed | ours | Our voter treats smaller differences as ties: floating-point rounding (0.1 + 0.2 > 0.3) made tied ballots look better. The `tl` voter keeps strict comparisons, as the D code. |

## Stopping and outcomes

| Setting | Options | Default | Factor or fixed | Source | Notes |
|---|---|---|---|---|---|
| `stopping` | `paper`, `adaptive` | `paper` | fixed | T&L | `paper`: `quiet_rounds` rounds in a row without changes (cap `max_rounds` = 25). `adaptive`: 5 quiet rounds, doubled after a near false alarm up to 100, not before round 5 (cap 200; `election.Adaptive`); stops too early when w < 1. `baseline()` uses `paper` with 20 quiet rounds: at w = 0.5 (60 seeds, plurality, 300-round cap) no ballot changed after that stop, against 3% of elections after an `adaptive` stop; at w = 0.2, 2% against 30%. A change a neighbour has not yet seen stays unseen for 20 rounds with probability (1 − w)^20: about 1% at w = 0.2. |
| `quiet_rounds` | positive integer | 1 | fixed | T&L, draft | The paper stops after one quiet round; the draft after "a specified number". The draft's second condition, that no voter has unprocessed new information, always holds here: a voter learns ballots only at her own turn and votes on them at once. |
| rounds | (fixed) | include the final quiet rounds | fixed | T&L D code | As the D code counts them (`app.d:458`). Unlike the D code, which records rounds only for runs that stop early, we report runs that hit the cap (`converged`), so cycles show up. |
| strategic changes | (fixed) | changes to a ballot other than her truthful one | fixed | ours | The draft's "switches from truthful ballots". Changes back to the truthful ballot are `updates − strategic_changes`. |
| last change | (fixed) | the last round with a ballot change, 0 if none | fixed | draft | The draft's "ballot stabilisation". |
| margins | (fixed) | winner's score minus the runner-up's, truthful and final | fixed | draft | In score units: votes under plurality and veto, points under Borda and Copeland, so the draft's "at most two votes" carries over directly only to plurality and veto. |
| `replay` | `True`, `False` | `False` | fixed | draft | Replay every strategic change with that voter sincere at that turn and the same random draws; it helped (hurt) if she prefers the actual (replay's) final winner by her own utilities. One more election per change: about a minute per trial for veto at n = 60, where runs cycle. |
| averages | (fixed) | mean of per-trial ratios | fixed | ours | The paper does not say whether PoH and PoS average per-trial ratios or take the ratio of mean welfare; `notebooks/experiments/01_paper_reproduction` averages per-trial ratios. |
| `outcome_utility` | `paper`, `borda` | `paper` | fixed | T&L | Utilities of every welfare measure (PoH, PoS, regret, Condorcet). `paper`: the voters' own (shaped by `gamma`), so different voters are measured on one scale. |

## Open decisions

- `include_self` and `resample` for our voter in the experiments (#19).
- `smoothing`: T&L's value, or a factor next to the weights, since it sets how much the voters' prior counts against what they observe (#19).
- `outcome_utility` for the report; the draft measures normalised Borda welfare (#20).
- `gamma` for the experiments: the default follows each culture (2 spatial, 1 ordinal); earlier draft-setup runs used 1 − d on the spatial culture (#20).
- Raw or normalised φ for the draft's Mallows values (#21).
- A `switch_threshold` value, or none (#22).
- Symmetric or independently drawn directions for `beta`, as a separate study on WS or BA (#10).
- Visibility (for asymmetric weights) and the parameters of the draft's five shapes (#23).
