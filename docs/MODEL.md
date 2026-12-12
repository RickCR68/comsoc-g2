# Modelling choices

Every choice with more than one reasonable answer is a setting of a run (`trial.Settings`), not a fixed decision.
Defaults follow Tsang & Larson (AAMAS 2016) and Tsang's D code; with every default, a trial is the paper's (`tests/test_tsang.py` checks this against the team's verified port).
"Draft" is our draft paper; "ours" is a choice or finding of this project.
`trial.Settings()` is the T&L paper's setup; `trial.baseline()` ours (100 voters, small-world graph with 600 links, weights 0.5, our sampled voter reusing its scenarios per view, random order, 50 quiet rounds within 1000), and both take changes to any field.

Keep this file in step with `Settings`: a new setting, a changed default or a new finding gets a line here in the same commit.
`Settings` rejects unknown option values when it is created (`trial.OPTIONS`).

## Electorate

| Setting | Options | Default | Source | Notes |
|---|---|---|---|---|
| `n`, `m` | voters, alternatives | 169, 4 | T&L | Draft: 100 voters. |
| `culture` | `tl_spatial`, `ic`, `mallows` | `tl_spatial` | T&L | Voters and candidates at integer positions 0–99, utility −d² (the D code; the thesis says 0–100). Ordinal cultures give normalised Borda utilities (`utility_exponent` 1). |
| `culture_params` | e.g. `norm_phi` | | | Mallows dispersion is normalised (Boehmer et al.); the draft's φ = 0.85 / 0.55 would be 0.88 / 0.60 if read as raw φ. Open. |
| `utility_exponent` | > 0, or none | none | T&L, draft | Utility shape: −d^γ for `tl_spatial` (d in position units) and 1 − (position / (m − 1))^γ for ordinal cultures. None is the culture's own: 2 for `tl_spatial` (T&L's −d², welfare included) and 1 for ordinal cultures (normalised Borda, our assumption). It sets how much a voter values alternatives below her favourite, and so how readily she compromises. Across γ, compare welfare with a fixed yardstick: `outcome_utility = borda` on ordinal cultures; on `tl_spatial`, γ ≠ 2 changes T&L's welfare scale. |

## Network and weights

| Setting | Options | Default | Source | Notes |
|---|---|---|---|---|
| `topology` | `tl_er`, `tl_her`, `tl_ba`, `tl_hba`, `ws`, `sbm`, `regular` | `tl_er` | T&L | An arc i → j means i observes j; undirected shapes have both arcs. |
| `mean_out_degree`, `topology_params` | mean degree; exact generator parameters | 8, none | T&L | Without `topology_params` the generator derives them from `degree` (ER: pr = 8/168, not the paper's 0.045); `graphs.PAPER_PARAMS` has the paper's exact values. |
| connectivity | (fixed) | general shapes: redrawn until connected; `tl_*`: drawn once | T&L thesis, D code | The general shapes have all n voters in one component (thesis §2.5.1); the `tl_*` graphs are drawn once, as in the D code, so they may be disconnected. |
| `weighting`, `weighting_params` | `constant`, `beta`, `attention`, `homophily` | `constant`, p = 1 | T&L (w = 1) | `W[i, j]` = chance i sees j's ballot in a round: the core extension. `beta`, `attention` and `homophily` take a `mean`, so schemes compare at the same average weight (Justus's experiment 4); `attention` gives each voter `1 / out-degree` on her arcs (a fixed attention budget, as in Kempe et al. 2003's weighted cascade), rescaled to that mean by `weights.calibrate_mean`. Voters with few neighbours are capped at 1, so their budget is smaller: at mean 0.5 none on WS or BA and 11% on the paper's ER (n = 100); at mean 0.75, 2% on WS, 26% on ER and 62% on BA, where the scheme no longer means an equal budget. `homophily` gives arc i → j the similarity of their true rankings (1 − Kendall tau distance / (m(m−1)/2)) to the power `strength`, rescaled to the mean: similar voters observe each other more (the weights' counterpart of the paper's homophilic graphs). |

## Campaign and election

| Setting | Options | Default | Source | Notes |
|---|---|---|---|---|
| `rule` | `plurality`, `veto`, `borda`, `copeland` | `plurality` | T&L | Ballots are the rule's ballot classes (4, 4, 24, 24 for m = 4). |
| `update` | `sequential`, `simultaneous` | `sequential` | T&L | |
| `turn_order` | `index`, `random` | `index` | T&L | Draft: random, drawn once per run. Under `simultaneous` it only orders the observation draws, so it doesn't change the dynamics. |
| `tie_break` | `lex`, `random` | `lex` | T&L | Known to both voters: under `random` our voter counts a tie as a shared chance to win, and the `tl` voter uses the thesis's formula for random tie-breaking (Table 1's `prob`). The D code always breaks the election's ties by index; in 180 paper trials no count was ever tied for first, so the replication is unchanged. |
| memory | (fixed) | last ballot seen of each neighbour | ours | Identical to the paper at w = 1. Planned: forgetting. |

## Voter

| Setting | Options | Default | Source | Notes |
|---|---|---|---|---|
| `voter_type` | `tl`, `sampled`, `exact` | `tl` | T&L | `tl`: prospective ratings, plurality only. `sampled` / `exact`: our expected-utility best response (draft), on the electorate's utilities (−d² for spatial voters, Borda for ordinal cultures); `exact` only for few classes and small n. |
| no neighbours | (fixed) | votes from her own ballot plus smoothing | T&L D code | The thesis freezes her ballot (p. 69); the D code still lets her respond. |
| `weighs_near_ties` | `True`, `False` | `True` | T&L thesis, D code | The `tl` voter also weighs near ties (a candidate one vote short), by the thesis's formula for the election's `tie_break` (§5.1.2); `False` weighs ties only, the D code's default (`--ties=none`). The D code's own lexicographic and probabilistic modes differ from the thesis in their index conventions and are not modelled: the reference port found the same numbers within noise for all of them, and its Table 1 uses the thesis's formulas, as notebook 01 does. |
| `counts_own_ballot` | `True`, `False` | `True` | T&L, draft | Count her own ballot in her poll. For our voter it is also counted as her vote, so `True` counts it twice and made veto runs cycle. Open for our experiments. |
| `poll_smoothing` | ≥ 0 | 1 | T&L | +1 per candidate. Our voter spreads `poll_smoothing · m` over the B classes (the draft's κ), so plurality is the paper's poll for any m. |
| `scenario_count` | positive integer | 100 | draft | Sampled profiles per vote. |
| `resample` | `per_turn`, `per_information` | `per_turn` | ours | New samples at every vote, or once per view (the same information gives the same vote). With `per_turn`, near-indifferent voters flip on sampling noise: 0–50% of runs converged against 80–100% with `per_information` (10 seeds × 4 rules). Open for our experiments. |
| `switch_threshold` | ≥ 0 | 0 | T&L (any strict gain) | Switch only for a gain above this share of her utility range. The `tl` voter compares with her truthful ballot (as the paper), ours with her current one. |
| rounding | (fixed) | 1e-9 of her utility range | ours | Our voter treats smaller differences as ties: floating-point rounding (0.1 + 0.2 > 0.3) made tied ballots look better. The `tl` voter keeps strict comparisons, as the D code. |
| equally good ballots | (fixed) | fewest swaps from her truthful ranking, then the lowest index | draft | When several ballots tie for best and her current one is not among them, our voter casts the class she reaches with the fewest adjacent swaps (Kendall tau) from her truthful ranking. It matters under Borda and Copeland: in `draft()` (10 seeds, m = 4) about half of the Borda switches and nine in ten Copeland switches were such ties; the lowest index alone favours rankings that put candidate 0 first. Over 10 paired seeds it changed no measure clearly (convergence, winner changes, PoH). The `tl` voter keeps the lowest index, as the D code. |

## Stopping and outcomes

| Setting | Options | Default | Source | Notes |
|---|---|---|---|---|
| `quiet_rounds` | positive integer | 1 | T&L, draft | The paper stops after one quiet round; the draft after "a specified number" (`baseline()`: 50). Below weight 1 a quiet round can mean nobody has looked yet: with constant weights under plurality, 50 quiet rounds leaves at most 8% of elections changing after the stop down to w = 0.05 (100 leaves none); with low-mean `beta` weights no window up to 100 is enough (study in #28). The draft's second condition, that no voter has unprocessed new information, always holds here: a voter learns ballots only at her own turn and votes on them at once. |
| `max_rounds` | positive integer | 25 | T&L | The cap on rounds; a run that hits it is not `converged`. `baseline()`: 1000. |
| rounds | (fixed) | include the final quiet rounds | T&L D code | As the D code counts them (`app.d:458`). Unlike the D code, which records rounds only for runs that stop early, we report runs that hit the cap (`converged`), so cycles show up. |
| strategic changes | (fixed) | changes to a ballot other than her truthful one | ours | The draft's "switches from truthful ballots". Changes back to the truthful ballot are `updates − strategic_changes`. |
| last change | (fixed) | the last round with a ballot change, 0 if none | draft | The draft's "ballot stabilisation". |
| margins | (fixed) | winner's score minus the runner-up's, truthful and final | draft | In score units: votes under plurality and veto, points under Borda and Copeland, so the draft's "at most two votes" carries over directly only to plurality and veto. |
| effective candidates | (fixed) | `1 / Σ share²` of the scores, truthful and final | ours (Laakso & Taagepera 1979) | How many candidates the ballots still support, for every rule (Justus's question on the final profile, #20). Chosen over positive scores (always m under veto and Borda) and plurality's candidates with a vote (undefined under veto); the comparison is in `notebooks/checks/05_outcomes.ipynb`, "Final profile". In a first look (`baseline()`, 20 seeds) it fell under plurality (2.99 → 2.68) and rose under veto (3.54 → 3.96) and Borda (3.66 → 3.81). |
| `replay` | `True`, `False` | `False` | draft | Replay every strategic change with that voter sincere at that turn and the same random draws; it helped (hurt) if she prefers the actual (replay's) final winner by her own utilities. One more election per change: about a minute per trial for veto at n = 60, where runs cycle. |
| averages | (fixed) | mean of per-trial ratios | ours | The paper does not say whether PoH and PoS average per-trial ratios or take the ratio of mean welfare; `notebooks/experiments/01_paper_reproduction` averages per-trial ratios. |
| `outcome_utility` | `paper`, `borda` | `paper` | T&L | Utilities of every welfare measure (PoH, PoS, regret, Condorcet). `paper`: the voters' own (shaped by `utility_exponent`), so different voters are measured on one scale. |

## Open decisions

- `counts_own_ballot` and `resample` for our voter in the experiments.
- `utility_exponent` for the experiments: the default follows each culture (2 spatial, 1 ordinal); earlier draft-setup runs used 1 − d on the spatial culture.
- `outcome_utility` for the report (the draft measures normalised Borda welfare).
- Raw or normalised φ for the draft's Mallows values.
- A `switch_threshold` value, from a sweep.
- `quiet_rounds` and `max_rounds` for the sensitivity analysis (Sobol, PAWN): 50 quiet rounds is too few at low mean `beta` weights, so raise it or find another stop (#28).
- Visibility (for asymmetric weights) and the parameters of the draft's five shapes.
