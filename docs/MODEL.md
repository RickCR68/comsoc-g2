# Modelling choices

Every choice with more than one reasonable answer is a setting of a run (`trial.Settings`); the others are listed as `(fixed)`.
Defaults follow Tsang & Larson (AAMAS 2016) and Tsang's D code; with every default, a trial is the paper's (`tests/test_trial.py` checks this against the team's verified port).
"Draft" is our draft paper; "ours" is a choice or finding of this project.
`trial.Settings()` is the T&L paper's setup; `trial.baseline()` ours (100 voters, small-world graph with 600 links, weights 0.5, our sampled voter reusing its scenarios per view, random order, at most 1000 rounds), and both take changes to any field.
A **factor** is varied across our experiments or the paper's replication; **fixed** has one value per study.

This file describes the current code; it changes in the same pull request as the settings it lists.
`Settings` rejects unknown option values when it is created (`trial.OPTIONS`).

## Electorate

| Setting | Options | Default | Factor or fixed | Source | Notes |
|---|---|---|---|---|---|
| `n`, `m` | voters, alternatives | 169, 4 | fixed (n), factor (m) | T&L | Draft: 100 voters. |
| `culture` | `tl_spatial`, `ic`, `mallows` | `tl_spatial` | factor | T&L | Voters and candidates at integer positions 0–99, utility −d² (the D code; the thesis says 0–100). Ordinal cultures give normalised Borda utilities (`utility_exponent` 1). |
| `culture_params` | e.g. `norm_phi` | | factor | | Mallows dispersion is normalised (Boehmer et al.); the draft's φ = 0.85 / 0.55 would be 0.88 / 0.60 if read as raw φ. Open. |
| `utility_exponent` | > 0, or none | none | factor | T&L, draft | Utility shape: −d^γ for `tl_spatial` (d in position units) and 1 − (position / (m − 1))^γ for ordinal cultures. None is the culture's own: 2 for `tl_spatial` (T&L's −d², welfare included) and 1 for ordinal cultures (normalised Borda, our assumption). It sets how much a voter values alternatives below her favourite, and so how readily she compromises. Across γ, compare welfare with a fixed yardstick: `outcome_utility = borda` on ordinal cultures; on `tl_spatial`, γ ≠ 2 changes T&L's welfare scale. |

## Network and weights

| Setting | Options | Default | Factor or fixed | Source | Notes |
|---|---|---|---|---|---|
| `topology` | `tl_er`, `tl_her`, `tl_ba`, `tl_hba`, `ws`, `sbm`, `regular` | `tl_er` | factor | T&L | An arc i → j means i observes j; undirected shapes have both arcs. |
| `mean_out_degree`, `topology_params` | mean out-degree (voters each voter observes); exact generator parameters | 8, none | factor | T&L | Without `topology_params` the generator derives them from `mean_out_degree` (ER: pr = 8/168, not the paper's 0.045); `graphs.PAPER_PARAMS` has the paper's exact values; its hER probabilities are ER's doubled, which makes hER about 4/3 as dense as its nominal degree (the homophily factor averages about 2/3), and they, not ones calibrated to ER's degree, reproduce the paper's hER results (`notebooks/experiments/11_her_density`). |
| connectivity | (fixed) | general shapes: redrawn until connected; `tl_*`: drawn once | fixed | T&L thesis, D code | The general shapes have all n voters in one component (thesis §2.5.1); the `tl_*` graphs are drawn once, as in the D code, so they may be disconnected. |
| `weighting`, `weighting_params` | `constant`, `beta`, `attention`, `homophily` | `constant`, p = 1 | factor | T&L (w = 1) | `W[i, j]` = chance i sees j's ballot in a round: the core extension. `beta`, `attention` and `homophily` take a `mean`, so schemes compare at the same average weight (Justus's experiment 4); `attention` gives each voter `1 / out-degree` on her arcs (a fixed attention budget, as in Kempe et al. 2003's weighted cascade), rescaled to that mean by `weights.calibrate_mean`. Voters with few neighbours are capped at 1, so their budget is smaller: at mean 0.5 none on WS or BA and 11% on the paper's ER (n = 100); at mean 0.75, 2% on WS, 26% on ER and 62% on BA, where the scheme no longer means an equal budget. `homophily` gives arc i → j the similarity of their true rankings (1 − Kendall tau distance / (m(m−1)/2)) to the power `strength`, rescaled to the mean: similar voters observe each other more (the weights' counterpart of the paper's homophilic graphs). |
| `symmetric` (in `weighting_params` of `beta`) | `True`, `False` | `True` | fixed | ours | Reciprocal arcs share one draw; `False` draws each direction on its own. Team decision (30 Nov): measure both. It matters only with reciprocal links and unequal weights (WS, BA); the paper's ER has few reciprocal arcs. Open. |

## Campaign and election

| Setting | Options | Default | Factor or fixed | Source | Notes |
|---|---|---|---|---|---|
| `rule` | `plurality`, `veto`, `borda`, `copeland` | `plurality` | factor | T&L | Ballots are the rule's ballot classes (4, 4, 24, 24 for m = 4). |
| `update` | `sequential`, `simultaneous` | `sequential` | factor | T&L | |
| `turn_order` | `index`, `random` | `index` | factor | T&L | Draft: random, drawn once per run. Under `simultaneous` it only orders the observation draws, so it doesn't change the dynamics. |
| `tie_break` | `lex`, `random` | `lex` | fixed | T&L (`lex`), draft (both) | How the election breaks a tie for first: `lex` gives it to the lowest-numbered alternative (the paper), `random` to one drawn uniformly among the tied, from its own random stream so the other draws stay the same. Both voters know it: under `random` our voter counts a tie as a shared chance to win, and the `tl` voter uses the thesis's formula for random tie-breaking (Table 1's `prob`). The D code always breaks the election's ties by index; in 180 paper trials no count was ever tied for first, so the replication is unchanged. A robustness choice, since `lex` favours alternative 0: in a first look (the draft setup with adaptive stopping, 20 paired seeds) it changed the share of strategic voters neither under plurality nor under veto. |
| memory | (fixed) | last ballot seen of each neighbour | fixed | ours | Identical to the paper at w = 1. |

## Voter

| Setting | Options | Default | Factor or fixed | Source | Notes |
|---|---|---|---|---|---|
| `voter_type` | `tl`, `sampled`, `exact` | `tl` | factor | T&L | `tl`: prospective ratings, plurality only. `sampled` / `exact`: our expected-utility best response (draft), on the electorate's utilities (−d² for spatial voters, Borda for ordinal cultures); `exact` enumerates every split of the unseen voters: plurality and veto only (Borda and Copeland allow at most 6 unseen voters), and slow beyond about 60 voters (the draft setup at n = 100: 42 s per trial, against 0.7 s sampled). Without sampling noise it is the yardstick for `scenario_count` and `resample`: against it, the sampled voter has fewer strategic voters at every K (0.174 against 0.199 at the default K = 100) and the same winner in 85–95% of trials (`notebooks/experiments/31_voter_scenarios`). |
| no neighbours | (fixed) | votes from her own ballot plus smoothing | fixed | T&L D code | The thesis freezes her ballot (p. 69); the D code still lets her respond. |
| `weighs_near_ties` | `True`, `False` | `True` | fixed | T&L thesis, D code | The `tl` voter also weighs near ties (a candidate one vote short), by the thesis's formula for the election's `tie_break` (§5.1.2); `False` weighs ties only, the D code's default (`--ties=none`). The D code's own lexicographic and probabilistic modes differ from the thesis in their index conventions and are not modelled: the reference port found the same numbers within noise for all of them, and its Table 1 uses the thesis's formulas, as notebook 10 does. |
| `counts_own_ballot` | `True`, `False` | `True` | fixed | T&L, draft | Count her own ballot in her poll. For our voter her ballot then shapes both her prediction of the unseen voters and the tally, which made veto runs cycle. Open for our experiments. |
| `poll_smoothing` | ≥ 0 | 1 | fixed | T&L | +1 per candidate. Our voter spreads `poll_smoothing · m` over the B classes (the draft's κ), so plurality is the paper's poll for any m. The voter's prior: towards 0 the unseen voters vote like the seen ones, towards ∞ at random. It matters: in a first look (the draft setup with adaptive stopping, 12 seeds) 4 instead of 1 raised the share of strategic voters by about 5 points and stopped half the elections at weight 1 from converging. Open. |
| `scenario_count` | positive integer | 100 | fixed | draft | Scenarios (splits of the voters she has not seen) she draws per vote. |
| `resample` | `per_turn`, `per_information` | `per_turn` | fixed | ours | New samples at every vote, or once per view (the same information gives the same vote). With `per_turn`, near-indifferent voters flip on sampling noise: 0–50% of runs converged against 80–100% with `per_information` (10 seeds × 4 rules). `per_information` has its own artefact: with `counts_own_ballot` each of her ballots is a different view with its own frozen sample, and when both samples' errors favour the other ballot she alternates between them forever, where the exact voter would keep one; this is every run of `notebooks/experiments/21_weight_schemes` that never settled (97 of 2,100). Open for our experiments. |
| `switch_threshold` | ≥ 0 | 0 | fixed | T&L (any strict gain) | Switch only for a gain above this share of her utility range. The `tl` voter compares with her truthful ballot (as the paper), ours with her current one. |
| rounding | (fixed) | 1e-9 of her utility range | fixed | ours | Our voter treats smaller differences as ties: floating-point rounding (0.1 + 0.2 > 0.3) made tied ballots look better. The `tl` voter keeps strict comparisons, as the D code. |
| equally good ballots | (fixed) | fewest swaps from her truthful ranking, then the lowest index | fixed | draft | When several ballots tie for best and her current one is not among them, our voter casts the class she reaches with the fewest adjacent swaps (Kendall tau) from her truthful ranking. It applies under every rule and matters where several classes are often equally good: in the draft setup (n = 60, m = 4, 8 paired seeds) it changed the course of every Borda and Copeland election, 6 of 8 under veto and 1 of 8 under plurality; about half of the Borda switches and nine in ten Copeland switches were such ties (10 seeds); the lowest index alone favours rankings that put candidate 0 first. Over paired seeds it changed no measure clearly (convergence, winner changes, PoH; 10 seeds for Borda and Copeland, 20 for plurality and veto); veto elections never converge, so their final winner is where the cycling stops, and it differed in 4 of 20. The `tl` voter keeps the lowest index, as the D code. |

## Stopping and outcomes

| Setting | Options | Default | Factor or fixed | Source | Notes |
|---|---|---|---|---|---|
| stop | (fixed) | after a settled round | fixed | T&L (w = 1), ours | A settled round has no change, and every voter's last view of each neighbour is that neighbour's current ballot. For a voter whose vote depends only on her view (`tl`, `exact`, `sampled` with `per_information`) nothing can change after it; for `per_turn` it is a guess, as any stop is. With every weight 1 it is the first quiet round, the paper's stop. It replaces a count of quiet rounds (`baseline()`: 50), which no value makes safe under `beta` weights at low concentration: the weights are U-shaped, most arcs sit at the floor `MIN_WEIGHT` = 0.001 and are seen about once in 1000 rounds, so a change can follow ~2000 quiet rounds (13 Dec study: 120 trials at the SA's low corners). The floor sets how long such campaigns take, not how they end: with a floor of 0.01 instead of 0.001, 180 paired trials at the SA's low corners gave the same strategic share (0.267 against 0.266) and winner-change rate, and rounds about ten times shorter; so the SA keeps concentrations from 0.3 with a 30,000-round cap, and its round counts at low concentration scale with the floor. |
| `max_rounds` | positive integer | 25 | fixed | T&L | The cap on rounds; a run that hits it is not `converged`. `baseline()`: 1000. |
| rounds | (fixed) | include the settled round | fixed | T&L D code | As the D code counts them (`app.d:458`). Unlike the D code, which records rounds only for runs that stop early, we report runs that hit the cap (`converged`), so cycles show up. |
| strategic changes | (fixed) | changes to a ballot other than her truthful one | fixed | ours | The draft's "switches from truthful ballots". Changes back to the truthful ballot are `updates − strategic_changes`. |
| last change | (fixed) | the last round with a ballot change, 0 if none | fixed | draft | The draft's "ballot stabilisation". |
| margins | (fixed) | winner's score minus the runner-up's, truthful and final | fixed | draft | In score units: votes under plurality and veto, points under Borda and Copeland, so the draft's "at most two votes" carries over directly only to plurality and veto. |
| effective candidates | (fixed) | `1 / Σ share²` of the scores, truthful and final | fixed | ours (Laakso & Taagepera 1979) | How many candidates the ballots still support, for every rule (Justus's question on the final profile, #20). Chosen over positive scores (always m under veto and Borda) and plurality's candidates with a vote (undefined under veto); the comparison is in `notebooks/checks/05_outcomes.ipynb`, "Final profile". In a first look (`baseline()`, 20 seeds) it fell under plurality (2.99 → 2.68) and rose under veto (3.54 → 3.96) and Borda (3.66 → 3.81). |
| `replay` | `True`, `False` | `False` | fixed | draft | Replay every strategic change with that voter sincere at that turn and the same random draws; it helped (hurt) if she prefers the actual (replay's) final winner by her own utilities. One more election per change: about a minute per trial for veto at n = 60, where runs cycle. |
| averages | (fixed) | mean of per-trial ratios | fixed | ours | The paper does not say whether PoH and PoS average per-trial ratios or take the ratio of mean welfare; `notebooks/experiments/10_paper_reproduction` averages per-trial ratios. |
| `outcome_utility` | `paper`, `borda` | `paper` | fixed | T&L | Utilities of every welfare measure (PoH, PoS, regret, Condorcet). `paper`: the voters' own (shaped by `utility_exponent`), so different voters are measured on one scale. |

## Randomness

- Each trial has one generator, seeded from its cell's label and the repetition (`batch`), so results don't depend on the number of workers.
- It draws in the D code's order: the electorate, the graph, the weights (only `beta` draws), then the election (one observation draw per voter per turn).
- The voter's samples, the random turn order and the random tie-break come from three fixed child streams, so none of these settings changes another's draws or the election's.
- Two trials with the same seed share every draw up to the first setting that changes what is drawn:
    - the electorate, unless n, m or the culture differ;
    - the graph too, unless the culture or the topology differ; across degrees, only the paper's ER graph always contains the graph of a lower degree;
    - so a comparison across weights runs on the same voters and graphs, while one across cultures also draws other graphs.
- The sensitivity analysis gives replicate r the same seed at every point, and seeds the bootstrap of its intervals from the study's `seed`.

## Open decisions

- `counts_own_ballot` and `resample` for our voter in the experiments (#19).
    - candidates against the frozen-sample alternation (`notebooks/checks/06_sampled_voter`): shared draws (fixed uniforms per voter, mapped through her poll; removes the noise loop, keeps the behaviour); a switch margin of two standard errors (changes the behaviour); not counting her own ballot (`counts_own_ballot = False`: her poll, and so her sample, no longer depends on her ballot; also removes the noise-free own-ballot loop that made veto runs cycle); a look-ahead that keeps her ballot if the switch would send her back (a new behaviour rule, a fallback only).
- `poll_smoothing`: T&L's value, or a factor next to the weights, since it sets how much the voters' prior counts against what they observe (#19).
- `utility_exponent` for the experiments: the default follows each culture (2 spatial, 1 ordinal); earlier draft-setup runs used 1 − d on the spatial culture (#20).
- `outcome_utility` for the report; the draft measures normalised Borda welfare (#20).
- Our voter's utility: without `utility_exponent`, spatial voters act on −d² (the draft's γ = 2), no longer 1 − d (γ = 1, the old default, so runs of the old `draft()` setup changed); findings in #20.
- Raw or normalised φ for the draft's Mallows values (#21).
- A `switch_threshold` value, or none (#22).
- Symmetric or independently drawn directions for `beta`, as a separate study on WS or BA (#10).
- Cycle detection (#10): today a run that never settles only ends at `max_rounds` as not `converged`. Not needed for the `tl` plurality SA, where `converged` and `cw_exists` already show whether non-settling runs are the Condorcet-paradox profiles; needed for the rule comparisons and an SA with our voter (at the 30,000-round cap a veto trial with our voter takes 1–2 min, a Borda trial over 15 min). Ideas so far (14 Dec):
    - weight 1, a voter whose vote depends only on her view, a fixed turn order: the campaign is deterministic, so the first repeated state (ballots and views) is an exact cycle, found by hashing each round's state (or Brent's algorithm), with its period;
    - below weight 1 (or with `per_turn` or a random order) a repeat proves nothing and the long run is a random walk, not a periodic cycle: call it unsettled and describe its recurrent set instead: stop when no new ballot profile has appeared for a window of W rounds while ballots still change, and report the profiles visited with their time shares (b 90%, a and c 5% each is nearly settled at b), the winners' time shares, the winner changes and the share strategic over the window;
    - three classes per run: settled; outcome-stable (ballots still move, but the winner holds: 95 of notebook 21's 97 unsettled runs); unsettled (the winner changes);
    - outcome-stable from the tally: record the score vector each round, and compare its spread over the window with the winner's margin; under plurality, voters who oscillate can move a margin by at most 2 each, so a larger margin cannot fall to them alone (their observers may still move);
    - W in observations rather than rounds (rounds × weight), since the weights mostly set the clock (`sa_full`: they drive the rounds, hardly the share strategic or the winner); no W is safe, as with the old count of quiet rounds: rarely seen arcs (weight 0.001) and several oscillating voters lining up by chance can change a run after the window; so check the rule against the cap on a sample, as the stop was;
    - a test of the clock view: paired trials at weight 1 (exact cycles) and below, on the same electorates and graphs: same destinations and cycle measures, rounds about 1/weight longer.
- Visibility (for asymmetric weights) and the parameters of the draft's five shapes (#23).
