# Reruns on the current model (branch `architecture-fixes`, commit e5a551b)

All results are from a copy of `origin/architecture-fixes` at e5a551b (11 Dec, 05:15), exported to
`code/`. Nothing in `src/wnv` was changed, and nothing was committed or pushed. Each experiment has
its own folder here, with a `run.py`, the raw trials (`trials.csv`) and summaries. The scripts share
`lib/common.py`, which is `trial.run_trial` plus two additions: a custom observation matrix, and
replays of a random sample of at most 10 strategic changes per election. The package replays every
change, which means thousands of extra elections per trial under Borda and veto.

"Baseline" means `trial.baseline()`: 100 voters, a Watts–Strogatz graph with 600 links, every
weight 0.5, our sampled voter reusing its samples per view, random order, and a stop after 20 quiet
rounds (cap 300). Every comparison is paired, so all conditions see the same electorates.

## 1. Tsang & Larson replication (notebook 01, 200 trials per cell)

Folder: `tl_replication/` (the executed notebook and `fig1–5.png`).

The current code reproduces Table 1. Every share of strategic voters is within 0.6 points of the
paper's, and every PoH/PoS value is within 0.035 of it:

| graph | variant | strategic (ours / paper) | updates | PoH | PoS |
|---|---|---|---|---|---|
| ER | seq/lex | 0.272 / 0.268 | 59.3 / 57.9 | 1.233 / 1.231 | 1.076 / 1.080 |
| ER | seq/prob | 0.265 / 0.267 | 57.3 / 57.2 | 1.245 / 1.229 | 1.069 / 1.078 |
| ER | sim/lex | 0.277 / 0.277 | 78.1 / 78.6 | 1.243 / 1.252 | 1.073 / 1.069 |
| BA | seq/lex | 0.249 / 0.243 | 46.1 / 44.9 | 1.246 / 1.213 | 1.094 / 1.087 |
| BA | seq/prob | 0.241 / 0.235 | 44.3 / 43.3 | 1.214 / 1.213 | 1.095 / 1.100 |
| BA | sim/lex | 0.251 / 0.252 | 68.4 / 68.6 | 1.225 / 1.215 | 1.077 / 1.088 |

**Share of strategic voters against degree** (`fig2.png`). The share rises with mean out-degree on
all four graphs, as in the paper. With m = 4 it goes from 0.11–0.23 at degree 8 to 0.23–0.30 at
degree 28. ER is highest at low degree, and hBA is lowest throughout. With m = 3 the shares are about
half as large (0.06–0.17).

**PoH and PoS against degree** (`fig3.png`). On ER and BA, PoH (1.2–1.25 for m = 4) is above PoS
(1.05–1.1), so strategic voting improved welfare. On the homophilous graphs (hER, hBA), PoS is
higher (1.15–1.25) and PoH is lower, so welfare ends up worse. Neither curve moves much with
degree. The 95% intervals are about ±0.05 to 0.07.

On convergence, all Table 1 runs converged, and 99.9% of Experiment 2 runs did (mean 3–4 rounds).
On SF ratio, at degree 12 the share below 0.1 is 0.82 on ER and 0.60 on hER (paper: about 0.80 and
0.65).

## 2. Full-information check (Meir et al. 2010; study 1), 9,600 trials

Folder: `full_info/`. The setup is a complete graph with weight 1, the exact best-response voter,
lex ties, a truthful start, sequential updates, and a cap of 200 rounds. The design crosses rule ×
culture {ic, tl_spatial} × m {3,4,5} × n {25,169} × order {index, random}, with 100 trials per cell.

| rule | converged | mean rounds | moves | winner changed | cycles | final = Condorcet |
|---|---|---|---|---|---|---|
| plurality | **100%** | 1.5 | 3.4 | 7.2% | 0 | 61% (truthful 57%) |
| Copeland | **100%** | 1.4 | 2.2 | 4.3% | 0 | 90% (truthful 91%) |
| veto | 96.2% | 9.7 | 99 | 25% | 3.8% | 48% (truthful 44%) |
| Borda | 93.5% | 16.6 | 403 | 10% | 0.9% | 74% (truthful 76%) |

Plurality always converges, as Meir et al. prove for best response from the truthful profile. The
same holds for Copeland in this sample. Veto and Borda can cycle. These numbers are close to the
earlier run on `main` (plurality 100%, Copeland 100%, veto 96.1%, Borda 93.8%).

## 3. How often strategic switches help, per rule (report 3.3)

Folder: `rules_success/`. Baseline with the rule varied, 60 elections per rule and culture.
"Helped" means the voter prefers the actual final winner to the winner when she is replayed as
sincere at that turn, with the same random draws. Shares are taken over 10 sampled changes per
election.

| culture | rule | switches helped | hurt | elections with a helpful switch* | converged | winner ≠ truthful |
|---|---|---|---|---|---|---|
| ic | plurality | 10.7% | 6.8% | 45% | 95% | 33% |
| ic | Borda | 14.2% | 12.0% | 57% | 3% | 53% |
| ic | veto | **26.3%** | 24.8% | **95%** | 0% | 43% |
| ic | Copeland | 6.7% | 5.7% | 27% | 57% | 58% |
| tl_spatial | plurality | 6.1% | 4.1% | 25% | 95% | 30% |
| tl_spatial | Borda | 3.7% | 2.0% | 17% | 15% | 18% |
| tl_spatial | veto | **8.2%** | 7.8% | **40%** | 2% | 52% |
| tl_spatial | Copeland | 2.0% | 2.5% | 13% | 50% | 12% |

\* Among the sampled replays, so this is a lower bound for elections with many switches.

The ranking matches report 3.3. Veto gives by far the most successful strategic voting, both per
switch and per election. Copeland gives the least, and plurality and Borda fall in between. One
difference from the earlier report: in our baseline, Borda and veto almost never converge (they
cycle until the 300-round cap, with thousands of switches), so under veto almost every switch that
helps is matched by one that hurts. On the spatial culture, strategy lowered regret compared with the
truthful winner under plurality, Borda and veto, and raised it under Copeland.

## 4. Asymmetric observation and broadcast vs listen (reports 3.1 / 3.2)

Folder: `observation/` (100 paired elections per cell, plurality, two cultures).

**3.1:** Unequal directions (0.8/0.2 against 0.5/0.5, at the same 300 expected observations per
round) changed neither the share of strategic voters (within 1 point) nor the rate of winner changes
or helpful switches. Only fully one-way links (1/0) mattered: they cut the share of strategic voters
from 18–20% to 8–9%, and the share of elections with a helpful switch from 36% to 11–14% (ic).

**3.2:** Broadcast against listen made no consistent difference to helpful switches, winner changes
or welfare (all paired intervals include 0). Listening influencers switched more often only under
ic (10.9 against 1.5 per election), not under the spatial culture.

## 5. Simultaneous vs sequential updating (report 3.4)

Folder: `sim_vs_seq/`. Baseline, four rules × two cultures, 60 paired elections each. The
prior/threshold part is dropped.

The update schedule changed none of the outcomes. Every paired difference in share strategic (at
most 2 points), winner changed, final regret and Condorcet efficiency has a 95% interval that
includes 0. Simultaneous updating makes the dynamics longer: more ballot changes under Borda and veto
(about +300 to +850 per election), and slightly lower convergence under Copeland (−8 to −12 points) and
Borda (−3 to −8). These differences are also within noise at 60 pairs. Plurality converges in about
95% of elections under both schedules.

## 6. Sobol' sensitivity (why welfare was 0, and the rerun)

Folder: `sobol/` (`diagnose.py`, `sa_more.toml`, `results/`).

**Why it was 0.** The old study (`configs/sa_baseline.toml`) used only 4 replicates per point, and
every point uses the same 4 seeds. For each of those 4 seeds, the final winner was the same at every
sampled point, so PoH, PoS, regret and `final_is_cw` had zero variance across points. With 12 seeds,
a third of them do change winner across points (`diagnose.py`). SciPy then reports indices of 0, with
no intervals. This was a sample-size problem, not a bug in the welfare code.

**Rerun.** I used n_base 256 and 32 replicates: 49,152 trials, which took 21 minutes on 6 workers.
The settings and ranges are otherwise as in `sa_baseline` (tl_er, beta weights, adaptive stopping,
degree 8–28, mean weight 0.05–0.95, log10 concentration −0.5 to 2, plus a dummy factor). The welfare
indices are now nonzero, but they barely depend on the factors:

| output | variance from factors | from seeds | main effects S1 (degree / weight / conc.) |
|---|---|---|---|
| frac_strategic | 6.5% | 87% | 0.34 / 0.20 / 0.10 |
| rounds | 52% | 3% | 0.06 / **0.63** / 0.05 |
| converged | 28% | 1% | 0.03 / **0.46** / 0.16 |
| PoH | 0.4% | 93% | 0.10 / 0.11 / 0.01 (intervals include 0) |
| PoS, regret | 1.3% | 77% | ≈0.1 / 0.1 / 0 (intervals include 0) |
| final_is_cw | 0.7% | 84% | ≈0.1 / 0.06 / 0.03 (intervals include 0) |

For the welfare outputs, every total index is about 0.8–1.0 and the main effects are not
significant. The welfare differences across points are scattered winner flips, not a smooth effect
of any factor. So the honest reading is that within these ranges, degree and weights set how long
the dynamics take (mean weight explains about two-thirds of the variance in rounds) and some of the
share of strategic voters. They do not set which candidate wins. The dummy factor is 0 throughout, as
it should be.

## 7. Winner announcement (rerun of the 9 Dec study)

Folder: `winner_announcement/` (`run.py`, `trials.csv`, `summary.csv`, `paired_differences.csv`).
The setup is now our baseline instead of the old ER / Beta(0.3) setup, with 60 paired elections per
rule and culture (was 30). In the announce condition, every voter learns the current winner before
each round. She keeps only the sampled splits of the unseen ballots in which that candidate wins,
and falls back to the plain voter when none does (that happens in 15–40% of votes). Starred values
are significant at 95%, from paired intervals.

| | plurality | Borda | veto | Copeland |
|---|---|---|---|---|
| winner switches per election (ic) | 0.8 → 3.1* | 55 → 168* | 194 → 300* | 13 → 3 |
| winner switches per election (spatial) | 0.5 → 1.0* | 9 → 27* | 39 → 134* | 1.1 → 0.6 |
| converged (ic) | 97% → 82%* | 3% → 18%* | 0% → 0% | 42% → 30% |
| converged (spatial) | 90% → 95% | 20% → 57%* | 0% → 13%* | 63% → 80%* |
| share strategic (ic / spatial, points) | +4* / −2* | +3* / −8* | +5* / +7* | **−12* / −17*** |
| final = Condorcet (ic) | 47% → 35%* | 33% → 25% | 27% → 15% | 25% → 25% |

**What holds from 9 Dec:** the announcement makes the winner flip much more often under plurality,
Borda and veto, but not under Copeland. Copeland voters strategise clearly less (−12 and −17
points), and spatial Copeland converges more often. With IC, plurality converges less often.

**What changed:**
- Borda (both cultures) and spatial veto now converge more often with the announcement. Before,
  they never converged in either condition.
- Spatial plurality convergence no longer drops (it did before: 83% → 53%).
- On welfare, IC Copeland is no longer worse. Instead the announcement hurts under IC for plurality
  (Condorcet winner 47% → 35%), Borda and veto (higher regret). Spatial welfare differences are all
  within noise.

## Commands run

All were run from `experiments/rerun_arch_fixes/code` after
`git fetch origin architecture-fixes`, `git archive origin/architecture-fixes | tar -x -C code` and
`uv sync`:

```
WNV_REPS=200 uv run jupyter nbconvert --to notebook --execute notebooks/experiments/01_paper_reproduction.ipynb
uv run python -m wnv.sensitivity ../sobol/sa_more.toml --workers 6 --out ../sobol/results
uv run python ../observation/run.py 100
uv run python ../rules_success/run.py 60
uv run python ../sim_vs_seq/run.py 60
uv run python ../full_info/run.py 100
uv run python ../winner_announcement/run.py 60
```
