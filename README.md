# Computational Social Choice - Group 2
Justus
Olga
Ricardo
Zora

Strategic voting on weighted social networks, COMSOC 2026, group 2.

Voters sit on a social network and vote strategically.
Each round, a voter sees a neighbour's current ballot with a probability given by the weight of the edge between them.
We look at how the shape of the network and its weights change strategic voting and the quality of the winner.

Our starting point is Tsang & Larson's *The Echo Chamber* (AAMAS 2016): with all weights equal to 1, our model should replicate theirs.

> The package is called `wnv`, short for weighted network voting.


## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/); (brings Python along if you don't have it installed yet)

- macOS: `brew install uv`, or `curl -LsSf https://astral.sh/uv/install.sh | sh`
- Windows 11 (PowerShell): `winget install --id=astral-sh.uv -e`
- Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`

Then, in a new terminal:

```bash
git clone https://github.com/RickCR68/comsoc-g2.git
cd comsoc-g2
uv sync
uv run python -c "import wnv; print(wnv.__version__)"
```

`uv sync` installs the exact versions in `uv.lock`; run it again after pulling, since new steps bring new dependencies.
Prefix commands with `uv run`, or point your editor at `.venv/bin/python` (`.venv\Scripts\python.exe` on Windows).

## Example

```python
import numpy as np

from wnv import trial
from wnv.scenario import graphs, weights

network = graphs.make_graph("ws", 100, 8, rng=1)  # 100 voters, mean out-degree 8
# observation_weights[i, j]: the chance that voter i sees voter j's ballot in a round
observation_weights = weights.make_weights("beta", network, rng=1, mean=0.3, concentration=2)
print(f"mean weight: {observation_weights[observation_weights > 0].mean():.2f}")

# Tsang & Larson's directed ER, with the paper's exact parameters, weighted the same way
paper_network = graphs.make_graph("tl_er", 169, 12, rng=1, **graphs.PAPER_PARAMS["tl_er"][12])
observation_weights = weights.make_weights("beta", paper_network, rng=1, mean=0.3)

# One trial of the T&L paper's model on such a weighted network
trial_settings = trial.Settings(weighting="beta", weighting_params={"mean": 0.3}, max_rounds=1000)
r = trial.run_trial(trial_settings, np.random.default_rng(0))
print(r.frac_strategic, r.final_regret)
```

## Experiments

```python
import pandas as pd

from wnv import trial
from wnv.study import batch

if __name__ == "__main__":
    cells = [(rule, trial.baseline(rule=rule)) for rule in ["plurality", "borda"]]
    rows = batch.run_cells(cells, reps=50, workers=4, checkpoint="results/raw/rules.jsonl")
    print(pd.DataFrame(rows).groupby("label")[["frac_strategic", "rounds", "poh"]].mean())
```

`trial.baseline()` is our setup, `trial.Settings()` the setup of the Tsang and Larson paper; both take changes to any setting in `docs/MODEL.md`.
Each row is one trial; with a `checkpoint`, an interrupted run resumes where it stopped.

## Notebooks

```bash
uv run jupyter lab
```

- `notebooks/checks/`: quick checks by eye that the code does what it should; each runs in a few minutes from the code alone. 01-05: the network shapes, the edge weights, the Tsang and Larson paper's setup, the preference profiles, and the outcome measures on one election; 06 the sampled voter, 07 the outcome classes, 08 the report's claims (the baseline, the stop and the reproduction). Run the one for the part you change.
- `notebooks/experiments/`: the runs behind the report, numbered by topic (the checks are the 0x range):
  - 00, the template: a small working experiment showing the layout (design, setup, cells, smoke run, runs, summary, paired difference, figure, analytical, conclusion), to copy for a new one;
  - 1x, the Tsang and Larson paper: 10 reproduction (Table 1, Experiment 2, Figures 5.1-5.4, convergence; `WNV_REPS` sets the trials per cell: 20 by default, the Tsang and Larson paper used 500 and 800), 11 hER's link probability, doubled as the draft read the paper or calibrated to ER's degree;
  - 2x, weights: 20 constant weights on the paper's graphs, 21 the weight schemes at one mean, 22 asymmetric observation and influencers, 23 Beta weights drawn symmetric or independent per direction;
  - 3x, voter and dynamics: 30 simultaneous against sequential updates, 31 the sampled voter's scenario count, 32 full information;
  - 4x, rules and outcomes: 40 the final profile per rule, 41 how often a switch helps, 42 announcing the winner;
  - 5x, robustness: 50 one setting at a time around the SA's centre (n, m, γ, poll smoothing, switch threshold);
  - 6x, sensitivity: 60 the Sobol' and PAWN study, 61 whether a smaller sample gives the same indices, 62 whether the SA's factors change who wins (corners and centre, paired electorates), 63 whether γ and poll smoothing interact with them, 64 whether the switch threshold does (sampled voter), 65 whether the electorate size does;
  - 90, trial details: trials picked from an experiment's checkpoint (`WNV_TRIALS`), such as those that hit `max_rounds`, rerun from their label and rep and drawn round by round.

  Notebooks 22, 41 and 42 hold only their design and earlier results until the model has what they need.

Check notebooks are committed with their outputs, so they can be read on GitHub; experiment notebooks without, since their results belong in `results/`.
In a check notebook, cells tagged `long` are the runs that take minutes; the smoke cell above each one runs the same code on a few trials, so a change can be checked in seconds without them.

## Sensitivity analysis

```bash
uv run python -m wnv.study.sensitivity configs/sa_baseline.toml
```

It runs 4 worker processes by default (`--workers`); the notebooks read theirs from `WNV_WORKERS`, also 4 by default.
Up to the number of physical cores is fastest: on a 4-core laptop with 8 threads, 8 workers ran slower than 4.

A study is a TOML file in `configs/`: `sa_baseline` the first study, `sa_pilot` whether n earns a place, `sa_full` the report's study (196,608 trials). It computes Sobol' indices (first-order, total and second-order) and PAWN indices with SALib. Indices and timing go to `results/sa/`, every trial to `results/raw/sa/` (not committed).

`--shard 1,4/10` runs only some pieces of a study, to split it across machines; join their `results/raw/sa/<name>_trials.jsonl` and rerun without `--shard`, which reads every trial back and computes the indices. `configs/sa_full_shards.sh` is the split we used for `sa_full` on three laptops.

## Limits

How large an election the code handles, measured on a 4-core laptop (Dec 2026, one trial of 20 rounds):

- **Voters (n)** are not the limit: the cost per round grows roughly linearly, for example 13 ms at n = 1000 and 31 ms at n = 2000 for our sampled voter under plurality.
- **Alternatives (m)** stop at 7 under every rule: the ballot classes store the fewest swaps between all m! rankings, which needs (m!)² × m(m−1)/2 entries, 42 GB at m = 8. Going higher means computing the swaps only for the voters' actual rankings.
- **The `tl` voter** is fast up to m = 4, where its tie probabilities have a closed form; from m = 5 they take a dynamic program: per trial, 7 s at n = 100 and 1 minute at n = 169 for m = 5, and 3 minutes at n = 169 for m = 6.
- **Borda and Copeland** have m! ballot classes, so our voter slows quickly with m: 18 ms per round at m = 4, 79 ms at m = 5 and 440 ms at m = 6 (Borda, n = 100). The `exact` voter handles at most 6 unseen voters with 24 classes.

## Modelling choices

`docs/MODEL.md` lists every modelling choice: its setting, the options, the default and where it comes from, and the open decisions.

## Layout

The package `src/wnv/` has four folders, each importing only from the ones above it:

- `scenario/`: what an election is made of: `graphs`, `weights`, `profiles`, `rules`;
- `dynamics/`: how the ballots change: `voter`, `ties`, `campaign`;
- `trial/`: one trial: `settings`, `run`, `metrics`;
- `study/`: many trials: `batch`, `summary`, `sensitivity`.

`types.py` holds the array types they share; `trial.Settings`, `trial.baseline`, `trial.OPTIONS`, `trial.run_trial` and `trial.run_trial_with_course` are the public path.

## Glossary

The levels of the model, from the smallest:

- **turn**: one voter observes her neighbours and may change her ballot;
- **round**: every voter takes one turn;
- **campaign**: rounds until a settled round (no change, and every voter has seen each neighbour's current ballot), or `max_rounds`; the report calls the campaign with its count an **election** (an election converges, reaches the round cap);
- **election** (in the code): the count of the ballots under the rule, on the truthful ballots and on the final ones;
- **trial**: one electorate, network, set of weights and campaign, with its measures (a replicate);
- **cell**: one `Settings`, run for several trials;
- **study**: many cells, such as a sensitivity analysis.

The **electorate** is the voters' true rankings and utilities, drawn once per trial.

Names in the code, with the report's symbol where it has one (Greek letters with their name); `probs` is short for probabilities.

Electorate:

| Code | Report | Meaning |
|---|---|---|
| `n`, `m` | $n$, $m$ | the number of voters and of alternatives; the voters are $N = \{1, \ldots, n\}$, the alternatives $A$ |
| `rule` | $F$ | the voting rule, resolute (ties broken by `tie_break`): plurality, antiplurality (report) or veto (code), Borda, Copeland |
| `rankings` (a `Profile`) | $r_i$, $r_i(a)$ | the voters' true rankings, best first; $r_i(a)$ is the position of a, 1 for her favourite |
| `culture` | | how the rankings are drawn: spatial (Tsang & Larson's), impartial culture (IC) or Mallows |
| `norm_phi` | $\phi$ (phi) | Mallows dispersion, always the normalised one: 0 gives every voter the central ranking, 1 is IC |
| `utilities` | $u_i(a)$ | voter i's utility for alternative a |
| `utility_exponent` | $\gamma$ (gamma) | the utility curvature: $u_i(a) = 1 - \delta_i(a)^\gamma$ on rankings, $-d(i, a)^\gamma$ on spatial preferences (2 for Tsang & Larson's) |
| | $\delta_i(a)$, $d(i, a)$ (delta, d) | the normalised rank of a for voter i, $(r_i(a) - 1)/(m - 1)$; the spatial distance between i and a |
| `own_utilities` | | one voter's row of `utilities` |

Network and weights:

| Code | Report | Meaning |
|---|---|---|
| `network` | $G = (N, E)$ | the directed graph; the edge i → j (arc, where the direction needs saying) means "i observes j"; an observation link when the report means the channel |
| `adjacency` | | its arcs as a 0/1 matrix |
| `mean_out_degree` (SA: `mean_degree`) | mean out-degree | how many voters each voter observes, on average |
| `observation_weights` | $w_{i,j}$ | the chance that voter i sees voter j's ballot in a round |
| `mean` (SA: `mean_weight`) | $\mu$ (mu) | the mean weight |
| `concentration` (SA: `log10_concentration`) | $\kappa$ (kappa) | how close the Beta weights stay to $\mu$: low is very unequal |
| `symmetric` | | both directions of an edge share one weight |

Voter:

| Code | Report | Meaning |
|---|---|---|
| `voter_type = "tl"` | their voter response | Tsang & Larson's voter: prospective ratings, plurality only |
| `"sampled"`, `"exact"` | sampled best response, exact best response | our voter: the ballot with the highest expected utility of the winner, from sampled or from all splits of the voters she has not seen |
| `seen_ballots` | $\tilde b_{ij}^t$, $O_i^t$ | the last ballot she observed of each neighbour j (the poll is built from it), and her view $O_i^t$: the voters she has observed at least once |
| `poll` | $c_{\mathcal B}$, $p_{\mathcal B}$ | the ballots in class $\mathcal B$ she counts (her own included, `counts_own_ballot`), and their smoothed share |
| `poll_smoothing` | $\alpha$ (alpha) | the smoothing, or prior: $\alpha m$ imaginary ballots spread over the B classes |
| `n_classes` | $B$ | the number of ballot classes $\mathcal B$: ballots that change every score the same way |
| `scenario_count` | $K$ | the scenarios (splits of the unseen voters) she draws per vote |
| `resample` | | new scenarios every vote (`per_turn`) or once per view (`per_information`) |
| `switch_threshold` | | she switches only for a gain above this share of her utility range |
| `tie_probs`, `near_tie_probs` | | the chance that two alternatives tie for first, or that one is a vote behind the leader (the thesis's $T(y, x)$) |
| `win_probs` | | the chance each alternative wins, for each ballot she may cast |
| `win_probs @ own_utilities` | $\mathit{EU}_i(x)$ | her expected utility of casting x, the representative of a ballot class (the ranking in it with the fewest swaps from her truthful one) |

Ballots: $b_i^t$ is voter i's ballot in round t and $\mathbf b^t$ the profile of them, where the course writes $R_i$ and $R$; so the report gives $R$ no other meaning.

Measures:

| Code | Report | Meaning |
|---|---|---|
| `converged` | converges (as the paper) | the campaign ends on a settled round before `max_rounds` |
| `frac_strategic` | | the share strategic: voters whose final ballot is not their truthful one |
| `strategic_changes` | strategic switches | changes to a ballot outside the class of her truthful one |
| `updates` | number of updates | ballot changes over the campaign (Tsang & Larson's Table 1) |
| `rounds`, `last_change` | | rounds run (the settled one included), and the round of the last ballot change |
| `winner_truthful`, `winner_final`, `winner_optimal` | truthful, final winner; best alternative | the winners on the truthful and on the final ballots, and the welfare-optimal alternative |
| `winner_changed` | | the final winner differs from the truthful one |
| `welfare` | social welfare | the sum of the voters' utilities for each alternative |
| `poh`, `pos` | PoH, PoS | the price of honesty (the truthful winner's welfare over the final one's; above 1 when strategy helped) and of stability (the final winner's over the best alternative's; 1 when it is the best) |
| `final_regret` | regret (no letter) | the average utility lost against the welfare-optimal alternative |
| `effective_final` | | the effective number of alternatives (Laakso & Taagepera's effective number of parties), $1 / \sum \text{share}^2$ |

Sensitivity analysis:

| Code | Report | Meaning |
|---|---|---|
| `factors` | | the settings the analysis varies |
| `n_base` | base points | the analysis runs `n_base` (2 · factors + 2) settings |
| `replicates` | | electorates per setting, with the same seeds at every setting |
| | Sobol' indices | first-order and total |

One letter, one meaning, also against the course's letters: $k$ is only a Borda position ($m - k$ points for position $k$), never a count of samples ($K$) or the concentration ($\kappa$) (the course's $k$ is a committee size); $w$ is only a weight (winners are $a$); $N$ is the voters; $R$ is the course's profile, never regret; $p_{\mathcal B}$ is the poll; $x$ is a ballot (a class's representative), although the course uses $x, y$ for alternatives; round caps are written in prose, not as $T$ (a set of alternatives in the course).
One word, one meaning: alternatives (not candidates), truthful (not sincere), converges (the paper's word; not settles), antiplurality (veto in the code), election (the campaign in the code), share strategic, strategic switch, last change.
Sources: the paper is Tsang & Larson (2016), the report ours, the course the lecture slides, the presentation our slides, the draft our 2-page draft.

`docs/MODEL.md` describes every setting of `trial.Settings`.

## Tests

```bash
uv run pytest --spec
uv run mypy        # checks the type hints in src/
uv run ruff format # OPTIONAL: it tidies the code;
```

The tests check that we still reproduce the paper and that results stay consistent as we build our own models.
They run in a random order (pytest-randomly), so a test that depends on another shows up; the header gives the seed (`Using --randomly-seed=N`, hidden by `-q`), and `uv run pytest --randomly-seed=N` repeats that order.
Run them before pushing changes to the model; to add one, drop a `test_*.py` file in `tests/`.

# Development

## Status

- [x] Setup and tests
- [x] Networks and edge weights
- [x] The Tsang & Larson model, with weights
- [x] Preference profiles
- [x] Voting rules inside the election (plurality, veto, Borda, Copeland) and outcome measures
- [x] Our best-response voter (sampled and exact)
- [x] Sensitivity analysis (a baseline study)
- [ ] The draft's network shapes and visibility weights
- [x] Convergence and replay measures (cycle detection to come)
- [ ] Experiments and report

## Odds and ends

- Add a dependency with `uv add <package>`, and commit `pyproject.toml` and `uv.lock` together.
- Work on a branch and ask a teammate to review your pull request.

