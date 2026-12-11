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

from wnv import graphs, trial, weights

G = graphs.make_graph("ws", 100, 8, rng=1)  # 100 voters, mean degree 8
W = weights.make_weights("beta", G, rng=1, mean=0.3, concentration=2)  # W[i, j] = P(i sees j)
print(f"mean weight: {W[W > 0].mean():.2f}")

# Tsang & Larson's directed ER, with the paper's exact parameters, weighted the same way
P = graphs.make_graph("tl_er", 169, 12, rng=1, **graphs.PAPER_PARAMS["tl_er"][12])
W = weights.make_weights("beta", P, rng=1, mean=0.3)

# One election of the paper's model on such a weighted graph
st = trial.Settings(weighting="beta", weight_params={"mean": 0.3})
r = trial.run_trial(st, np.random.default_rng(0))
print(r.frac_strategic, r.outcomes["final_regret"])
```

## Experiments

```python
import pandas as pd

from wnv import batch, trial

if __name__ == "__main__":
    cells = [(rule, trial.baseline(rule=rule)) for rule in ["plurality", "borda"]]
    rows = batch.run_cells(cells, reps=50, workers=8, checkpoint="results/raw/rules.jsonl")
    print(pd.DataFrame(rows).groupby("label")[["frac_strategic", "rounds", "poh"]].mean())
```

`trial.baseline()` is our setup, `trial.Settings()` the paper's; both take changes to any setting in `docs/MODEL.md`.
Each row is one trial; with a `checkpoint`, an interrupted run resumes where it stopped.

## Notebooks

```bash
uv run jupyter lab
```

- `notebooks/checks/`: quick checks by eye that the code does what it should; each runs in a few minutes from the code alone. The network shapes, the edge weights, the paper's setup, the preference profiles, and the outcome measures on one election. Run the one for the part you change.
- `notebooks/experiments/`: the runs behind the report. The paper reproduction (Table 1, Experiment 2, Figures 5.1–5.4, convergence; `WNV_REPS` sets the trials per cell: 20 by default, the paper used 500 and 800) and the sensitivity analysis.

Check notebooks are committed with their outputs, so they can be read on GitHub; experiment notebooks without, since their results belong in `results/`.

## Sensitivity analysis

```bash
uv run python -m wnv.sensitivity configs/sa_baseline.toml --workers 8
```

A study is a TOML file in `configs/`. Indices and timing go to `results/sa/`, every trial to `results/raw/sa/` (not committed).

## Modelling choices

`docs/MODEL.md` lists every modelling choice: its setting, the options, the default and where it comes from, and the open decisions.

## Tests

```bash
uv run pytest --spec
uv run mypy        # checks the type hints in src/
uv run ruff format # OPTIONAL: it tidies the code;
```

The tests check that we still reproduce the paper and that results stay consistent as we build our own models.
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

