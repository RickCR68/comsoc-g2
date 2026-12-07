# comsoc-g2: strategic voting on weighted networks

COMSOC 2026, group 2.
Voters sit on a social network and vote strategically.
In every round, voter *i* sees neighbour *j*'s current ballot with probability `w_ij`, the weight of the edge between them.
We study how the network's shape and its weights affect strategic voting and the quality of the winner.
Base paper: Tsang & Larson, *The Echo Chamber: Strategic Voting and Homophily in Social Networks* (AAMAS 2016); with every `w_ij = 1` our model is theirs.
The Python package is called `wnv`, for **w**eighted **n**etwork **v**oting.

## Status

The code is being moved in from the group's prototypes step by step, one reviewed commit at a time.
Planned order:

- [x] Setup: package skeleton, dependencies, lock file
- [x] Tests and formatting
- [x] Networks and edge weights
- [ ] Preference profiles (impartial culture, Mallows, PrefLib)
- [ ] Voting rules and outcome measures (regret, Condorcet efficiency)
- [ ] The Tsang & Larson model and its weighted extension
- [ ] Notebooks, sensitivity analysis, report text

## Setup

The steps are the same on macOS, Windows 11 and Linux, except where marked.

### 1. Install uv

[uv](https://docs.astral.sh/uv/getting-started/installation/) manages Python and the packages; it installs the right Python (3.15) by itself, so you don't need to install Python first.

| System | Command |
|---|---|
| macOS (Terminal) | `curl -LsSf https://astral.sh/uv/install.sh \| sh` or, with Homebrew, `brew install uv` |
| Windows 11 (PowerShell) | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 \| iex"` or `winget install --id=astral-sh.uv -e` |
| Linux | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |

Close and reopen the terminal afterwards, so it finds `uv`.

### 2. Get the code

```bash
git clone https://github.com/RickCR68/comsoc-g2.git
cd comsoc-g2
```

If you have an SSH key set up with GitHub, `git clone git@github.com:RickCR68/comsoc-g2.git` works too.

### 3. Install and check

Same commands everywhere (Terminal on macOS and Linux, PowerShell on Windows):

```bash
uv sync                                                # creates .venv with all dependencies, from uv.lock
uv run python -c "import wnv; print(wnv.__version__)"  # check: prints 0.1.0
```

`uv sync` installs exactly the versions in `uv.lock`, so everyone runs the same environment.
Run every command through `uv run`; then there is no environment to activate.
Notebooks: `uv run jupyter lab`.

### 4. Editor (VS Code, PyCharm, ...)

Point the editor's Python interpreter and notebook kernel at the project's environment:

| System | Interpreter path |
|---|---|
| macOS, Linux | `.venv/bin/python` |
| Windows 11 | `.venv\Scripts\python.exe` |

## Using it

```python
import numpy as np
from wnv import graphs, weights

# a network: 100 voters, mean degree 8, Watts-Strogatz (or "er", "ba", "holme_kim", "sbm", ...)
G = graphs.make_graph("ws", 100, 8, rng=1)
print(graphs.describe(G))  # mean degree, clustering, path length, ...

# edge weights: W[i, j] = probability that voter i sees voter j's ballot in a round
W = weights.make_weights("beta", G, rng=1, mean=0.3, concentration=2)
print(weights.describe(W))  # mean weight, heterogeneity, asymmetry, ...

# the graphs of Tsang & Larson (2016): directed ER and hER, undirected BA and hBA
g = graphs.make_paper_graph("ER", 169, graphs.PAPER_PARAMS["ER"][12], np.random.default_rng(1))
```

Every random function takes `rng` (a seed or a NumPy generator), so results are reproducible.

## Dependencies

For now: NumPy, SciPy, NetworkX and JupyterLab, plus pytest and ruff (see below).
Each later step adds the dependencies its code needs, so run `uv sync` again after pulling.

To add one yourself: `uv add <package>`.
It updates `pyproject.toml` and `uv.lock`; commit the two files together.

## Tests

```bash
uv run pytest
```

The tests guard the reproduction of the source paper and keep results consistent while we develop our own models.
Run them before pushing changes to the model code.
Anyone can add a test: put a `test_*.py` file in `tests/`, and `uv run pytest` picks it up.

## Formatting (optional)

```bash
uv run ruff format
```

Formats the code in one consistent style; nothing enforces it.

## Working together

Until the full contributing guide lands: work on a branch, open a pull request, and have a teammate review it before merging.
