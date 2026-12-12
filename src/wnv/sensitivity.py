"""Sobol' sensitivity analysis of the weighted Tsang & Larson model (Saltelli et al. 2010).

Every sample point runs ``replicates`` trials; replicate r has the same seed at every point, so
all points see the same electorates. Run a study from the command line::

    uv run python -m wnv.sensitivity configs/sa_baseline.toml --workers 8
"""

from __future__ import annotations

import argparse
import time
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from . import batch, trial

FACTORS: dict[str, Callable[[trial.Settings, float], trial.Settings]] = {
    "mean_degree": lambda st, v: replace(st, mean_out_degree=v),
    "mean_weight": lambda st, v: replace(st, weighting_params={**st.weighting_params, "mean": v}),
    "log10_concentration": lambda st, v: replace(
        st, weighting_params={**st.weighting_params, "concentration": 10.0**v}
    ),
    "dummy": lambda st, v: st,
}
"""How each factor changes a run's settings; ``dummy`` changes nothing (a pipeline check)."""


@dataclass
class Study:
    """One sensitivity study, as in a TOML config."""

    name: str
    factors: dict[str, tuple[float, float]]
    """Factor name -> (low, high), sampled uniformly."""
    settings: dict[str, Any] = field(default_factory=dict)
    """Fixed ``trial.Settings`` fields."""
    outputs: list[str] = field(default_factory=lambda: ["frac_strategic", "final_regret"])
    n_base: int = 64
    replicates: int = 4
    seed: int = 0

    def __post_init__(self) -> None:
        unknown = set(self.factors) - set(FACTORS)
        if unknown:
            raise ValueError(f"unknown factors {sorted(unknown)}; choose from {sorted(FACTORS)}")

    @classmethod
    def from_toml(cls, path: str | Path) -> Study:
        """Load a study config."""
        d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        d["factors"] = {k: (float(lo), float(hi)) for k, (lo, hi) in d["factors"].items()}
        return cls(**d)

    def settings_at(self, x: npt.ArrayLike) -> trial.Settings:
        """Settings at one sample point ``x`` (one value per factor, in order)."""
        st = trial.Settings(**{"topology_params": {}, "weighting_params": {}, **self.settings})
        for name, value in zip(self.factors, np.asarray(x, dtype=float), strict=True):
            st = FACTORS[name](st, float(value))
        return st


@dataclass
class Result:
    """Indices, raw trials and timing of one study."""

    indices: pd.DataFrame
    runs: pd.DataFrame
    seconds: float


def run(study: Study, workers: int = 1) -> Result:
    """Sample, run every point and compute first-order and total indices with 95% intervals."""
    batches: list[pd.DataFrame] = []

    def model(X: np.ndarray) -> np.ndarray:  # X: (factors, points) -> (outputs, points)
        cells = [(study.name, study.settings_at(x)) for x in X.T]
        rows = pd.DataFrame(batch.run_cells(cells, study.replicates, workers))
        first = sum(len(b) for b in batches) // study.replicates  # points in earlier batches
        rows["point"] = first + rows.index // study.replicates
        rows[list(study.factors)] = np.repeat(X.T, study.replicates, axis=0)
        batches.append(rows)
        means = rows.groupby("point")[study.outputs].mean()
        # a writable copy: SciPy writes into it, and pandas returns a read-only view of one column
        return np.array(means.to_numpy(dtype=float).T, dtype=float)

    start = time.perf_counter()
    res = stats.sobol_indices(
        func=model,
        n=study.n_base,
        dists=[stats.uniform(lo, hi - lo) for lo, hi in study.factors.values()],
        rng=np.random.default_rng(study.seed),
    )
    seconds = time.perf_counter() - start
    # SciPy's bootstrap takes no rng and draws from NumPy's global state: seed it, then restore it
    state = np.random.get_state()
    np.random.seed(study.seed)
    try:
        ci = res.bootstrap(confidence_level=0.95, n_resamples=999)
    finally:
        np.random.set_state(state)
    first, total = ci.first_order.confidence_interval, ci.total_order.confidence_interval
    # (outputs, factors); SciPy drops the first axis when there is one output
    indices = {
        name: np.atleast_2d(values)
        for name, values in {
            "S1": res.first_order,
            "S1_low": first.low,
            "S1_high": first.high,
            "ST": res.total_order,
            "ST_low": total.low,
            "ST_high": total.high,
        }.items()
    }
    rows = [
        {"output": out, "factor": name, **{key: a[o, k] for key, a in indices.items()}}
        for o, out in enumerate(study.outputs)
        for k, name in enumerate(study.factors)
    ]
    return Result(pd.DataFrame(rows), pd.concat(batches, ignore_index=True), seconds)


def variance_split(runs: pd.DataFrame, outputs: list[str]) -> pd.DataFrame:
    """Share of the variance over all trials due to the sample point, the seed, and the rest.

    A small ``parameters`` share means the factors matter little next to the electorate drawn,
    however their indices divide that share up.
    """
    rows = []
    for out in outputs:
        f = runs.pivot(index="point", columns="rep", values=out).to_numpy(dtype=float)
        total = f.var()
        p, s = f.mean(axis=1).var() / total, f.mean(axis=0).var() / total
        rows.append({"output": out, "parameters": p, "seeds": s, "rest": 1 - p - s})
    return pd.DataFrame(rows).set_index("output")


def main(argv: list[str] | None = None) -> None:
    """Command line: run a study and save its results."""
    ap = argparse.ArgumentParser(description="Run a Sobol' sensitivity study.")
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    study = Study.from_toml(a.config)
    res = run(study, a.workers)
    out, raw = Path(a.out) / "sa", Path(a.out) / "raw" / "sa"
    out.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    res.indices.to_csv(out / f"{study.name}_indices.csv", index=False)
    variance_split(res.runs, study.outputs).to_csv(out / f"{study.name}_variance_split.csv")
    trials = len(res.runs)
    timing = {"trials": trials, "seconds": res.seconds, "workers": a.workers}
    pd.DataFrame([timing]).to_csv(out / f"{study.name}_timing.csv", index=False)
    res.runs.to_csv(raw / f"{study.name}_runs.csv", index=False)
    print(f"{trials} trials in {res.seconds:.0f} s ({trials / res.seconds:.1f} per second)")
    print(res.indices.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
