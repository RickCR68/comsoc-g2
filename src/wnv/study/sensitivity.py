"""Sobol' sensitivity analysis of the weighted Tsang & Larson model (Saltelli et al. 2010).

Trials:
    - every sample point runs `replicates` trials;
    - replicate r has the same seed at every point, so all points see the same electorates.

Command line:
    - `uv run python -m wnv.study.sensitivity configs/sa_baseline.toml` (`--workers`: 4 by default).
"""

from __future__ import annotations

import argparse
import time
import tomllib
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Literal, assert_never, get_args

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from .. import trial
from . import batch

# the factors a study can vary; `dummy` changes nothing (a pipeline check)
Factor = Literal["mean_degree", "mean_weight", "log10_concentration", "dummy"]


def set_factor(trial_settings: trial.Settings, factor: Factor, value: float) -> trial.Settings:
    """`trial_settings` with `factor` at `value`."""
    match factor:
        case "mean_degree":
            return replace(trial_settings, mean_out_degree=value)
        case "mean_weight":
            return replace(
                trial_settings, weighting_params={**trial_settings.weighting_params, "mean": value}
            )
        case "log10_concentration":
            return replace(
                trial_settings,
                weighting_params={**trial_settings.weighting_params, "concentration": 10.0**value},
            )
        case "dummy":
            return trial_settings
        case _:
            assert_never(factor)


@dataclass
class Study:
    """One sensitivity study, as in a TOML config."""

    name: str
    factors: dict[Factor, tuple[float, float]]  # factor -> (low, high), sampled uniformly
    settings: dict[str, Any] = field(default_factory=dict)  # fixed `trial.Settings` fields
    outputs: list[str] = field(default_factory=lambda: ["frac_strategic", "final_regret"])
    n_base: int = 64
    replicates: int = 4
    seed: int = 0

    def __post_init__(self) -> None:
        unknown = set(self.factors) - set(get_args(Factor))
        if unknown:
            raise ValueError(f"unknown factors {sorted(unknown)}; choose from {get_args(Factor)}")

    @classmethod
    def from_toml(cls, path: str | Path) -> Study:
        """Load a study config."""
        d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        d["factors"] = {k: (float(lo), float(hi)) for k, (lo, hi) in d["factors"].items()}
        return cls(**d)

    def settings_at(self, x: npt.ArrayLike) -> trial.Settings:
        """Settings at one sample point `x` (one value per factor, in order)."""
        trial_settings = trial.Settings(
            **{"topology_params": {}, "weighting_params": {}, **self.settings}
        )
        for name, value in zip(self.factors, np.asarray(x, dtype=float), strict=True):
            trial_settings = set_factor(trial_settings, name, float(value))
        return trial_settings


@dataclass
class Result:
    """Indices, raw trials and timing of one study."""

    indices: pd.DataFrame
    runs: pd.DataFrame
    seconds: float


def run(
    study: Study, workers: int = 1, checkpoint: str | Path | None = None, progress: bool = False
) -> Result:
    """Sample, run every point and compute first-order and total indices with 95% intervals.

    - `checkpoint`, `progress`: as in `batch.run_cells`, so an interrupted study resumes.
    """
    batches: list[pd.DataFrame] = []  # the trials of each call of the model, in order
    start = time.perf_counter()
    sobol_result = stats.sobol_indices(
        func=partial(
            _evaluate,
            study=study,
            batches=batches,
            workers=workers,
            checkpoint=checkpoint,
            progress=progress,
        ),
        n=study.n_base,
        dists=[stats.uniform(lo, hi - lo) for lo, hi in study.factors.values()],
        rng=np.random.default_rng(study.seed),
    )
    seconds = time.perf_counter() - start
    # SciPy's bootstrap takes no rng and draws from NumPy's global state: seed it, then restore it
    state = np.random.get_state()
    np.random.seed(study.seed)
    try:
        ci = sobol_result.bootstrap(confidence_level=0.95, n_resamples=999)
    finally:
        np.random.set_state(state)
    first, total = ci.first_order.confidence_interval, ci.total_order.confidence_interval
    # (outputs, factors); SciPy drops the first axis when there is one output
    indices = {
        name: np.atleast_2d(values)
        for name, values in {
            "S1": sobol_result.first_order,
            "S1_low": first.low,
            "S1_high": first.high,
            "ST": sobol_result.total_order,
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

    - a small `parameters` share means the factors matter little next to the electorate drawn, however their indices divide that share up.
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
    # what the command line accepts (argparse's usual names: `parser`, then `args`)
    parser = argparse.ArgumentParser(description="Run a Sobol' sensitivity study.")
    parser.add_argument("config")
    parser.add_argument("--workers", type=int, default=4)  # processes; up to the physical cores
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)  # the options given on the command line
    study = Study.from_toml(args.config)
    results_dir, raw_dir = Path(args.out) / "sa", Path(args.out) / "raw" / "sa"
    results_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    trials_file = raw_dir / f"{study.name}_trials.jsonl"  # every finished trial, so a rerun resumes
    before = trials_file.read_text(encoding="utf-8").count("\n") if trials_file.exists() else 0
    study_result = run(study, args.workers, checkpoint=trials_file, progress=True)
    ran = trials_file.read_text(encoding="utf-8").count("\n") - before  # the rest were read back
    study_result.indices.to_csv(results_dir / f"{study.name}_indices.csv", index=False)
    variance_split(study_result.runs, study.outputs).to_csv(
        results_dir / f"{study.name}_variance_split.csv"
    )
    trials = len(study_result.runs)
    timing = {
        "trials": trials,
        "ran": ran,
        "seconds": study_result.seconds,
        "workers": args.workers,
    }
    pd.DataFrame([timing]).to_csv(results_dir / f"{study.name}_timing.csv", index=False)
    study_result.runs.to_csv(raw_dir / f"{study.name}_runs.csv", index=False)
    print(
        f"{trials} trials, {ran} run in {study_result.seconds:.0f} s ({ran / study_result.seconds:.1f} per second)"
    )
    print(study_result.indices.round(3).to_string(index=False))


def _evaluate(
    X: np.ndarray,
    *,
    study: Study,
    batches: list[pd.DataFrame],
    workers: int,
    checkpoint: str | Path | None,
    progress: bool,
) -> np.ndarray:
    """The model as SciPy calls it: `X` (factors, points) -> mean outputs (outputs, points).

    - appends this call's trials to `batches`, numbering their points after the earlier calls'.
    """
    cells = [(study.name, study.settings_at(x)) for x in X.T]
    rows = pd.DataFrame(
        batch.run_cells(cells, study.replicates, workers, checkpoint=checkpoint, progress=progress)
    )
    first = sum(len(b) for b in batches) // study.replicates  # points in earlier batches
    rows["point"] = first + rows.index // study.replicates
    rows[list(study.factors)] = np.repeat(X.T, study.replicates, axis=0)
    batches.append(rows)
    means = rows.groupby("point")[study.outputs].mean()
    # a writable copy: SciPy writes into it, and pandas returns a read-only view of one column
    return np.array(means.to_numpy(dtype=float).T, dtype=float)


if __name__ == "__main__":
    main()
