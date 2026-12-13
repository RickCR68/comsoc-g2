"""Sobol' and PAWN sensitivity analysis of the weighted Tsang & Larson model, with SALib.

Methods:
    - Sobol': first-order, total and second-order indices of each output's mean over the replicates (Saltelli et al. 2010);
    - PAWN: per factor, the KS distance between an output's distribution within a slice of the factor and overall (Pianosi & Wagener 2015).

Trials:
    - SALib's sample points: per base point, A, A with each factor from B, B with each factor from A, then B;
    - every sample point runs `replicates` trials;
    - replicate r has the same seed at every point, so all points see the same electorates.

Command line:
    - `uv run python -m wnv.study.sensitivity configs/sa_baseline.toml` (`--workers`: 4 by default);
    - `--shard 1,4/10`: run only pieces 1 and 4 of 10, on one of several machines, and compute no indices;
        - piece i holds the points whose number is i - 1 modulo 10, so every piece mixes all corners;
        - join the machines' `results/raw/sa/<name>_trials.jsonl` into one and rerun without `--shard`: it reads every trial back.
"""

from __future__ import annotations

import argparse
import itertools
import time
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, assert_never, get_args

import numpy as np
import numpy.typing as npt
import pandas as pd
from SALib.analyze import pawn as pawn_analysis
from SALib.analyze import sobol as sobol_analysis
from SALib.sample import sobol as sobol_sample

from .. import trial
from . import batch

# the factors a study can vary; `log10_n` is rounded to a whole electorate; `dummy` changes
# nothing (a pipeline check)
Factor = Literal[
    "mean_degree", "mean_weight", "log10_concentration", "utility_exponent", "log10_n", "dummy"
]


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
        case "utility_exponent":
            return replace(trial_settings, utility_exponent=value)
        case "log10_n":
            return replace(trial_settings, n=round(10.0**value))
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

    def points(self) -> npt.NDArray[np.float64]:
        """SALib's sample points, one row per point, with one value per factor."""
        # a `Generator`, not an int: SALib treats a seed of 0 as none
        return np.asarray(
            sobol_sample.sample(self.problem, self.n_base, seed=np.random.default_rng(self.seed)),
            dtype=float,
        )

    @property
    def problem(self) -> dict[str, Any]:
        """The factors as SALib describes them."""
        return {
            "num_vars": len(self.factors),
            "names": list(self.factors),
            "bounds": [list(bounds) for bounds in self.factors.values()],
        }


@dataclass
class Result:
    """Indices, raw trials and timing of one study."""

    indices: pd.DataFrame
    interactions: pd.DataFrame  # second-order indices, one row per output and pair of factors
    pawn: pd.DataFrame  # PAWN indices, one row per output and factor
    runs: pd.DataFrame
    seconds: float


def run(
    study: Study, workers: int = 1, checkpoint: str | Path | None = None, progress: bool = False
) -> Result:
    """Sample, run every point and compute the Sobol' indices (first-order, total, second-order) with 95% intervals, and PAWN's.

    - `checkpoint`, `progress`: as in `batch.run_cells`, so an interrupted study resumes;
    - the intervals are SALib's: the index plus or minus 1.96 bootstrap standard deviations;
    - PAWN uses every trial at the A and B points, which are independent; the other points repeat their values.
    """
    points = study.points()
    start = time.perf_counter()
    cells = [(study.name, study.settings_at(x)) for x in points]
    runs = pd.DataFrame(
        batch.run_cells(cells, study.replicates, workers, checkpoint=checkpoint, progress=progress)
    )
    runs["point"] = runs.index // study.replicates
    runs[list(study.factors)] = np.repeat(points, study.replicates, axis=0)
    means = runs.groupby("point")[
        study.outputs
    ].mean()  # each output's mean over a point's replicates
    seconds = time.perf_counter() - start
    names = list(study.factors)
    indices, interactions = [], []
    for out in study.outputs:
        result = sobol_analysis.analyze(
            study.problem,
            means[out].to_numpy(dtype=float),
            num_resamples=999,
            seed=np.random.default_rng(study.seed),
        )
        for k, name in enumerate(names):
            row: dict[str, Any] = {"output": out, "factor": name}
            for index in ("S1", "ST"):
                value, conf = result[index][k], result[f"{index}_conf"][k]
                row |= {index: value, f"{index}_low": value - conf, f"{index}_high": value + conf}
            indices.append(row)
        for a, b in itertools.combinations(range(len(names)), 2):
            value, conf = result["S2"][a, b], result["S2_conf"][a, b]
            interactions.append(
                {"output": out, "factor_a": names[a], "factor_b": names[b], "S2": value}
                | {"S2_low": value - conf, "S2_high": value + conf}
            )
    block = 2 * len(names) + 2  # A is the first point of each block, B the last
    independent = runs[(runs.point % block).isin([0, block - 1])]
    pawn = []
    for out in study.outputs:
        known = independent[out].notna()
        result = pawn_analysis.analyze(
            study.problem,
            independent.loc[known, names].to_numpy(dtype=float),
            independent.loc[known, out].to_numpy(dtype=float),
            S=10,
        )
        pawn += [
            {"output": out, "factor": name}
            | {stat: result[stat][k] for stat in ("minimum", "median", "maximum")}
            for k, name in enumerate(names)
        ]
    return Result(
        pd.DataFrame(indices), pd.DataFrame(interactions), pd.DataFrame(pawn), runs, seconds
    )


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


def run_shard(
    study: Study,
    shards: set[int],
    of: int,
    workers: int = 1,
    checkpoint: str | Path | None = None,
    progress: bool = False,
) -> int:
    """Run only the points whose number modulo `of` is in `shards`, for one of several machines; the number of trials.

    - `checkpoint`, `progress`: as in `batch.run_cells`; the machines' checkpoints together complete `run`'s.
    """
    cells = [
        (study.name, study.settings_at(x))
        for point, x in enumerate(study.points())
        if point % of in shards
    ]
    batch.run_cells(cells, study.replicates, workers, checkpoint=checkpoint, progress=progress)
    return len(cells) * study.replicates


def main(argv: list[str] | None = None) -> None:
    """Command line: run a study and save its results."""
    parser = argparse.ArgumentParser(description="Run a Sobol' sensitivity study.")
    parser.add_argument("config")
    parser.add_argument("--workers", type=int, default=4)  # processes; up to the physical cores
    parser.add_argument("--out", default="results")
    parser.add_argument("--shard", help="pieces i,j,.../k of the points to run, from 1")
    args = parser.parse_args(argv)
    study = Study.from_toml(args.config)
    results_dir, raw_dir = Path(args.out) / "sa", Path(args.out) / "raw" / "sa"
    results_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    trials_file = raw_dir / f"{study.name}_trials.jsonl"  # every finished trial, so a rerun resumes
    before = trials_file.read_text(encoding="utf-8").count("\n") if trials_file.exists() else 0
    if args.shard:
        pieces, of = args.shard.split("/")
        shards = {int(piece) - 1 for piece in pieces.split(",")}
        trials = run_shard(study, shards, int(of), args.workers, trials_file, progress=True)
        print(f"shard {args.shard}: {trials} trials in {trials_file}")
        return
    study_result = run(study, args.workers, checkpoint=trials_file, progress=True)
    ran = trials_file.read_text(encoding="utf-8").count("\n") - before  # the rest were read back
    study_result.indices.to_csv(results_dir / f"{study.name}_indices.csv", index=False)
    study_result.interactions.to_csv(results_dir / f"{study.name}_interactions.csv", index=False)
    study_result.pawn.to_csv(results_dir / f"{study.name}_pawn.csv", index=False)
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


if __name__ == "__main__":
    main()
