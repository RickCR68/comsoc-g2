#!/bin/zsh
# Long runs, one after another (6 cores). Run from experiments/rerun_arch_fixes.
set -x
cd code/notebooks/experiments
WNV_REPS=200 uv run jupyter nbconvert --to notebook --execute 01_paper_reproduction.ipynb \
  --ExecutePreprocessor.timeout=-1 --output-dir ../../../tl_replication --output 01_paper_reproduction_executed.ipynb
cd ../../
uv run python -m wnv.sensitivity ../sobol/sa_more.toml --workers 6 --out ../sobol/results
