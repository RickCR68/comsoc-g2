#!/bin/zsh
# Resume after the interruption. From experiments/rerun_arch_fixes.
set -x
cd code
uv run python ../observation/run.py 100 > ../observation/run.log 2>&1
uv run python ../rules_success/run.py 60 > ../rules_success/run.log 2>&1
uv run python ../sim_vs_seq/run.py 60 > ../sim_vs_seq/run.log 2>&1
uv run python ../full_info/run.py 100 > ../full_info/run.log 2>&1
