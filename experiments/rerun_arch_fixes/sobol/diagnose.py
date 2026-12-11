"""Why the Sobol' welfare outputs were all 0: does the final winner ever change across points?"""
import numpy as np, pandas as pd
from wnv import sensitivity, batch
study = sensitivity.Study.from_toml("configs/sa_baseline.toml")
rng = np.random.default_rng(1)
rows = []
for k in range(12):
    x = [rng.uniform(lo, hi) for lo, hi in study.factors.values()]
    st = study.settings_at(x)
    for rep in range(12):
        r = batch._work((study.name, st, rep))
        rows.append({"point": k, "rep": rep, **{f: v for f, v in zip(study.factors, x)},
                     **{o: r[o] for o in study.outputs}, "wt": r["winner_truthful"], "wf": r["winner_final"]})
df = pd.DataFrame(rows)
df.to_csv("../sobol/diagnose_runs.csv", index=False)
print("share of trials whose final winner != truthful winner:", (df.wt != df.wf).mean())
print("distinct final winners per seed across points:\n", df.groupby("rep").wf.nunique().value_counts())
print(df.groupby("point")[study.outputs].mean().round(4))
print(df[["poh","pos","final_regret"]].describe())
