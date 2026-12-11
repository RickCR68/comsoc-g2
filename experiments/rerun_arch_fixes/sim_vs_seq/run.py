"""Simultaneous vs sequential updating (report 3.4), paired, on our baseline.

trial.baseline(rule=..., update=...) for the four rules, cultures tl_spatial and ic. Sequential
uses the baseline's random order (drawn once per run). Same electorate, graph and weights in both
schedules. Run from code/:  uv run python ../sim_vs_seq/run.py REPS
"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parents[1] / "lib"))
from common import run_jobs, run_one
from wnv import trial

OUT = Path(__file__).parent
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 60

def one(job):
    st = job["st"]
    r = run_one(st, job["pair"], job["rep"])
    return {"job_id": job["job_id"], "rule": st.rule, "culture": st.culture, "update": st.update,
            "rep": job["rep"], **r}

if __name__ == "__main__":
    jobs = [{"job_id": f"{rule}/{c}/{u}/{rep}", "st": trial.baseline(rule=rule, culture=c, update=u),
             "pair": f"timing/{c}", "rep": rep}
            for rule in ("plurality", "borda", "veto", "copeland") for c in ("tl_spatial", "ic")
            for u in ("sequential", "simultaneous") for rep in range(REPS)]
    df = run_jobs(jobs, one, OUT / "trials.csv")
    cols = ["converged", "rounds", "last_change", "frac_strategic", "strategic_changes",
            "winner_changed", "final_regret", "final_is_cw"]
    s = df.groupby(["culture", "rule", "update"])[cols].mean()
    s.round(4).to_csv(OUT / "summary.csv")
    # paired differences sim - seq with 95% normal CI
    w = df.pivot_table(index=["culture", "rule", "rep"], columns="update", values=cols)
    rows = []
    for c in cols:
        d = (w[(c, "simultaneous")].astype(float) - w[(c, "sequential")].astype(float)).groupby(level=[0, 1])
        for k, v in d:
            rows.append({"culture": k[0], "rule": k[1], "metric": c, "sim_minus_seq": v.mean(),
                         "ci95": 1.96 * v.std(ddof=1) / len(v) ** 0.5, "n": len(v)})
    pd.DataFrame(rows).round(4).to_csv(OUT / "paired_differences.csv", index=False)
    print(s.round(3).to_string())
