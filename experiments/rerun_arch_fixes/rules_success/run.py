"""How often strategic switches help the switching voter, per rule (report 3.3), on our baseline.

trial.baseline(rule=...): 100 voters, WS graph (600 links), weights 0.5, sampled voter reusing its
samples per view, random order, stop after 20 quiet rounds (cap 300). Cultures tl_spatial and ic.
Each election replays a random sample of at most 10 of its strategic changes with that voter
sincere at that turn (same random draws); a change helped (hurt) if she prefers the actual
(replay's) final winner. Same electorates for every rule.
Run from code/:  uv run python ../rules_success/run.py REPS
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "lib"))
from common import run_jobs, run_one
from wnv import trial

OUT = Path(__file__).parent
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
K = 10

def one(job):
    r = run_one(job["st"], job["pair"], job["rep"], replay_k=K)
    return {"job_id": job["job_id"], "rule": job["st"].rule, "culture": job["st"].culture, "rep": job["rep"], **r}

if __name__ == "__main__":
    jobs = [{"job_id": f"{rule}/{c}/{rep}", "st": trial.baseline(rule=rule, culture=c),
             "pair": f"rules/{c}", "rep": rep}
            for rule in ("plurality", "borda", "veto", "copeland") for c in ("tl_spatial", "ic")
            for rep in range(REPS)]
    df = run_jobs(jobs, one, OUT / "trials.csv")
    df["any_helped"] = df.replay_helped > 0
    g = df.groupby(["culture", "rule"])
    s = g.agg(elections=("rep", "size"), converged=("converged", "mean"), rounds=("rounds", "mean"),
              strategic_changes=("n_strategic_events", "mean"), frac_strategic=("frac_strategic", "mean"),
              replayed=("replayed", "sum"), helped=("replay_helped", "sum"), hurt=("replay_hurt", "sum"),
              elections_with_helped_replay=("any_helped", "mean"),
              winner_changed=("winner_changed", "mean"), truthful_regret=("truthful_regret", "mean"),
              final_regret=("final_regret", "mean"), final_is_cw=("final_is_cw", "mean"))
    s["helped_share"] = s.helped / s.replayed
    s["hurt_share"] = s.hurt / s.replayed
    s["est_helpful_changes_per_election"] = s.helped_share * s.strategic_changes
    s.round(4).to_csv(OUT / "summary.csv")
    print(s.round(3).to_string())
