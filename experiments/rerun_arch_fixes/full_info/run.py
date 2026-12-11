"""Full-information iterative voting (Meir et al. 2010 setting) on architecture-fixes.

Complete graph, every observation weight 1 (each voter sees every ballot every turn), the exact
best-response voter (nobody unseen: a deterministic best reply to the actual profile), lex
tie-breaking, truthful start, sequential updates, stop at the first quiet round, cap 200 rounds.
Design: rule x culture {ic, tl_spatial} x m {3,4,5} x n {25,169} x order {index, random}.
Run from experiments/rerun_arch_fixes/code:  uv run python ../full_info/run.py REPS
"""
import sys
from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "lib"))
from common import run_jobs, run_one
from wnv import rules, trial

OUT = Path(__file__).parent
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
BASE = trial.Settings(voter="exact", stopping="paper", quiet_rounds=1, max_rounds=200,
                      outcome_utility="borda")


def complete(st, rng):
    return nx.complete_graph(st.n).to_directed()


def one(job):
    st = job["st"]
    r = run_one(st, job["pair"], job["rep"], make_graph=complete, keep_history=True)
    H = r.pop("_history"); r.pop("_W")
    classes = rules.ballot_classes(st.rule, st.m)
    winners = [classes.winner(np.bincount(b, minlength=classes.size), None) for b in H]
    seen, cycle_len = {}, 0
    for k, b in enumerate(H):
        key = b.tobytes()
        if key in seen and not r["converged"]:
            cycle_len = k - seen[key]
        seen[key] = k
    changes = [(H[k + 1] != H[k]).sum() for k in range(len(H) - 1)]
    return {"job_id": job["job_id"], "rule": st.rule, "culture": st.culture, "m": st.m, "n": st.n,
            "order": st.order, "rep": job["rep"], "converged": r["converged"], "cycle_len": cycle_len,
            "rounds_with_moves": int(sum(c > 0 for c in changes)), "rounds": r["rounds"],
            "moves": r["updates"], "frac_strategic": r["frac_strategic"],
            "winner_changed": r["winner_changed"],
            "winner_switches": int(sum(winners[k + 1] != winners[k] for k in range(len(winners) - 1))),
            "cw_exists": r["cw_exists"], "truthful_is_cw": r["truthful_is_cw"], "final_is_cw": r["final_is_cw"],
            "truthful_regret": r["truthful_regret"], "final_regret": r["final_regret"],
            "seconds": r["seconds"]}


if __name__ == "__main__":
    jobs = []
    for rule in ("plurality", "borda", "veto", "copeland"):
        for culture in ("ic", "tl_spatial"):
            for m in (3, 4, 5):
                for n in (25, 169):
                    for order in ("index", "random"):
                        st = replace(BASE, rule=rule, culture=culture, m=m, n=n, order=order)
                        for rep in range(REPS):
                            jobs.append({"job_id": f"{rule}/{culture}/m{m}/n{n}/{order}/{rep}", "st": st,
                                         # same electorate for every rule and order
                                         "pair": f"fullinfo/{culture}/m{m}/n{n}", "rep": rep})
    df = run_jobs(jobs, one, OUT / "trials.csv")
    g = df.groupby("rule")
    summ = g.agg(trials=("converged", "size"), converged=("converged", "mean"), rounds=("rounds", "mean"),
                 rounds_max_converged=("rounds", lambda s: s[df.loc[s.index, "converged"]].max()),
                 moves=("moves", "mean"), strategic=("frac_strategic", "mean"),
                 winner_changed=("winner_changed", "mean"), winner_switches=("winner_switches", "mean"),
                 cycles=("cycle_len", lambda s: (s > 0).mean()),
                 truthful_cw=("truthful_is_cw", "mean"), final_cw=("final_is_cw", "mean"),
                 truthful_regret=("truthful_regret", "mean"), final_regret=("final_regret", "mean"))
    summ.round(3).to_csv(OUT / "summary_by_rule.csv")
    df.groupby(["rule", "culture", "m", "n", "order"])[["converged", "rounds", "winner_changed", "final_is_cw"]] \
      .mean().round(3).to_csv(OUT / "summary_by_cell.csv")
    print(summ.round(3).to_string())
