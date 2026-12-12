"""Partial information, with and without a public winner announcement, on architecture-fixes.

Port of experiments/winner_announcement (9 Dec, on main) to the current model, run on our
baseline (trial.baseline: 100 voters, WS graph with 600 links, weights 0.5, sampled voter reusing
its samples per view, random order, stop after 20 quiet rounds, cap 300), four rules, cultures
tl_spatial and ic.

- partial: the baseline, unchanged (trial.play with the package's voter).
- announce: before every round all voters learn the winner of the current full profile (lex
  ties). A voter keeps only the sampled splits of the unseen ballots under which the announced
  candidate wins (her seen ballots + split + her current ballot) and best-responds to those; if
  no sample agrees she ignores the announcement for that vote. Otherwise the voter is the
  package's best response (same poll, smoothing, samples, rounding, memo per view + announcement).

Both conditions of a pair share the seed: same electorate, graph, weights, turn order and
observation draws. Implemented by swapping trial._vote_function for the announce condition;
src/wnv is not changed.
Run from code/:  uv run python ../winner_announcement/run.py REPS
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "lib"))
from common import run_jobs, run_one
from wnv import trial, voter
from wnv.voter import poll, sampled, win_shares, choose, ROUNDING

OUT = Path(__file__).parent
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
STATS = {"used": 0, "fallback": 0}
_ORIGINAL = trial._vote_function


def announce_vote_function(setup, rng):
    st, U, classes, n = setup.st, setup.U, setup.classes, setup.st.n
    assert st.voter == "sampled" and st.update == "sequential"
    srng = rng.spawn(1)[0]  # same child stream as the package's sampled voter
    memo = {} if st.resample == "per_information" else None
    cur = setup.truthful.copy()
    state = {"calls": 0, "announced": None}
    B, m = classes.size, st.m

    def outcome(observed, p, own, announced):
        split, w = sampled(n - 1 - int(observed.sum()), p, samples=st.samples, rng=srng)
        now = observed + split
        now[:, own] += 1
        ok = win_shares(classes.scores(now), st.tie_break)[:, announced] > 0
        if ok.any():
            split, w = split[ok], np.full(ok.sum(), 1 / ok.sum())
            STATS["used"] += 1
        else:
            STATS["fallback"] += 1
        shares = win_shares(classes.scores_with_one_more(observed + split), st.tie_break)
        return np.asarray(np.tensordot(w, shares, axes=1), dtype=float)

    def vote(i, seen, own):
        if state["calls"] % n == 0:  # a new round: announce the current winner
            state["announced"] = classes.winner(np.bincount(cur, minlength=B))
        state["calls"] += 1
        a = state["announced"]
        counts = poll(seen, own, B, st.include_self)
        observed = poll(seen, own, B, include_self=False)
        kappa = st.smoothing * m
        p = (counts + kappa / B) / (counts.sum() + kappa)
        if memo is None:
            Q = outcome(observed, p, own, a)
        else:
            key = (observed.tobytes(), p.tobytes(), own, a)
            if key not in memo:
                memo[key] = outcome(observed, p, own, a)
            Q = memo[key]
        span = np.ptp(U[i])
        b = choose(Q @ U[i], own, st.switch_threshold * span, atol=ROUNDING * span)
        cur[i] = b
        return b

    return vote


def one(job):
    st, cond = job["st"], job["condition"]
    STATS.update(used=0, fallback=0)
    trial._vote_function = announce_vote_function if cond == "announce" else _ORIGINAL
    try:
        r = run_one(st, job["pair"], job["rep"], keep_history=True)
    finally:
        trial._vote_function = _ORIGINAL
    H = r.pop("_history"); r.pop("_W")
    from wnv import rules
    classes = rules.ballot_classes(st.rule, st.m)
    winners = [classes.winner(np.bincount(b, minlength=classes.size)) for b in H]
    r["winner_switches"] = int(sum(winners[k + 1] != winners[k] for k in range(len(winners) - 1)))
    r["final_is_optimal"] = r["winner_final"] == r["winner_optimal"]
    r["truthful_is_optimal"] = r["winner_truthful"] == r["winner_optimal"]
    tot = STATS["used"] + STATS["fallback"]
    r["announce_used_share"] = STATS["used"] / tot if tot else float("nan")
    return {"job_id": job["job_id"], "rule": st.rule, "culture": st.culture, "condition": cond,
            "rep": job["rep"], **r}


if __name__ == "__main__":
    import pandas as pd
    jobs = [{"job_id": f"{c}/{rule}/{cond}/{rep}", "st": trial.baseline(rule=rule, culture=c),
             "condition": cond, "pair": f"announce/{c}", "rep": rep}
            for c in ("tl_spatial", "ic") for rule in ("plurality", "borda", "veto", "copeland")
            for cond in ("partial", "announce") for rep in range(REPS)]
    df = run_jobs(jobs, one, OUT / "trials.csv")
    cols = ["frac_strategic", "updates", "rounds", "converged", "winner_changed", "winner_switches",
            "final_is_optimal", "final_is_cw", "final_regret", "share_better", "share_worse"]
    s = df.groupby(["culture", "rule", "condition"])[cols + ["announce_used_share"]].mean()
    s.round(4).to_csv(OUT / "summary.csv")
    rows = []
    for c in cols:
        w = df.pivot_table(index=["culture", "rule", "rep"], columns="condition", values=c).astype(float)
        for k, v in (w["announce"] - w["partial"]).groupby(level=[0, 1]):
            rows.append({"culture": k[0], "rule": k[1], "metric": c,
                         "partial": w["partial"].xs(k, level=[0, 1]).mean(),
                         "announce": w["announce"].xs(k, level=[0, 1]).mean(),
                         "diff": v.mean(), "ci95": 1.96 * v.std(ddof=1) / len(v) ** 0.5, "n": len(v)})
    pd.DataFrame(rows).round(4).to_csv(OUT / "paired_differences.csv", index=False)
    print(s.round(3).to_string())
