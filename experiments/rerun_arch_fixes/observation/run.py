"""Asymmetric observation probabilities (report 3.1) and broadcast vs listen (report 3.2).

Both on our baseline voter (trial.baseline, plurality; cultures tl_spatial and ic), with a custom
observation matrix W (W[i, j] = chance i sees j's ballot in a round):
  - asym: the baseline WS graph; voters get a random visibility rank; on each link the less
    visible voter sees the more visible one with probability p_up, the reverse with p_down.
    Cells (p_up, p_down): (0.5,0.5), (0.8,0.2), (0.2,0.8), (1,0), (0,1). Same expected 300
    observations per round in every cell.
  - shapes: 8 random influencers among 100 voters. The 92 others have 230 reciprocal links (a ring
    plus random links). Broadcast: each influencer is observed by 17 or 18 ordinary voters and
    observes nobody. Listen: those 140 arcs reversed. 600 arcs, every weight 0.5.
Each election replays a random sample of at most 10 strategic changes (plurality is cheap).
Run from code/:  uv run python ../observation/run.py REPS
"""
import sys
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parents[1] / "lib"))
from common import run_jobs, run_one
from wnv import trial

OUT = Path(__file__).parent
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
K = 10
ASYM = [(0.5, 0.5), (0.8, 0.2), (0.2, 0.8), (1.0, 0.0), (0.0, 1.0)]


def asym_W(p_up, p_down):
    def make(G, rng, st):
        vis = rng.spawn(1)[0].permutation(st.n)  # visibility rank, own stream
        W = np.zeros((st.n, st.n))
        for i, j in G.edges():
            W[i, j] = p_up if vis[i] < vis[j] else p_down
        return W, {}
    return make


def influencer_graph(listen):
    def make(st, rng):
        r = rng.spawn(1)[0]  # same graph for broadcast and listen of one seed
        n, k = st.n, 8
        perm = r.permutation(n)
        infl, ordinary = perm[:k], perm[k:]
        H = nx.Graph()
        H.add_nodes_from(range(n))
        for a in range(len(ordinary)):  # ring
            H.add_edge(ordinary[a], ordinary[(a + 1) % len(ordinary)])
        while H.number_of_edges() < 230:
            a, b = r.choice(ordinary, 2, replace=False)
            H.add_edge(a, b)
        D = H.to_directed()
        sizes = [18] * 4 + [17] * 4
        for v, s in zip(infl, sizes):
            for o in r.choice(ordinary, s, replace=False):
                D.add_edge(v, o) if listen else D.add_edge(o, v)  # arc i->j: i observes j
        D.graph["influencers"] = infl
        return D
    return make


def shape_W(G, rng, st):
    W = np.zeros((st.n, st.n))
    for i, j in G.edges():
        W[i, j] = 0.5
    mask = np.zeros(st.n, bool)
    mask[G.graph["influencers"]] = True
    return W, {"_mask": mask}


def one(job):
    st = job["st"]
    if job["study"] == "asym":
        r = run_one(st, job["pair"], job["rep"], make_W=asym_W(*job["cell"]), replay_k=K)
        cell = f"{job['cell'][0]}/{job['cell'][1]}"
    else:
        r = run_one(st, job["pair"], job["rep"], make_graph=influencer_graph(job["cell"] == "listen"),
                    make_W=shape_W, replay_k=K)
        cell = job["cell"]
    return {"job_id": job["job_id"], "study": job["study"], "cell": cell, "culture": st.culture,
            "rep": job["rep"], **r}


if __name__ == "__main__":
    jobs = []
    for c in ("tl_spatial", "ic"):
        st = trial.baseline(culture=c)
        for rep in range(REPS):
            for cell in ASYM:
                jobs.append({"job_id": f"asym/{c}/{cell}/{rep}", "study": "asym", "cell": cell,
                             "st": st, "pair": f"asym/{c}", "rep": rep})
            for cell in ("broadcast", "listen"):
                jobs.append({"job_id": f"shape/{c}/{cell}/{rep}", "study": "shape", "cell": cell,
                             "st": st, "pair": f"shape/{c}", "rep": rep})
    df = run_jobs(jobs, one, OUT / "trials.csv")
    df["any_helped"] = df.replay_helped > 0
    agg = dict(elections=("rep", "size"), converged=("converged", "mean"), last_change=("last_change", "mean"),
               frac_strategic=("frac_strategic", "mean"), strategic_changes=("n_strategic_events", "mean"),
               replayed=("replayed", "sum"), helped=("replay_helped", "sum"), hurt=("replay_hurt", "sum"),
               elections_with_helped_replay=("any_helped", "mean"), winner_changed=("winner_changed", "mean"),
               final_regret=("final_regret", "mean"))
    if "marked_strategic_changes" in df:
        agg["influencer_strategic_changes"] = ("marked_strategic_changes", "mean")
    s = df.groupby(["study", "culture", "cell"]).agg(**agg)
    s["helped_share"] = s.helped / s.replayed
    s.round(4).to_csv(OUT / "summary.csv")
    # paired differences vs reference cell
    rows = []
    for (study, ref, others) in (("asym", "0.5/0.5", ["0.8/0.2", "0.2/0.8", "1.0/0.0", "0.0/1.0"]),
                                 ("shape", "listen", ["broadcast"])):
        d = df[df.study == study]
        for met in ("last_change", "frac_strategic", "winner_changed", "any_helped", "final_regret",
                    "n_strategic_events") + (("marked_strategic_changes",) if study == "shape" else ()):
            w = d.pivot_table(index=["culture", "rep"], columns="cell", values=met, aggfunc="first").astype(float)
            for o in others:
                for cul, v in (w[o] - w[ref]).groupby(level=0):
                    rows.append({"study": study, "culture": cul, "contrast": f"{o} - {ref}", "metric": met,
                                 "diff": v.mean(), "ci95": 1.96 * v.std(ddof=1) / len(v) ** 0.5})
    pd.DataFrame(rows).round(4).to_csv(OUT / "paired_differences.csv", index=False)
    print(s.round(3).to_string())
