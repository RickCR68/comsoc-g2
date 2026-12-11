"""Shared helpers for the reruns on architecture-fixes (e5a551b).

`run_one` is `trial.run_trial` with two additions the package does not offer:
  - an optional custom observation matrix (`make_W(G, rng, st) -> (W, info)`) or graph;
  - replays of a random sample of at most `replay_k` strategic changes (the package replays all,
    which is thousands of extra elections per trial under Borda and veto).
Seeds come from `pair_label` and the repetition only, so every condition of one experiment
sees the same electorates (paired design).
"""
from __future__ import annotations

import copy, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from wnv import graphs, metrics, profiles, rules, trial, weights


def seed_rng(pair_label: str, rep: int) -> np.random.Generator:
    h = int.from_bytes(hashlib.sha256(pair_label.encode()).digest()[:8], "little")
    return np.random.default_rng(np.random.SeedSequence([h, rep]))


def run_one(st, pair_label, rep, make_graph=None, make_W=None, replay_k=0, keep_history=False):
    rng = seed_rng(pair_label, rep)
    U, spatial = trial._electorate(st, rng)
    by_pos = {} if spatial is None else {"positions": spatial.voters, "span": spatial.span}
    if make_graph is None:
        G = graphs.make_graph(st.topology, st.n, st.degree, rng, **by_pos, **st.graph_params)
    else:
        G = make_graph(st, rng)
    truthful_rankings = profiles.from_utilities(U)
    info = {}
    if make_W is None:
        W = weights.make_weights(st.weighting, G, rng, **st.weight_params)
    else:
        W, info = make_W(G, rng, st)
    mask = info.pop("_mask", None)
    classes = rules.ballot_classes(st.rule, st.m)
    truthful = classes.of(truthful_rankings)
    welfare_U = trial._welfare_utilities(st.outcome_utility, U)
    setup = trial.Setup(st, W, U, truthful, classes, welfare_U)
    start = copy.deepcopy(rng) if replay_k else None
    t0 = time.perf_counter()
    run, m = trial.play(setup, rng)
    row = {**asdict(m), "updates": run.updates, "strategic_changes": run.strategic_changes,
           "rounds": run.rounds, "last_change": run.last_change, "converged": run.converged,
           **metrics.compare(welfare_U, m.winner_truthful, m.winner_final), **info}
    row["winner_changed"] = m.winner_truthful != m.winner_final
    idx = np.argwhere(run.strategic)
    if mask is not None:  # strategic changes by the marked voters (e.g. influencers)
        row["marked_strategic_changes"] = int(run.strategic[:, mask].sum())
        row["marked_final_strategic"] = int((np.asarray(run.ballots)[mask] != truthful[mask]).sum())
    row["n_strategic_events"] = len(idx)
    if replay_k and len(idx):
        pick = np.random.default_rng([rep, 991]).choice(len(idx), min(replay_k, len(idx)), replace=False)
        helped = hurt = 0
        for t, i in idx[pick]:
            _, rp = trial.play(setup, copy.deepcopy(start), sincere=(int(i), int(t) + 1))
            u = U[i]
            helped += int(u[m.winner_final] > u[rp.winner_final])
            hurt += int(u[m.winner_final] < u[rp.winner_final])
        row.update(replayed=len(pick), replay_helped=helped, replay_hurt=hurt)
    else:
        row.update(replayed=0, replay_helped=0, replay_hurt=0)
    if keep_history:
        row["_history"] = run.history
        row["_W"] = W
    row["seconds"] = time.perf_counter() - t0
    return row


def run_jobs(jobs, fn, out_csv, workers=None):
    """jobs: list of dicts (kwargs for fn plus label columns). Resumable: every finished row is
    appended to a .jsonl next to out_csv; out_csv is written from it at the end."""
    out_csv = Path(out_csv)
    log = out_csv.with_suffix(".jsonl")
    done = set()
    if log.exists():
        done = {json.loads(l)["job_id"] for l in log.read_text().splitlines() if l.strip()}
    todo = [j for j in jobs if j["job_id"] not in done]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time(); n = 0
    print(f"{len(todo)} jobs to run ({len(done)} already done), {workers} workers", flush=True)
    if todo:
        with ProcessPoolExecutor(workers) as pool:
            futs = [pool.submit(fn, j) for j in todo]
            for f in as_completed(futs):
                row = f.result()
                with log.open("a") as fh:
                    fh.write(json.dumps(row, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
                n += 1
                if n % 50 == 0 or n == len(todo):
                    el = time.time() - t0
                    print(f"{n}/{len(todo)} done, {el/60:.1f} min, ~{el/n*(len(todo)-n)/60:.1f} min left", flush=True)
    df = pd.read_json(log, lines=True)
    df.to_csv(out_csv, index=False)
    df = pd.read_csv(out_csv)  # same types as a fresh read
    return df
