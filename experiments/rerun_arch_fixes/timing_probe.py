import time, numpy as np
from dataclasses import replace
from wnv import trial, graphs
def t(label, st, k=3):
    s=time.perf_counter()
    for i in range(k): r=trial.run_trial(st, np.random.default_rng(i))
    print(f"{label}: {(time.perf_counter()-s)/k:.2f}s/trial rounds={r.rounds} conv={r.converged} helped={r.replays_helped} hurt={r.replays_hurt} sc={r.strategic_changes}", flush=True)
t("TL ER d8", trial.Settings(topology="tl_er", degree=8, graph_params=graphs.PAPER_PARAMS["tl_er"][8]))
t("TL BA d28 sim", trial.Settings(topology="tl_ba", degree=28, graph_params=graphs.PAPER_PARAMS["tl_ba"][28], update="simultaneous"))
for rule in ["plurality","borda","veto","copeland"]:
    t(f"baseline {rule}", trial.baseline(rule=rule), 2)
for rule in ["plurality","borda","veto","copeland"]:
    t(f"baseline {rule} replay", trial.baseline(rule=rule, replay=True), 1)
