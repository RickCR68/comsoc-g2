"""wnv.tsang must reproduce the draft's verified port of Tsang's D code exactly.

``tests/data/tl_repro_reference.json`` was produced by ``CLS-comsoc-draft/tl_repro``
(``tlrepro.model.run_trial``, n = 60) with ``np.random.default_rng(seed)``. That port matches
the paper's Table 1, so equality here carries the replication over to wnv.
"""

import copy
import dataclasses
import itertools
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from scipy.stats import binom

from wnv import graphs, profiles, rules, ties, tsang, welfare

REF = json.loads((Path(__file__).parent / "data" / "tl_repro_reference.json").read_text())


def settings(graph, param, **kw):
    """Settings from the reference data's names (graph "ER", generator parameter)."""
    params = {"pr": param} if graph in ("ER", "hER") else {"attach": int(param)}
    return tsang.Settings(topology=f"tl_{graph.lower()}", graph_params=params, **kw)


@pytest.mark.parametrize(
    "d", REF, ids=lambda d: f"{d['graph']}-{d['update'][:3]}-{d['ties']}-{d['seed']}"
)
def test_identical_to_tl_repro(d):
    st = settings(d["graph"], d["param"], update=d["update"], ties=d["ties"], n=60)
    r = tsang.run_trial(st, np.random.default_rng(d["seed"]))
    assert round(r.frac_strategic * 60) == d["n_strategic"]
    assert (r.updates, r.rounds, r.converged) == (d["updates"], d["rounds"], d["converged"])
    assert r.poh == pytest.approx(d["poh"]) and r.pos == pytest.approx(d["pos"])
    assert (r.winner_truthful, r.winner_final, r.winner_optimal) == (d["wt"], d["wg"], d["wo"])


@pytest.mark.parametrize("rule", ["plurality", "veto"])
def test_strategic_changes_last_change_and_margins(rule):
    st = tsang.Settings(n=40, rule=rule, voter="sampled", samples=20, graph_params={"pr": 0.2})
    r = tsang.run_trial(st, np.random.default_rng(3), keep=True)
    history, truthful = r.extra["history"], r.extra["truthful"]
    moved = history[1:] != history[:-1]
    assert r.strategic_changes == (moved & (history[1:] != truthful)).sum() <= r.updates
    # the paper's rule stops after one quiet round
    assert r.last_change == (r.rounds - 1 if r.converged else r.rounds) and r.updates > 0
    classes = rules.ballot_classes(rule, 4)
    for ballots, margin in [(truthful, r.margin_truthful), (history[-1], r.margin_final)]:
        top = np.sort(classes.scores(np.bincount(ballots, minlength=classes.size)))
        assert margin == top[-1] - top[-2]


def test_the_election_stops_after_the_set_number_of_quiet_rounds():
    st = tsang.Settings(n=40, quiet_rounds=3, graph_params={"pr": 0.2})
    r = tsang.run_trial(st, np.random.default_rng(0))
    assert r.converged and r.updates > 0 and r.last_change == r.rounds - 3


def replay_setup(**kw):
    st = tsang.Settings(n=30, voter="sampled", samples=20, graph_params={"pr": 0.2}, **kw)
    x = tsang.run_trial(st, np.random.default_rng(0), keep=True).extra
    classes = rules.ballot_classes(st.rule, st.m)
    return tsang._Setup(st, x["W"], x["U"], x["truthful"], classes, x["welfare_U"])


def test_a_sincere_replay_changes_only_what_follows_from_her_ballot():
    setup = replay_setup()
    start = np.random.default_rng(5)
    run, _ = tsang._play(setup, copy.deepcopy(start))
    t, i = np.argwhere(run.strategic)[0]
    # forced sincere where she was sincere anyway: the same election, draw for draw
    stayed = np.flatnonzero(~run.strategic[t])[0]
    same, _ = tsang._play(setup, copy.deepcopy(start), sincere=(int(stayed), int(t) + 1))
    assert np.array_equal(same.history, run.history)
    # forced sincere at her strategic change: everything up to that turn is the same
    replay, _ = tsang._play(setup, copy.deepcopy(start), sincere=(int(i), int(t) + 1))
    assert np.array_equal(replay.history[: t + 1], run.history[: t + 1])
    assert replay.history[t + 1, i] == setup.truthful[i] != run.history[t + 1, i]


def test_replays_count_the_strategic_changes_that_helped_or_hurt():
    st = tsang.Settings(n=30, voter="sampled", samples=20, graph_params={"pr": 0.2})
    off = tsang.run_trial(st, np.random.default_rng(1))
    assert off.replays_helped is off.replays_hurt is None
    on = tsang.run_trial(dataclasses.replace(st, replay=True), np.random.default_rng(1))
    assert on.winner_final == off.winner_final  # replays do not change the actual election
    assert on.strategic_changes > 0
    assert on.replays_helped + on.replays_hurt <= on.strategic_changes


def test_tie_probabilities_against_brute_force():
    """Exact tie probabilities vs enumerating all outcomes of N = 6 voters, m = 3."""
    s = np.array([0.5, 0.3, 0.2])
    N, m = 6, 3
    T_bf = np.zeros((m, m))
    for votes in itertools.product(range(m), repeat=N):
        c = np.bincount(votes, minlength=m)
        p = np.prod(s[list(votes)])
        top = np.flatnonzero(c == c.max())
        if len(top) == 2:
            T_bf[top[0], top[1]] += p
            T_bf[top[1], top[0]] += p
    T, _ = ties.tie_matrices(N, s)
    assert np.allclose(T, T_bf)


def test_binomial_cdf_matches_scipy_stats_at_the_edges():
    n = np.arange(0, 40)
    for p in [0.0, 0.3, 1.0]:
        for k in [np.full_like(n, -1), n // 2, n, n + 2]:
            assert np.allclose(ties._binom_cdf(k, n, p), binom.cdf(k, n, p), rtol=0, atol=1e-13)


@pytest.mark.parametrize("graph, param", [("ER", 0.1), ("BA", 3)])
def test_default_weights_are_the_paper_graph(graph, param):
    """The default weighting puts 1 on every arc, so the reference trials above are weighted runs."""
    r = tsang.run_trial(settings(graph, param, n=60), np.random.default_rng(0), keep=True)
    assert np.array_equal(r.extra["W"], nx.to_numpy_array(r.extra["graph"]))


@pytest.mark.parametrize(
    "weighting, params",
    [("beta", {"mean": 0.3}), ("attention", {"budget": 2.0}), ("homophily", {"strength": 2.0})],
)
def test_weighting_schemes_run_on_the_trial_graph(weighting, params):
    st = settings("ER", 0.1, n=60, weighting=weighting, weight_params=params, stopping="adaptive")
    r = tsang.run_trial(st, np.random.default_rng(1), keep=True)
    W, A = r.extra["W"], nx.to_numpy_array(r.extra["graph"])
    assert np.array_equal(W > 0, A > 0) and W.max() <= 1 and W[A > 0].mean() < 1
    row = tsang.run_cells([("cell", st)], reps=1)[0]
    assert row["weighting"] == weighting


def test_adaptive_stopping_waits_for_patience_after_the_last_change():
    st = settings("ER", 0.1, n=60)
    a = tsang.run_trial(st, np.random.default_rng(3), keep=True)
    b = tsang.run_trial(
        settings("ER", 0.1, n=60, stopping="adaptive"), np.random.default_rng(3), keep=True
    )
    ha, hb = a.extra["history"], b.extra["history"]
    assert np.array_equal(ha, hb[: len(ha)])  # same ballots, round by round
    assert (hb[len(ha) - 1 :] == ha[-1]).all()  # then nothing changes while it waits
    assert b.rounds == max(a.rounds - 1 + st.patience, st.burn_in)


def test_adaptive_stopping_does_not_stop_at_first_quiet_round():
    """With weak ties a quiet round is often a false alarm; the adaptive rule must run on."""
    st = settings("ER", 0.07, n=80, stopping="adaptive", weight_params={"p": 0.1})
    rounds = [tsang.run_trial(st, np.random.default_rng(s)).rounds for s in range(3)]
    assert min(rounds) >= st.patience + st.burn_in - 1
    assert max(rounds) > st.max_rounds  # beyond the paper's cap


def test_unknown_stopping_rule_raises():
    with pytest.raises(ValueError, match="stopping"):
        tsang.run_trial(settings("ER", 0.1, n=30, stopping="never"), np.random.default_rng(0))


def test_poll_ties_are_memoised_and_match_direct_computation():
    T, P = ties.poll_ties(59, (3, 1, 0, 2))
    assert ties.poll_ties(59, (3, 1, 0, 2))[0] is T  # second call is a cache hit
    s = np.array([3, 1, 0, 2]) + 1.0
    T0, P0 = ties.tie_matrices(59, s / s.sum())
    assert np.array_equal(T, T0) and np.array_equal(P, P0)


def test_outcome_measures_match_the_winners():
    st = settings("ER", 0.1, n=60)
    r = tsang.run_trial(st, np.random.default_rng(4), keep=True)
    expected = welfare.compare(r.extra["U"], r.winner_truthful, r.winner_final)
    assert r.outcomes == expected
    assert r.outcomes["final_regret"] >= 0
    row = tsang.run_cells([("cell", st)], reps=1)[0]
    assert "final_regret" in row and "outcomes" not in row


def test_borda_outcomes_use_the_same_rankings():
    st = settings("ER", 0.1, n=60)
    paper = tsang.run_trial(st, np.random.default_rng(5))
    borda = tsang.run_trial(
        settings("ER", 0.1, n=60, outcome_utility="borda"), np.random.default_rng(5)
    )
    assert borda.winner_final == paper.winner_final  # the run itself is unchanged
    assert 0 <= borda.outcomes["final_regret"] <= 1
    with pytest.raises(ValueError, match="outcome utility"):
        tsang.run_trial(settings("ER", 0.1, n=30, outcome_utility="x"), np.random.default_rng(0))


@pytest.mark.parametrize("topology", sorted(graphs.TOPOLOGIES))
def test_every_topology_runs_with_default_parameters(topology):
    st = tsang.Settings(n=40, topology=topology, degree=6)
    assert tsang.run_trial(st, np.random.default_rng(0)).rounds >= 1


def test_random_order_is_one_permutation_per_run_and_index_order_is_the_paper():
    st = settings("ER", 0.1, n=30, order="random")
    a, b = (
        tsang._turn_order(st, np.random.default_rng(0)),
        tsang._turn_order(st, np.random.default_rng(1)),
    )
    assert sorted(a) == list(range(30)) and not np.array_equal(a, b)
    rng = np.random.default_rng(2)
    tsang._turn_order(st, rng)
    assert rng.random() == np.random.default_rng(2).random()  # the main stream is untouched


def test_random_order_changes_the_course_of_a_sequential_election():
    index = tsang.run_trial(settings("ER", 0.1, n=60), np.random.default_rng(4), keep=True)
    shuffled = tsang.run_trial(
        settings("ER", 0.1, n=60, order="random"), np.random.default_rng(4), keep=True
    )
    assert np.array_equal(index.extra["W"], shuffled.extra["W"])  # same electorate and graph
    assert not np.array_equal(index.extra["history"], shuffled.extra["history"])


CULTURE_PARAMS = {"mallows": {"norm_phi": 0.5}}


@pytest.mark.parametrize("culture", sorted(profiles.CULTURES))
def test_every_culture_runs_through_run_cells(culture):
    st = tsang.Settings(
        n=40,
        culture=culture,
        culture_params=CULTURE_PARAMS.get(culture, {}),
        weighting="homophily",
        weight_params={},
        stopping="adaptive",
    )
    row = tsang.run_cells([("cell", st)], reps=1)[0]
    assert row["culture"] == culture and 0 <= row["frac_strategic"] <= 1


def test_ordinal_cultures_give_borda_utilities_and_truthful_top_choices():
    st = tsang.Settings(n=40, culture="mallows", culture_params={"norm_phi": 0.2})
    r = tsang.run_trial(st, np.random.default_rng(0), keep=True)
    U = r.extra["U"]
    assert np.array_equal(np.sort(U, axis=1), np.tile([0, 1 / 3, 2 / 3, 1], (40, 1)))
    assert np.array_equal(r.extra["truthful"], U.argmax(axis=1))
    assert r.extra["spatial"] is None


def test_homophilous_paper_graphs_need_the_spatial_culture():
    st = tsang.Settings(n=40, culture="ic", topology="tl_her")
    with pytest.raises(ValueError, match="spatial"):
        tsang.run_trial(st, np.random.default_rng(0))


def test_the_tl_voter_needs_plurality():
    with pytest.raises(ValueError, match="plurality"):
        tsang.run_trial(tsang.Settings(n=30, rule="borda"), np.random.default_rng(0))


@pytest.mark.parametrize("rule", sorted(rules.RULES))
def test_the_sampled_voter_runs_under_every_rule(rule):
    st = tsang.Settings(
        n=30, rule=rule, voter="sampled", samples=20, culture="ic", graph_params={"pr": 0.2}
    )
    r = tsang.run_trial(st, np.random.default_rng(0), keep=True)
    classes = rules.ballot_classes(rule, 4)
    assert r.extra["history"].max() < classes.size and r.rounds >= 1
    assert r.winner_final == classes.winner(
        np.bincount(r.extra["history"][-1], minlength=classes.size)
    )


@pytest.mark.parametrize("rule", ["plurality", "veto"])
def test_the_exact_voter_runs_under_rules_with_few_classes(rule):
    st = tsang.Settings(n=30, rule=rule, voter="exact", culture="ic", graph_params={"pr": 0.2})
    r = tsang.run_trial(st, np.random.default_rng(0))
    assert r.rounds >= 1


def test_the_sampled_voter_uses_gamma_utilities():
    st = tsang.Settings(n=30, voter="sampled", samples=10, gamma=2.0, graph_params={"pr": 0.2})
    r = tsang.run_trial(st, np.random.default_rng(0), keep=True)
    sp = r.extra["spatial"]
    assert np.allclose(r.extra["U"], 1 - sp.distances**2)


@pytest.mark.parametrize("kind", ["paper", "borda", "voter"])
def test_every_welfare_measure_uses_the_chosen_utilities(kind):
    st = tsang.Settings(
        n=40, voter="sampled", samples=20, gamma=2.0, graph_params={"pr": 0.2}, outcome_utility=kind
    )
    r = tsang.run_trial(st, np.random.default_rng(0), keep=True)
    sp = r.extra["spatial"]
    paper = -((sp.voters[:, None] - sp.candidates[None, :]) ** 2).astype(float)
    U = {
        "paper": paper,
        "borda": welfare.borda_utilities(profiles.from_utilities(paper)),
        "voter": r.extra["U"],
    }[kind]
    assert np.array_equal(r.extra["welfare_U"], U)
    assert r.winner_optimal == int(np.argmax(welfare.social_welfare(U)))
    assert r.poh == welfare.price_of_honesty(U, r.winner_truthful, r.winner_final)
    assert r.pos == welfare.price_of_stability(U, r.winner_final)
    assert r.outcomes == welfare.compare(U, r.winner_truthful, r.winner_final)
    assert r.outcomes["final_regret"] > 0  # the utilities matter in this trial


@pytest.mark.parametrize("voter", ["tl", "sampled"])
def test_a_threshold_of_her_whole_utility_range_keeps_everyone_truthful(voter):
    st = tsang.Settings(
        n=40, voter=voter, samples=20, switch_threshold=1.0, graph_params={"pr": 0.2}
    )
    r = tsang.run_trial(st, np.random.default_rng(0))
    assert (r.frac_strategic, r.updates) == (0.0, 0)


@pytest.mark.parametrize("resample", ["per_turn", "per_information"])
def test_the_sampled_voter_runs_with_either_resample(resample):
    st = tsang.Settings(
        n=30,
        rule="borda",
        voter="sampled",
        samples=20,
        resample=resample,
        culture="ic",
        graph_params={"pr": 0.2},
    )
    assert tsang.run_trial(st, np.random.default_rng(0)).rounds >= 1
    with pytest.raises(ValueError, match="resample"):
        tsang.run_trial(
            tsang.Settings(n=30, voter="sampled", resample="x"), np.random.default_rng(0)
        )


def test_random_tie_breaking_needs_a_known_name():
    with pytest.raises(ValueError, match="tie_break"):
        tsang.run_trial(tsang.Settings(n=30, tie_break="coin"), np.random.default_rng(0))
