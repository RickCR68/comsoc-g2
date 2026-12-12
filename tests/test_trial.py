"""wnv.trial must reproduce the draft's verified port of Tsang's D code exactly.

``tests/data/tl_repro_reference.json`` was produced by ``CLS-comsoc-draft/tl_repro``
(``tlrepro.model.run_trial``, n = 60) with ``np.random.default_rng(seed)``. That port matches
the paper's Table 1, so equality here carries the replication over to wnv.
"""

import copy
import dataclasses
import json
from pathlib import Path
from typing import get_args

import networkx as nx
import numpy as np
import pytest

from wnv import batch, graphs, metrics, profiles, rules, trial, voter

REF = [  # the D code's index quirks (`prob_d`) are not modelled: same numbers within noise
    d
    for d in json.loads((Path(__file__).parent / "data" / "tl_repro_reference.json").read_text())
    if d["ties"] != "prob_d"
]
# the port's tie formulas as our settings
TIES = {"none": {"weighs_near_ties": False}, "lex": {}, "prob": {"tie_break": "random"}}


def settings(graph, param, **kw):
    """Settings from the reference data's names (graph "ER", generator parameter)."""
    params = {"pr": param} if graph in ("ER", "hER") else {"attach": int(param)}
    return trial.Settings(topology=f"tl_{graph.lower()}", topology_params=params, **kw)


def replay_setup(**kw):
    st = trial.Settings(
        n=30, voter_type="sampled", scenario_count=20, topology_params={"pr": 0.2}, **kw
    )
    return trial.run_trial(st, np.random.default_rng(0), keep=True).extra["setup"]


CULTURE_PARAMS = {"mallows": {"norm_phi": 0.5}}


class TestReplication:
    @pytest.mark.parametrize(
        "d", REF, ids=lambda d: f"{d['graph']}-{d['update'][:3]}-{d['ties']}-{d['seed']}"
    )
    def test_is_identical_to_tl_repro(self, d):
        st = settings(d["graph"], d["param"], update=d["update"], n=60, **TIES[d["ties"]])
        r = trial.run_trial(st, np.random.default_rng(d["seed"]))
        assert round(r.frac_strategic * 60) == d["n_strategic"]
        assert (r.updates, r.rounds, r.converged) == (d["updates"], d["rounds"], d["converged"])
        assert r.poh == pytest.approx(d["poh"]) and r.pos == pytest.approx(d["pos"])
        assert (r.winner_truthful, r.winner_final, r.winner_optimal) == (d["wt"], d["wg"], d["wo"])

    @pytest.mark.parametrize("graph, param", [("ER", 0.1), ("BA", 3)])
    def test_uses_the_paper_graph_as_the_default_weights(self, graph, param):
        """The default weighting puts 1 on every arc, so the reference trials above are weighted
        runs."""
        r = trial.run_trial(settings(graph, param, n=60), np.random.default_rng(0), keep=True)
        assert np.array_equal(r.extra["setup"].W, nx.to_numpy_array(r.extra["graph"]))


class TestRunTrial:
    @pytest.mark.parametrize(
        "weighting, params",
        [("beta", {"mean": 0.3}), ("attention", {"mean": 0.3}), ("homophily", {"strength": 2.0})],
        ids=["beta", "attention", "homophily"],
    )
    def test_runs_every_weighting_scheme_on_the_trial_graph(self, weighting, params):
        st = settings("ER", 0.1, n=60, weighting=weighting, weighting_params=params)
        r = trial.run_trial(st, np.random.default_rng(1), keep=True)
        W, A = r.extra["setup"].W, nx.to_numpy_array(r.extra["graph"])
        assert np.array_equal(W > 0, A > 0) and W.max() <= 1 and W[A > 0].mean() < 1
        row = batch.run_cells([("cell", st)], reps=1)[0]
        assert row["weighting"] == weighting

    @pytest.mark.parametrize("topology", get_args(graphs.Topology))
    def test_runs_every_topology_with_default_parameters(self, topology):
        st = trial.Settings(n=40, topology=topology, mean_out_degree=6)
        assert trial.run_trial(st, np.random.default_rng(0)).rounds >= 1

    @pytest.mark.parametrize("culture", get_args(profiles.Culture))
    def test_runs_every_culture_through_run_cells(self, culture):
        st = trial.Settings(
            n=40,
            culture=culture,
            culture_params=CULTURE_PARAMS.get(culture, {}),
            weighting="homophily",
            weighting_params={},
        )
        row = batch.run_cells([("cell", st)], reps=1)[0]
        assert row["culture"] == culture and 0 <= row["frac_strategic"] <= 1

    def test_gives_ordinal_cultures_borda_utilities(self):
        st = trial.Settings(n=40, culture="mallows", culture_params={"norm_phi": 0.2})
        r = trial.run_trial(st, np.random.default_rng(0), keep=True)
        U = r.extra["setup"].U
        assert np.array_equal(np.sort(U, axis=1), np.tile([0, 1 / 3, 2 / 3, 1], (40, 1)))
        assert np.array_equal(r.extra["setup"].truthful, U.argmax(axis=1))
        assert r.extra["spatial"] is None

    def test_returns_a_result_that_cannot_change(self):
        r = trial.run_trial(trial.Settings(n=30), np.random.default_rng(0))
        with pytest.raises(dataclasses.FrozenInstanceError):
            r.rounds = 0

    def test_needs_the_spatial_culture_for_homophilous_paper_graphs(self):
        st = trial.Settings(n=40, culture="ic", topology="tl_her")
        with pytest.raises(ValueError, match="positions"):
            trial.run_trial(st, np.random.default_rng(0))

    class TestStopping:
        def test_stops_after_the_set_number_of_quiet_rounds(self):
            st = trial.Settings(n=40, quiet_rounds=3, topology_params={"pr": 0.2})
            r = trial.run_trial(st, np.random.default_rng(0))
            assert r.converged and r.updates > 0 and r.last_change == r.rounds - 3

    class TestMeasures:
        @pytest.mark.parametrize("rule", ["plurality", "veto"])
        def test_count_strategic_changes_the_last_change_and_margins(self, rule):
            st = trial.Settings(
                n=40,
                rule=rule,
                voter_type="sampled",
                scenario_count=20,
                topology_params={"pr": 0.2},
            )
            r = trial.run_trial(st, np.random.default_rng(3), keep=True)
            history, truthful = r.extra["history"], r.extra["setup"].truthful
            moved = history[1:] != history[:-1]
            assert r.strategic_changes == (moved & (history[1:] != truthful)).sum() <= r.updates
            # the paper's rule stops after one quiet round
            assert r.last_change == (r.rounds - 1 if r.converged else r.rounds) and r.updates > 0
            classes = rules.ballot_classes(rule, 4)
            for ballots, margin in [(truthful, r.margin_truthful), (history[-1], r.margin_final)]:
                top = np.sort(classes.scores(classes.count(ballots)))
                assert margin == top[-1] - top[-2]

    class TestReplay:
        def test_with_her_sincere_changes_only_what_follows_from_her_ballot(self):
            setup = replay_setup()
            start = np.random.default_rng(5)
            run, _ = trial.play(setup, copy.deepcopy(start))
            t, i = np.argwhere(run.strategic)[0]
            # forced sincere where she was sincere anyway: the same election, draw for draw
            stayed = np.flatnonzero(~run.strategic[t])[0]
            same, _ = trial.play(setup, copy.deepcopy(start), sincere=(int(stayed), int(t) + 1))
            assert np.array_equal(same.history, run.history)
            # forced sincere at her strategic change: everything up to that turn is the same
            replay, _ = trial.play(setup, copy.deepcopy(start), sincere=(int(i), int(t) + 1))
            assert np.array_equal(replay.history[: t + 1], run.history[: t + 1])
            assert replay.history[t + 1, i] == setup.truthful[i] != run.history[t + 1, i]

        def test_counts_the_strategic_changes_that_helped_or_hurt(self):
            st = trial.Settings(
                n=30, voter_type="sampled", scenario_count=20, topology_params={"pr": 0.2}
            )
            off = trial.run_trial(st, np.random.default_rng(1))
            assert off.replays_helped is off.replays_hurt is None
            on = trial.run_trial(dataclasses.replace(st, replay=True), np.random.default_rng(1))
            assert on.winner_final == off.winner_final  # replays do not change the actual election
            assert on.strategic_changes > 0
            assert on.replays_helped + on.replays_hurt <= on.strategic_changes

    class TestOrder:
        def test_random_is_one_permutation_per_run(self):
            st = settings("ER", 0.1, n=30, turn_order="random")
            a, b = (
                trial.turn_order(st, np.random.default_rng(0)),
                trial.turn_order(st, np.random.default_rng(1)),
            )
            assert sorted(a) == list(range(30)) and not np.array_equal(a, b)

        def test_random_changes_the_course_of_a_sequential_election(self):
            index = trial.run_trial(settings("ER", 0.1, n=60), np.random.default_rng(4), keep=True)
            shuffled = trial.run_trial(
                settings("ER", 0.1, n=60, turn_order="random"), np.random.default_rng(4), keep=True
            )
            assert np.array_equal(
                index.extra["setup"].W, shuffled.extra["setup"].W
            )  # same electorate and graph
            assert not np.array_equal(index.extra["history"], shuffled.extra["history"])

    class TestOutcomes:
        def test_match_the_winners(self):
            st = settings("ER", 0.1, n=60)
            r = trial.run_trial(st, np.random.default_rng(4), keep=True)
            expected = metrics.winner_measures(
                r.extra["setup"].U, r.winner_truthful, r.winner_final
            )
            assert r.outcomes == expected
            assert r.outcomes["final_regret"] >= 0
            row = batch.run_cells([("cell", st)], reps=1)[0]
            assert "final_regret" in row and "outcomes" not in row

        def test_with_borda_utilities_leave_the_run_unchanged(self):
            st = settings("ER", 0.1, n=60)
            paper = trial.run_trial(st, np.random.default_rng(5))
            borda = trial.run_trial(
                settings("ER", 0.1, n=60, outcome_utility="borda"), np.random.default_rng(5)
            )
            assert borda.winner_final == paper.winner_final  # the run itself is unchanged
            assert 0 <= borda.outcomes["final_regret"] <= 1

        @pytest.mark.parametrize("kind", ["paper", "borda"])
        def test_all_use_the_chosen_utilities(self, kind):
            st = trial.Settings(
                n=40,
                voter_type="sampled",
                scenario_count=20,
                topology_params={"pr": 0.2},
                outcome_utility=kind,
            )
            r = trial.run_trial(st, np.random.default_rng(0), keep=True)
            sp = r.extra["spatial"]
            paper = -((sp.voters[:, None] - sp.candidates[None, :]) ** 2).astype(float)
            U = {
                "paper": paper,
                "borda": profiles.rank_utilities(profiles.from_utilities(paper)),
            }[kind]
            assert np.array_equal(r.extra["setup"].welfare_U, U)
            assert r.winner_optimal == int(np.argmax(metrics.social_welfare(U)))
            assert r.poh == metrics.price_of_honesty(U, r.winner_truthful, r.winner_final)
            assert r.pos == metrics.price_of_stability(U, r.winner_final)
            assert r.outcomes == metrics.winner_measures(U, r.winner_truthful, r.winner_final)
            assert r.outcomes["final_regret"] > 0  # the utilities matter in this trial

    class TestVoters:
        @pytest.mark.parametrize("rule", get_args(rules.Rule))
        def test_sampled_runs_under_every_rule(self, rule):
            st = trial.Settings(
                n=30,
                rule=rule,
                voter_type="sampled",
                scenario_count=20,
                culture="ic",
                topology_params={"pr": 0.2},
            )
            r = trial.run_trial(st, np.random.default_rng(0), keep=True)
            classes = rules.ballot_classes(rule, 4)
            assert r.extra["history"].max() < classes.size and r.rounds >= 1
            assert r.winner_final == classes.winner(classes.count(r.extra["history"][-1]))

        @pytest.mark.parametrize("rule", ["plurality", "veto"])
        def test_exact_runs_under_rules_with_few_classes(self, rule):
            st = trial.Settings(
                n=30, rule=rule, voter_type="exact", culture="ic", topology_params={"pr": 0.2}
            )
            r = trial.run_trial(st, np.random.default_rng(0))
            assert r.rounds >= 1

        def test_sampled_acts_on_the_electorates_utilities(self):
            st = trial.Settings(
                n=30, voter_type="sampled", scenario_count=10, topology_params={"pr": 0.2}
            )
            r = trial.run_trial(st, np.random.default_rng(0), keep=True)
            assert np.array_equal(r.extra["setup"].U, r.extra["spatial"].utilities())

        @pytest.mark.parametrize("resample", ["per_turn", "per_information"])
        def test_sampled_runs_with_either_resample(self, resample):
            st = trial.Settings(
                n=30,
                rule="borda",
                voter_type="sampled",
                scenario_count=20,
                resample=resample,
                culture="ic",
                topology_params={"pr": 0.2},
            )
            assert trial.run_trial(st, np.random.default_rng(0)).rounds >= 1

        @pytest.mark.parametrize("voter_type", ["tl", "sampled"])
        def test_a_threshold_of_her_whole_range_keeps_everyone_truthful(self, voter_type):
            st = trial.Settings(
                n=40,
                voter_type=voter_type,
                scenario_count=20,
                switch_threshold=1.0,
                topology_params={"pr": 0.2},
            )
            r = trial.run_trial(st, np.random.default_rng(0))
            assert (r.frac_strategic, r.updates) == (0.0, 0)


class TestPlay:
    @pytest.mark.parametrize("seed", range(10))
    def test_breaks_ties_with_draws_that_the_voter_and_turn_order_do_not_change(self, seed):
        # small impartial-culture electorates often tie for first already in the truthful profile
        st = trial.Settings(n=6, culture="ic", tie_break="random", topology_params={"pr": 0.5})
        setup = trial.run_trial(
            dataclasses.replace(st, max_rounds=3), np.random.default_rng(seed), keep=True
        ).extra["setup"]
        winners = {
            trial.play(
                dataclasses.replace(
                    setup, st=dataclasses.replace(setup.st, voter_type=v, turn_order=o)
                ),
                np.random.default_rng(seed),
            )[1].winner_truthful
            for v in ("tl", "sampled")
            for o in ("index", "random")
        }
        assert len(winners) == 1


class TestElectorate:
    def test_of_the_spatial_culture_is_the_papers_voters_with_their_positions(self):
        U, spatial = trial.electorate(trial.Settings(n=40), np.random.default_rng(3))
        paper = profiles.tl_spatial(40, 4, np.random.default_rng(3))
        assert np.array_equal(U, paper.utilities())
        assert np.array_equal(spatial.voters, paper.voters)

    def test_of_an_ordinal_culture_has_normalised_borda_utilities_and_no_positions(self):
        st = trial.Settings(n=40, culture="mallows", culture_params={"norm_phi": 0.2})
        U, spatial = trial.electorate(st, np.random.default_rng(3))
        rankings = profiles.make_profile("mallows", 40, 4, np.random.default_rng(3), norm_phi=0.2)
        assert np.array_equal(U, profiles.rank_utilities(rankings))
        assert spatial is None

    def test_utility_exponent_changes_the_utilities_but_not_the_rankings(self):
        st = trial.Settings(n=40, culture="mallows", culture_params={"norm_phi": 0.2})
        plain, _ = trial.electorate(st, np.random.default_rng(3))
        bent, _ = trial.electorate(
            dataclasses.replace(st, utility_exponent=2.0), np.random.default_rng(3)
        )
        assert not np.array_equal(bent, plain)
        assert np.array_equal(profiles.from_utilities(bent), profiles.from_utilities(plain))


class TestVoteFunction:
    def setup_of(self, **kw):
        st = trial.Settings(n=30, topology_params={"pr": 0.2}, **kw)
        return trial.run_trial(st, np.random.default_rng(0), keep=True).extra["setup"]

    def voter_settings(self, st):
        return voter.VoterSettings(
            st.n, st.counts_own_ballot, st.poll_smoothing, st.switch_threshold, st.tie_break
        )

    def test_gives_each_tl_voter_her_own_utilities_and_truthful_ballot(self):
        setup = self.setup_of()
        st = setup.st
        vote = trial.vote_function(setup, np.random.default_rng(1))
        seen = np.where(np.arange(st.n) % 3 == 0, -1, np.arange(st.n) % st.m)
        for i in range(st.n):
            assert vote(i, seen, 0) == voter.tl_vote(
                seen,
                0,
                setup.U[i],
                int(setup.truthful[i]),
                voter_settings=self.voter_settings(st),
                weighs_near_ties=st.weighs_near_ties,
            )

    def test_gives_each_of_our_voters_her_own_utilities_and_swaps(self):
        setup = self.setup_of(voter_type="exact", rule="veto")
        st, classes = setup.st, setup.classes
        vote = trial.vote_function(setup, np.random.default_rng(1))
        swaps = classes.swaps(profiles.from_utilities(setup.U))
        seen = np.where(np.arange(st.n) % 3 == 0, -1, np.arange(st.n) % st.m)
        for i in range(st.n):
            assert vote(i, seen, 0) == voter.best_response(
                seen,
                0,
                setup.U[i],
                classes,
                voter_settings=self.voter_settings(st),
                scenarios=voter.exact,
                memo={},
                cost=swaps[i],
            )
