"""wnv.trial must reproduce the draft's verified port of Tsang's D code exactly.

``tests/data/tl_repro_reference.json`` was produced by ``CLS-comsoc-draft/tl_repro``
(``tlrepro.model.run_trial``, n = 60) with ``np.random.default_rng(seed)``. That port matches
the paper's Table 1, so equality here carries the replication over to wnv.
"""

import dataclasses
import json
from pathlib import Path
from typing import get_args

import networkx as nx
import numpy as np
import pytest

from wnv import election, graphs, metrics, profiles, rules, trial

REF = [  # the D code's index quirks (`prob_d`) are not modelled: same numbers within noise
    d
    for d in json.loads((Path(__file__).parent / "data" / "tl_repro_reference.json").read_text())
    if d["ties"] != "prob_d"
]
# the port's tie formulas as our settings
TIES = {"none": {"near_ties": False}, "lex": {}, "prob": {"tie_break": "random"}}


def settings(graph, param, **kw):
    """Settings from the reference data's names (graph "ER", generator parameter)."""
    params = {"pr": param} if graph in ("ER", "hER") else {"attach": int(param)}
    return trial.Settings(topology=f"tl_{graph.lower()}", graph_params=params, **kw)


def run(st, seed=0):
    return trial.run_trial(st, np.random.default_rng(seed), keep=True)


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
        # the default weighting puts 1 on every arc, so the trials above are weighted runs
        r = run(settings(graph, param, n=60))
        assert np.array_equal(r.extra["W"], nx.to_numpy_array(r.extra["graph"]))


class TestRunTrial:
    def test_weights_the_trial_graph_with_the_chosen_scheme(self):
        st = settings("ER", 0.1, n=60, weighting="beta", weight_params={"mean": 0.3})
        r = run(dataclasses.replace(st, stopping="adaptive"), seed=1)
        W, A = r.extra["W"], nx.to_numpy_array(r.extra["graph"])
        assert np.array_equal(W > 0, A > 0) and W[A > 0].mean() < 1

    @pytest.mark.parametrize("topology", get_args(graphs.Topology))
    def test_runs_every_topology_with_default_parameters(self, topology):
        assert run(trial.Settings(n=40, topology=topology, degree=6)).rounds >= 1

    @pytest.mark.parametrize("culture", get_args(profiles.Culture))
    def test_runs_every_culture(self, culture):
        st = trial.Settings(
            n=40,
            culture=culture,
            culture_params=CULTURE_PARAMS.get(culture, {}),
            stopping="adaptive",
        )
        assert 0 <= run(st).frac_strategic <= 1

    def test_returns_a_result_that_cannot_change(self):
        r = run(trial.Settings(n=30, graph_params={"pr": 0.2}))
        with pytest.raises(dataclasses.FrozenInstanceError):
            r.winner_final = 0

    def test_needs_the_spatial_culture_for_homophilous_paper_graphs(self):
        with pytest.raises(ValueError, match="positions"):
            run(trial.Settings(n=40, culture="ic", topology="tl_her"))

    class TestWithAnOrdinalCulture:
        @pytest.fixture(scope="class")
        @classmethod
        def r(cls):
            return run(trial.Settings(n=40, culture="mallows", culture_params={"norm_phi": 0.2}))

        def test_acts_on_borda_utilities(self, r):
            assert np.array_equal(
                np.sort(r.extra["U"], axis=1), np.tile([0, 1 / 3, 2 / 3, 1], (40, 1))
            )

        def test_gamma_changes_the_utilities_but_not_the_rankings(self, r):
            st = trial.Settings(n=40, culture="mallows", culture_params={"norm_phi": 0.2})
            bent = run(dataclasses.replace(st, gamma=2.0))
            assert not np.array_equal(bent.extra["U"], r.extra["U"])
            assert np.array_equal(
                profiles.from_utilities(bent.extra["U"]), profiles.from_utilities(r.extra["U"])
            )

        def test_starts_with_each_voters_top_choice(self, r):
            assert np.array_equal(r.extra["truthful"], r.extra["U"].argmax(axis=1))

        def test_has_no_positions(self, r):
            assert r.extra["spatial"] is None

    class TestStopping:
        class TestAdaptive:
            @pytest.fixture(scope="class")
            @classmethod
            def runs(cls):
                return run(settings("ER", 0.1, n=60), 3), run(
                    settings("ER", 0.1, n=60, stopping="adaptive"), 3
                )

            def test_plays_the_same_election_as_the_paper_rule(self, runs):
                paper, adaptive = runs
                ha, hb = paper.extra["history"], adaptive.extra["history"]
                assert np.array_equal(ha, hb[: len(ha)])
                assert (hb[len(ha) - 1 :] == ha[-1]).all()

            def test_stops_patience_rounds_after_the_last_change(self, runs):
                paper, adaptive = runs
                rule = election.Adaptive()
                assert adaptive.rounds == max(paper.rounds - 1 + rule.patience, rule.burn_in)

            def test_runs_past_a_first_quiet_round_under_weak_ties(self):
                st = settings("ER", 0.07, n=80, stopping="adaptive", weight_params={"p": 0.1})
                rounds = [run(st, s).rounds for s in range(3)]
                rule = election.Adaptive()
                assert min(rounds) >= rule.patience + rule.burn_in - 1
                assert max(rounds) > st.max_rounds  # beyond the paper's cap

        def test_paper_stops_after_the_set_number_of_quiet_rounds(self):
            r = run(trial.Settings(n=40, quiet_rounds=3, graph_params={"pr": 0.2}))
            assert r.converged and r.updates > 0 and r.last_change == r.rounds - 3

    class TestMeasures:
        @pytest.fixture(scope="class", params=["plurality", "veto"])
        @classmethod
        def r(cls, request):
            st = trial.Settings(
                n=40, rule=request.param, voter="sampled", samples=20, graph_params={"pr": 0.2}
            )
            return request.param, run(st, 3)

        def test_count_strategic_changes_as_changes_away_from_the_truthful_ballot(self, r):
            _, r = r
            history, truthful = r.extra["history"], r.extra["truthful"]
            moved = history[1:] != history[:-1]
            assert r.strategic_changes == (moved & (history[1:] != truthful)).sum() <= r.updates

        def test_record_the_last_round_with_a_change(self, r):
            _, r = r
            # the paper's rule stops after one quiet round
            assert r.last_change == (r.rounds - 1 if r.converged else r.rounds) and r.updates > 0

        def test_give_the_winners_lead_on_the_truthful_and_final_ballots(self, r):
            rule, r = r
            classes = rules.ballot_classes(rule, 4)
            ballots = [r.extra["truthful"], r.extra["history"][-1]]
            for b, margin in zip(ballots, [r.margin_truthful, r.margin_final], strict=True):
                top = np.sort(classes.scores(np.bincount(b, minlength=classes.size)))
                assert margin == top[-1] - top[-2]

    class TestReplay:
        @pytest.fixture(scope="class")
        @classmethod
        def setup(cls):
            st = trial.Settings(n=30, voter="sampled", samples=20, graph_params={"pr": 0.2})
            x = run(st).extra
            classes = rules.ballot_classes(st.rule, st.m)
            return trial.Setup(st, x["W"], x["U"], x["truthful"], classes, x["welfare_U"])

        @pytest.fixture(scope="class")
        @classmethod
        def actual(cls, setup):
            election_, _ = trial.play(setup, np.random.default_rng(5))
            return election_

        def replay(self, setup, who, turn):
            election_, _ = trial.play(setup, np.random.default_rng(5), sincere=(who, turn))
            return election_

        def test_of_a_sincere_turn_is_the_same_election(self, setup, actual):
            t = int(np.argwhere(actual.strategic)[0][0])
            stayed = int(np.flatnonzero(~actual.strategic[t])[0])
            assert np.array_equal(self.replay(setup, stayed, t + 1).history, actual.history)

        def test_of_a_strategic_change_keeps_everything_before_it(self, setup, actual):
            t, i = (int(x) for x in np.argwhere(actual.strategic)[0])
            replay = self.replay(setup, i, t + 1)
            assert np.array_equal(replay.history[: t + 1], actual.history[: t + 1])

        def test_of_a_strategic_change_casts_her_truthful_ballot_instead(self, setup, actual):
            t, i = (int(x) for x in np.argwhere(actual.strategic)[0])
            replay = self.replay(setup, i, t + 1)
            assert replay.history[t + 1, i] == setup.truthful[i] != actual.history[t + 1, i]

        class TestCounts:
            @pytest.fixture(scope="class")
            @classmethod
            def trials(cls):
                st = trial.Settings(n=30, voter="sampled", samples=20, graph_params={"pr": 0.2})
                off = trial.run_trial(st, np.random.default_rng(1))
                on = trial.run_trial(dataclasses.replace(st, replay=True), np.random.default_rng(1))
                return off, on

            def test_are_off_by_default(self, trials):
                off, _ = trials
                assert off.replays_helped is off.replays_hurt is None

            def test_leave_the_actual_election_unchanged(self, trials):
                off, on = trials
                assert on.winner_final == off.winner_final

            def test_count_at_most_one_outcome_per_strategic_change(self, trials):
                _, on = trials
                assert on.strategic_changes > 0
                assert on.replays_helped + on.replays_hurt <= on.strategic_changes

    class TestOrder:
        def test_random_is_a_permutation_that_differs_per_run(self):
            st = settings("ER", 0.1, n=30, order="random")
            a = trial.turn_order(st, np.random.default_rng(0))
            b = trial.turn_order(st, np.random.default_rng(1))
            assert sorted(a) == list(range(30)) and not np.array_equal(a, b)

        def test_random_leaves_the_trials_main_random_stream_untouched(self):
            rng = np.random.default_rng(2)
            trial.turn_order(settings("ER", 0.1, n=30, order="random"), rng)
            assert rng.random() == np.random.default_rng(2).random()

        def test_random_changes_the_course_of_a_sequential_election(self):
            index = run(settings("ER", 0.1, n=60), 4)
            shuffled = run(settings("ER", 0.1, n=60, order="random"), 4)
            assert np.array_equal(index.extra["W"], shuffled.extra["W"])  # same electorate, graph
            assert not np.array_equal(index.extra["history"], shuffled.extra["history"])

    class TestRandomTieBreaking:
        def test_is_reproducible_from_the_seed(self):
            st = trial.Settings(
                n=30, voter="sampled", samples=10, tie_break="random", graph_params={"pr": 0.2}
            )
            a, b = run(st, 1), run(st, 1)
            assert np.array_equal(a.extra["history"], b.extra["history"])
            assert a.winner_final == b.winner_final

    class TestOutcomes:
        def test_with_borda_utilities_leave_the_election_unchanged(self):
            paper = trial.run_trial(settings("ER", 0.1, n=60), np.random.default_rng(5))
            st = settings("ER", 0.1, n=60, outcome_utility="borda")
            assert trial.run_trial(st, np.random.default_rng(5)).winner_final == paper.winner_final

        @pytest.mark.parametrize("kind", ["paper", "borda"])
        def test_all_use_the_chosen_utilities(self, kind):
            st = trial.Settings(
                n=40,
                voter="sampled",
                samples=20,
                graph_params={"pr": 0.2},
                outcome_utility=kind,
            )
            r = run(st)
            paper = r.extra["spatial"].utilities()
            U = (
                paper
                if kind == "paper"
                else profiles.rank_utilities(profiles.from_utilities(paper))
            )
            assert np.array_equal(r.extra["welfare_U"], U)
            assert r.winner_optimal == int(np.argmax(metrics.social_welfare(U)))
            assert r.poh == metrics.price_of_honesty(U, r.winner_truthful, r.winner_final)
            assert r.pos == metrics.price_of_stability(U, r.winner_final)
            assert r.outcomes == metrics.compare(U, r.winner_truthful, r.winner_final)
            assert r.outcomes["final_regret"] > 0  # the utilities matter in this trial

    class TestVoters:
        class TestTl:
            def test_needs_plurality(self):
                with pytest.raises(ValueError, match="plurality"):
                    run(trial.Settings(n=30, rule="borda"))

        class TestSampled:
            @pytest.fixture(scope="class", params=sorted(rules.RULES))
            @classmethod
            def r(cls, request):
                st = trial.Settings(
                    n=30,
                    rule=request.param,
                    voter="sampled",
                    samples=20,
                    culture="ic",
                    graph_params={"pr": 0.2},
                )
                return request.param, run(st)

            def test_votes_with_the_rules_ballot_classes(self, r):
                rule, r = r
                classes = rules.ballot_classes(rule, 4)
                assert r.extra["history"].max() < classes.size

            def test_elects_the_rules_winner_of_the_final_ballots(self, r):
                rule, r = r
                classes = rules.ballot_classes(rule, 4)
                final = np.bincount(r.extra["history"][-1], minlength=classes.size)
                assert r.winner_final == classes.winner(final)

            def test_acts_on_the_electorates_utilities(self):
                st = trial.Settings(n=30, voter="sampled", samples=10, graph_params={"pr": 0.2})
                r = run(st)
                assert np.array_equal(r.extra["U"], r.extra["spatial"].utilities())

        @pytest.mark.parametrize("rule", ["plurality", "veto"])
        def test_exact_runs_under_rules_with_few_classes(self, rule):
            st = trial.Settings(
                n=30, rule=rule, voter="exact", culture="ic", graph_params={"pr": 0.2}
            )
            assert run(st).rounds >= 1

        @pytest.mark.parametrize("voter", ["tl", "sampled"])
        def test_a_threshold_of_her_whole_range_keeps_everyone_truthful(self, voter):
            st = trial.Settings(
                n=40, voter=voter, samples=20, switch_threshold=1.0, graph_params={"pr": 0.2}
            )
            r = run(st)
            assert (r.frac_strategic, r.updates) == (0.0, 0)


class TestSettings:
    def test_accepts_the_paper_defaults(self):
        trial.Settings()

    def test_cannot_change_after_creation(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            trial.Settings().stopping = "paper "

    @pytest.mark.parametrize("gamma", [0.0, -1.0])
    def test_rejects_a_gamma_that_is_not_positive(self, gamma):
        with pytest.raises(ValueError, match="gamma"):
            trial.Settings(gamma=gamma)

    @pytest.mark.parametrize("name", sorted(trial.OPTIONS))
    def test_rejects_an_unknown_value_of_every_option(self, name):
        with pytest.raises(ValueError, match=f"unknown {name}"):
            trial.Settings(**{name: "x"})

    def test_takes_the_rule_and_the_voter_in_either_order(self):
        st = dataclasses.replace(trial.Settings(rule="veto"), voter="sampled")
        assert (st.rule, st.voter) == ("veto", "sampled")


class TestBaseline:
    def test_is_our_main_setup(self):
        st = trial.baseline()
        assert (st.n, st.degree, st.weight_params, st.voter, st.resample, st.order) == (
            100,
            6,
            {"p": 0.5},
            "sampled",
            "per_information",
            "random",
        )
        assert (st.stopping, st.quiet_rounds, st.max_rounds) == ("paper", 20, 300)

    def test_takes_changes_to_any_field(self):
        assert trial.baseline(rule="borda", n=40).rule == "borda"

    def test_runs(self):
        st = trial.baseline(n=30, samples=10)
        assert trial.run_trial(st, np.random.default_rng(0)).rounds >= 1

    def test_keeps_its_random_draws(self):
        # the voter, the turn order and random tie-breaking each draw from a child stream
        st = trial.baseline(n=40, samples=20, tie_break="random")
        r = run(st, seed=2026)
        assert (r.rounds, r.updates, r.strategic_changes, r.last_change) == (23, 13, 12, 3)
        assert r.extra["history"].sum() == 1703
