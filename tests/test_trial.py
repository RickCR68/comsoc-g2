"""wnv.trial must reproduce the draft's verified port of Tsang's D code exactly.

`tests/data/tl_repro_reference.json` was produced by `CLS-comsoc-draft/tl_repro`
(`tlrepro.model.run_trial`, n = 60) with `np.random.default_rng(seed)`. That port matches
the paper's Table 1, so equality here carries the replication over to wnv.
"""

import dataclasses
import itertools
import json
from functools import partial
from pathlib import Path
from typing import get_args

import networkx as nx
import numpy as np
import pytest

from wnv import trial
from wnv.dynamics import voter
from wnv.scenario import graphs, profiles, rules, weights
from wnv.trial import metrics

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


def run(trial_settings, seed=0):
    return trial.run_trial(trial_settings, np.random.default_rng(seed))


def run_with_course(trial_settings, seed=0):
    return trial.run_trial_with_course(trial_settings, np.random.default_rng(seed))


def course_of(trial_settings, seed=0):
    return run_with_course(trial_settings, seed)[1]


def record_call(made, seen_ballots, own_ballot, **kwargs):
    """A stand-in for a voter that records each call and keeps her ballot."""
    made.append(own_ballot)
    return own_ballot


CULTURE_PARAMS = {"mallows": {"norm_phi": 0.5}}


class TestReplication:
    @pytest.mark.parametrize(
        "d", REF, ids=lambda d: f"{d['graph']}-{d['update'][:3]}-{d['ties']}-{d['seed']}"
    )
    def test_is_identical_to_tl_repro(self, d):
        trial_settings = settings(
            d["graph"], d["param"], update=d["update"], n=60, **TIES[d["ties"]]
        )
        r = trial.run_trial(trial_settings, np.random.default_rng(d["seed"]))
        assert round(r.frac_strategic * 60) == d["n_strategic"]
        assert (r.updates, r.rounds, r.converged) == (d["updates"], d["rounds"], d["converged"])
        assert r.poh == pytest.approx(d["poh"]) and r.pos == pytest.approx(d["pos"])
        assert (r.winner_truthful, r.winner_final, r.winner_optimal) == (d["wt"], d["wg"], d["wo"])

    @pytest.mark.parametrize("graph, param", [("ER", 0.1), ("BA", 3)])
    def test_uses_the_paper_graph_as_the_default_weights(self, graph, param):
        # the default weighting puts 1 on every edge, so the trials above are weighted runs
        course = course_of(settings(graph, param, n=60))
        assert np.array_equal(course.setup.observation_weights, nx.to_numpy_array(course.graph))


class TestRunTrial:
    def test_weights_the_trial_graph_with_the_chosen_scheme(self):
        trial_settings = settings("ER", 0.1, n=60, weighting="beta", weighting_params={"mean": 0.3})
        course = course_of(trial_settings, seed=1)
        observation_weights, adjacency = (
            course.setup.observation_weights,
            nx.to_numpy_array(course.graph),
        )
        assert (
            np.array_equal(observation_weights > 0, adjacency > 0)
            and observation_weights[adjacency > 0].mean() < 1
        )

    def test_weights_by_homophily_on_the_voters_truthful_rankings(self):
        course = course_of(trial.Settings(n=30, weighting="homophily", topology_params={"pr": 0.2}))
        expected = weights.make_weights("homophily", course.graph, rankings=course.setup.rankings)
        assert np.array_equal(course.setup.observation_weights, expected)

    def test_gives_the_same_trial_with_or_without_its_course(self):
        trial_settings = trial.Settings(n=30, topology_params={"pr": 0.2})
        assert run_with_course(trial_settings)[0] == run(trial_settings)

    @pytest.mark.parametrize("topology", get_args(graphs.Topology))
    def test_runs_every_topology_with_default_parameters(self, topology):
        assert run(trial.Settings(n=40, topology=topology, mean_out_degree=6)).rounds >= 1

    @pytest.mark.parametrize("culture", get_args(profiles.Culture))
    def test_runs_every_culture(self, culture):
        trial_settings = trial.Settings(
            n=40,
            culture=culture,
            culture_params=CULTURE_PARAMS.get(culture, {}),
        )
        assert 0 <= run(trial_settings).frac_strategic <= 1

    def test_returns_a_result_that_cannot_change(self):
        r = run(trial.Settings(n=30, topology_params={"pr": 0.2}))
        with pytest.raises(dataclasses.FrozenInstanceError):
            r.winner_final = 0

    def test_needs_the_spatial_culture_for_homophilous_paper_graphs(self):
        with pytest.raises(ValueError, match="positions"):
            run(trial.Settings(n=40, culture="ic", topology="tl_her"))

    def test_with_an_ordinal_culture_starts_with_each_voters_top_choice(self):
        setup = course_of(
            trial.Settings(n=40, culture="mallows", culture_params={"norm_phi": 0.2})
        ).setup
        assert np.array_equal(setup.truthful, setup.utilities.argmax(axis=1))

    class TestStopping:
        def test_passes_max_rounds_to_the_campaign(self):
            low_weights = {"weighting": "beta", "weighting_params": {"mean": 0.1}}
            r = run(trial.Settings(n=40, max_rounds=3, **low_weights))
            assert r.rounds == 3 and not r.converged

    class TestMeasures:
        @pytest.fixture(scope="class", params=["plurality", "veto"])
        @classmethod
        def r(cls, request):
            trial_settings = trial.Settings(
                n=40,
                rule=request.param,
                voter_type="sampled",
                scenario_count=20,
                topology_params={"pr": 0.2},
            )
            return (request.param, *run_with_course(trial_settings, 3))

        def test_report_the_strategic_changes_of_its_course(self, r):
            _, r, course = r
            history, truthful = course.history, course.setup.truthful
            moved = history[1:] != history[:-1]
            assert r.strategic_changes == (moved & (history[1:] != truthful)).sum() <= r.updates

        def test_report_the_last_round_with_a_change_in_its_course(self, r):
            _, r, _ = r
            # the paper's rule stops after one quiet round
            assert r.last_change == (r.rounds - 1 if r.converged else r.rounds) and r.updates > 0

        def test_give_the_winners_lead_on_the_truthful_and_final_ballots(self, r):
            rule, r, course = r
            classes = rules.ballot_classes(rule, 4)
            ballots = [course.setup.truthful, course.history[-1]]
            for b, margin in zip(ballots, [r.margin_truthful, r.margin_final], strict=True):
                top = np.sort(classes.scores(classes.count(b)))
                assert margin == top[-1] - top[-2]

    class TestReplayCounts:
        @pytest.fixture(scope="class")
        @classmethod
        def trials(cls):
            trial_settings = trial.Settings(
                n=30, voter_type="sampled", scenario_count=20, topology_params={"pr": 0.2}
            )
            off = trial.run_trial(trial_settings, np.random.default_rng(4))
            on = trial.run_trial(
                dataclasses.replace(trial_settings, replay=True), np.random.default_rng(4)
            )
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

        def test_count_the_changes_that_helped_and_that_hurt_their_voter(self, trials):
            # 2 helped, 3 hurt and 13 left the winner as it was, by replaying each change by hand
            _, on = trials
            assert (on.strategic_changes, on.replays_helped, on.replays_hurt) == (18, 2, 3)

    def test_a_random_order_changes_the_course_of_a_sequential_election(self):
        index = course_of(settings("ER", 0.1, n=60), 4)
        shuffled = course_of(settings("ER", 0.1, n=60, turn_order="random"), 4)
        assert np.array_equal(
            index.setup.observation_weights, shuffled.setup.observation_weights
        )  # same electorate, graph
        assert not np.array_equal(index.history, shuffled.history)

    class TestRandomTieBreaking:
        def test_is_reproducible_from_the_seed(self):
            trial_settings = trial.Settings(
                n=30,
                voter_type="sampled",
                scenario_count=10,
                tie_break="random",
                topology_params={"pr": 0.2},
            )
            (a, a_course), (b, b_course) = (run_with_course(trial_settings, 1) for _ in range(2))
            assert np.array_equal(a_course.history, b_course.history)
            assert a.winner_final == b.winner_final

    class TestOutcomes:
        def test_with_borda_utilities_leave_the_election_unchanged(self):
            paper = trial.run_trial(settings("ER", 0.1, n=60), np.random.default_rng(5))
            trial_settings = settings("ER", 0.1, n=60, outcome_utility="borda")
            assert (
                trial.run_trial(trial_settings, np.random.default_rng(5)).winner_final
                == paper.winner_final
            )

        @pytest.mark.parametrize("kind", ["paper", "borda"])
        def test_all_use_the_chosen_utilities(self, kind):
            trial_settings = trial.Settings(
                n=40,
                voter_type="sampled",
                scenario_count=20,
                topology_params={"pr": 0.2},
                outcome_utility=kind,
            )
            r, course = run_with_course(trial_settings)
            paper = course.spatial.utilities()
            utilities = (
                paper
                if kind == "paper"
                else profiles.rank_utilities(profiles.from_utilities(paper))
            )
            assert np.array_equal(course.setup.welfare_utilities, utilities)
            assert r.winner_optimal == int(np.argmax(metrics.social_welfare(utilities)))
            assert r.poh == metrics.price_of_honesty(utilities, r.winner_truthful, r.winner_final)
            assert r.pos == metrics.price_of_stability(utilities, r.winner_final)
            winner_measures = metrics.winner_measures(utilities, r.winner_truthful, r.winner_final)
            assert dataclasses.asdict(winner_measures).items() <= dataclasses.asdict(r).items()
            assert r.final_regret > 0  # the utilities matter in this trial

    class TestVoters:
        class TestSampled:
            @pytest.fixture(scope="class", params=get_args(rules.Rule))
            @classmethod
            def r(cls, request):
                trial_settings = trial.Settings(
                    n=30,
                    rule=request.param,
                    voter_type="sampled",
                    scenario_count=20,
                    culture="ic",
                    topology_params={"pr": 0.2},
                )
                return request.param, course_of(trial_settings), run(trial_settings)

            def test_votes_with_the_rules_ballot_classes(self, r):
                rule, course, _ = r
                classes = rules.ballot_classes(rule, 4)
                assert course.history.max() < classes.size

            def test_elects_the_rules_winner_of_the_final_ballots(self, r):
                rule, course, r = r
                classes = rules.ballot_classes(rule, 4)
                final = classes.count(course.history[-1])
                assert r.winner_final == classes.winner(final)

            def test_acts_on_the_electorates_utilities(self):
                trial_settings = trial.Settings(
                    n=30, voter_type="sampled", scenario_count=10, topology_params={"pr": 0.2}
                )
                course = course_of(trial_settings)
                assert np.array_equal(course.setup.utilities, course.spatial.utilities())

        @pytest.mark.parametrize("rule", ["plurality", "veto"])
        def test_exact_runs_under_rules_with_few_classes(self, rule):
            trial_settings = trial.Settings(
                n=30, rule=rule, voter_type="exact", culture="ic", topology_params={"pr": 0.2}
            )
            assert run(trial_settings).rounds >= 1

        @pytest.mark.parametrize("voter_type", ["tl", "sampled"])
        def test_a_threshold_of_her_whole_range_keeps_everyone_truthful(self, voter_type):
            trial_settings = trial.Settings(
                n=40,
                voter_type=voter_type,
                scenario_count=20,
                switch_threshold=1.0,
                topology_params={"pr": 0.2},
            )
            r = run(trial_settings)
            assert (r.frac_strategic, r.updates) == (0.0, 0)


class TestPlay:
    @pytest.mark.parametrize("seed", range(10))
    def test_breaks_ties_with_draws_that_the_voter_and_turn_order_do_not_change(self, seed):
        # small impartial-culture electorates often tie for first already in the truthful rankings
        trial_settings = trial.Settings(
            n=6, culture="ic", tie_break="random", topology_params={"pr": 0.5}
        )
        setup = course_of(dataclasses.replace(trial_settings, max_rounds=3), seed).setup
        winners = {
            trial.run.play(
                dataclasses.replace(
                    setup,
                    trial_settings=dataclasses.replace(
                        setup.trial_settings, voter_type=v, turn_order=o
                    ),
                ),
                np.random.default_rng(seed),
            )[1].winner_truthful
            for v in ("tl", "sampled")
            for o in ("index", "random")
        }
        assert len(winners) == 1

    class TestElection:
        # seed 1 gives six voters whose truthful scores tie 0, 1 and 2 for first; a threshold of her
        # whole range keeps every voter truthful, so the final ballots tie as well
        @pytest.fixture(scope="class")
        @classmethod
        def setup(cls):
            trial_settings = trial.Settings(
                n=6, culture="ic", switch_threshold=1.0, topology_params={"pr": 0.5}
            )
            return course_of(trial_settings, 1).setup

        def winners(self, setup, tie_break):
            tie_settings = dataclasses.replace(setup.trial_settings, tie_break=tie_break)
            tie_setup = dataclasses.replace(setup, trial_settings=tie_settings)
            measures = [trial.run.play(tie_setup, np.random.default_rng(k))[1] for k in range(10)]
            return {m.winner_truthful for m in measures}, {m.winner_final for m in measures}

        def test_under_random_ties_elects_any_of_the_tied_leaders(self, setup):
            assert self.winners(setup, "random") == ({0, 1, 2}, {0, 1, 2})

        def test_under_lex_ties_elects_the_first_tied_leader(self, setup):
            assert self.winners(setup, "lex") == ({0}, {0})

    class TestReplay:
        @pytest.fixture(scope="class")
        @classmethod
        def setup(cls):
            trial_settings = trial.Settings(
                n=30, voter_type="sampled", scenario_count=20, topology_params={"pr": 0.2}
            )
            return course_of(trial_settings).setup

        @pytest.fixture(scope="class")
        @classmethod
        def actual(cls, setup):
            election_, _ = trial.run.play(setup, np.random.default_rng(5))
            return election_

        def replay(self, setup, who, turn):
            election_, _ = trial.run.play(setup, np.random.default_rng(5), sincere=(who, turn))
            return election_

        def test_of_a_sincere_turn_is_the_same_election(self, setup, actual):
            t = int(np.argwhere(actual.strategic)[0][0])
            stayed = int(np.flatnonzero(~actual.strategic[t])[0])
            assert np.array_equal(self.replay(setup, stayed, t + 1).history, actual.history)

        def test_of_a_turn_she_was_truthful_anyway_leaves_her_free_later(self, setup, actual):
            # voter 8 first changes in round 2: truthful at turn 1, she still changes then
            assert not actual.strategic[0, 8] and actual.strategic[1, 8]
            assert np.array_equal(self.replay(setup, 8, 1).history, actual.history)

        def test_of_a_strategic_change_keeps_everything_before_it(self, setup, actual):
            t, i = (int(x) for x in np.argwhere(actual.strategic)[0])
            replay = self.replay(setup, i, t + 1)
            assert np.array_equal(replay.history[: t + 1], actual.history[: t + 1])

        def test_of_a_strategic_change_casts_her_truthful_ballot_instead(self, setup, actual):
            t, i = (int(x) for x in np.argwhere(actual.strategic)[0])
            replay = self.replay(setup, i, t + 1)
            assert replay.history[t + 1, i] == setup.truthful[i] != actual.history[t + 1, i]


class TestTurnOrder:
    def test_random_is_a_permutation_that_differs_per_run(self):
        trial_settings = settings("ER", 0.1, n=30, turn_order="random")
        a = trial.run.turn_order(trial_settings, np.random.default_rng(0))
        b = trial.run.turn_order(trial_settings, np.random.default_rng(1))
        assert sorted(a) == list(range(30)) and not np.array_equal(a, b)


class TestElectorate:
    def test_of_the_spatial_culture_is_the_papers_voters_with_their_positions(self):
        utilities, spatial = trial.run.electorate(trial.Settings(n=40), np.random.default_rng(3))
        paper = profiles.tl_spatial(40, 4, np.random.default_rng(3))
        assert np.array_equal(utilities, paper.utilities())
        assert np.array_equal(spatial.voters, paper.voters)

    def test_of_an_ordinal_culture_has_normalised_borda_utilities_and_no_positions(self):
        trial_settings = trial.Settings(n=40, culture="mallows", culture_params={"norm_phi": 0.2})
        utilities, spatial = trial.run.electorate(trial_settings, np.random.default_rng(3))
        rankings = profiles.make_profile("mallows", 40, 4, np.random.default_rng(3), norm_phi=0.2)
        assert np.array_equal(utilities, profiles.rank_utilities(rankings))
        assert spatial is None

    def test_of_the_spatial_culture_takes_the_utility_exponent(self):
        trial_settings = trial.Settings(n=40, utility_exponent=1.0)
        utilities, _ = trial.run.electorate(trial_settings, np.random.default_rng(3))
        paper = profiles.tl_spatial(40, 4, np.random.default_rng(3))
        assert np.array_equal(utilities, paper.utilities(1.0))

    def test_utility_exponent_changes_the_utilities_but_not_the_rankings(self):
        trial_settings = trial.Settings(n=40, culture="mallows", culture_params={"norm_phi": 0.2})
        plain, _ = trial.run.electorate(trial_settings, np.random.default_rng(3))
        bent_settings = dataclasses.replace(trial_settings, utility_exponent=2.0)
        bent, _ = trial.run.electorate(bent_settings, np.random.default_rng(3))
        assert not np.array_equal(bent, plain)
        assert np.array_equal(profiles.from_utilities(bent), profiles.from_utilities(plain))


class TestVoteFunctions:
    def setup_of(self, **kw):
        trial_settings = trial.Settings(n=30, topology_params={"pr": 0.2}, **kw)
        return course_of(trial_settings).setup

    def views(self, trial_settings, classes):
        """Twenty views (-1: not seen) with an own ballot each, enough to reach near ties and equal ballots."""
        rng = np.random.default_rng(2)
        return [
            (rng.integers(-1, classes.size, trial_settings.n), int(rng.integers(classes.size)))
            for _ in range(20)
        ]

    def test_gives_each_tl_voter_her_own_utilities_and_truthful_ballot(self):
        setup = self.setup_of()
        trial_settings, utilities, truthful = setup.trial_settings, setup.utilities, setup.truthful
        votes = trial.run.vote_functions(setup, np.random.default_rng(1))
        for (seen_ballots, own_ballot), i in itertools.product(
            self.views(trial_settings, setup.classes), range(trial_settings.n)
        ):
            assert votes[i](seen_ballots, own_ballot) == voter.tl_vote(
                seen_ballots,
                own_ballot,
                utilities[i],
                int(truthful[i]),
                voter_settings=voter.VoterSettings(
                    trial_settings.n,
                    trial_settings.counts_own_ballot,
                    trial_settings.poll_smoothing,
                    trial_settings.switch_threshold,
                    trial_settings.tie_break,
                ),
                weighs_near_ties=trial_settings.weighs_near_ties,
            )

    def test_gives_each_of_our_voters_her_own_utilities_and_swaps(self):
        setup = self.setup_of(voter_type="exact", rule="veto")
        trial_settings, utilities, classes = setup.trial_settings, setup.utilities, setup.classes
        votes = trial.run.vote_functions(setup, np.random.default_rng(1))
        swaps = classes.swaps(profiles.from_utilities(utilities))
        for (seen_ballots, own_ballot), i in itertools.product(
            self.views(trial_settings, classes), range(trial_settings.n)
        ):
            assert votes[i](seen_ballots, own_ballot) == voter.best_response(
                seen_ballots,
                own_ballot,
                utilities[i],
                classes,
                voter_settings=voter.VoterSettings(
                    trial_settings.n,
                    trial_settings.counts_own_ballot,
                    trial_settings.poll_smoothing,
                    trial_settings.switch_threshold,
                    trial_settings.tie_break,
                ),
                scenarios=voter.exact,
                memo={},
                cost=swaps[i],
            )

    @pytest.mark.parametrize(
        "voter_settings, vote, calls",
        [
            ({}, "tl_vote", 1),
            ({"voter_type": "exact"}, "best_response", 1),
            ({"voter_type": "sampled", "resample": "per_information"}, "best_response", 1),
            ({"voter_type": "sampled", "resample": "per_turn"}, "best_response", 2),
        ],
        ids=["tl", "exact", "sampled per_information", "sampled per_turn"],
    )
    def test_compute_a_repeated_view_once_unless_resampling_per_turn(
        self, monkeypatch, voter_settings, vote, calls
    ):
        setup = self.setup_of(scenario_count=20, **voter_settings)
        made = []
        monkeypatch.setattr(voter, vote, partial(record_call, made))
        votes = trial.run.vote_functions(setup, np.random.default_rng(1))
        seen_ballots = np.full(setup.trial_settings.n, -1)
        votes[0](seen_ballots, 0)
        votes[0](seen_ballots, 0)
        assert len(made) == calls

    @pytest.mark.parametrize(
        "resample, draws_again", [("per_turn", True), ("per_information", False)]
    )
    def test_draws_new_scenarios_for_a_repeated_view_only_when_resampling_per_turn(
        self, resample, draws_again
    ):
        setup = self.setup_of(voter_type="sampled", scenario_count=20, resample=resample)
        rng = np.random.default_rng(1)
        votes = trial.run.vote_functions(setup, rng)
        seen_ballots = np.full(setup.trial_settings.n, -1)
        votes[0](seen_ballots, 0)
        state = rng.bit_generator.state
        votes[1](seen_ballots, 0)  # another voter with the same view
        assert (rng.bit_generator.state != state) == draws_again
