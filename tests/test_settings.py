import dataclasses

import numpy as np
import pytest

from wnv import trial
from wnv.trial import settings


class TestSettings:
    def test_defaults_to_the_papers_setup(self):
        trial_settings = settings.Settings()
        assert (
            trial_settings.n,
            trial_settings.m,
            trial_settings.culture,
            trial_settings.rule,
            trial_settings.topology,
            trial_settings.mean_out_degree,
            trial_settings.weighting,
            trial_settings.weighting_params,
            trial_settings.update,
            trial_settings.turn_order,
            trial_settings.voter_type,
            trial_settings.tie_break,
        ) == (
            169,
            4,
            "tl_spatial",
            "plurality",
            "tl_er",
            8,
            "constant",
            {},  # each scheme's own defaults: constant's p is 1
            "sequential",
            "index",
            "tl",
            "lex",
        )

    def test_cannot_change_after_creation(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            settings.Settings().rule = "veto"

    @pytest.mark.parametrize("name", sorted(settings.OPTIONS))
    def test_rejects_an_unknown_value_of_every_option(self, name):
        with pytest.raises(ValueError, match=f"unknown {name}"):
            settings.Settings(**{name: "x"})

    @pytest.mark.parametrize("utility_exponent", [0.0, -1.0])
    def test_rejects_a_utility_exponent_that_is_not_positive(self, utility_exponent):
        with pytest.raises(ValueError, match="utility_exponent"):
            settings.Settings(utility_exponent=utility_exponent)

    @pytest.mark.parametrize("name", ["quiet_rounds", "max_rounds"])
    def test_rejects_a_round_count_below_one(self, name):
        with pytest.raises(ValueError, match=name):
            settings.Settings(**{name: 0})

    def test_accepts_a_utility_exponent_below_one(self):
        assert settings.Settings(utility_exponent=0.5).utility_exponent == 0.5

    def test_rejects_the_tl_voter_under_another_rule(self):
        with pytest.raises(ValueError, match="plurality"):
            settings.Settings(rule="borda")


class TestBaseline:
    def test_is_our_main_setup(self):
        trial_settings = settings.baseline()
        assert (
            trial_settings.n,
            trial_settings.mean_out_degree,
            trial_settings.weighting_params,
            trial_settings.voter_type,
            trial_settings.resample,
            trial_settings.turn_order,
        ) == (
            100,
            6,
            {"p": 0.5},
            "sampled",
            "per_information",
            "random",
        )

    def test_stops_after_50_quiet_rounds_or_1000_rounds(self):
        trial_settings = settings.baseline()
        assert (trial_settings.quiet_rounds, trial_settings.max_rounds) == (50, 1000)

    def test_takes_changes_to_any_field(self):
        assert settings.baseline(rule="borda", n=40).rule == "borda"

    def test_runs_a_trial(self):
        trial_settings = settings.baseline(n=30, scenario_count=10)
        assert trial.run_trial(trial_settings, np.random.default_rng(0)).rounds >= 1

    def test_keeps_its_random_draws(self):
        # the voter, the turn order and random tie-breaking each draw from a fixed child stream
        trial_settings = settings.baseline(n=40, scenario_count=20, tie_break="random")
        r, course = trial.run_trial_with_course(trial_settings, np.random.default_rng(2026))
        assert (r.rounds, r.updates, r.strategic_changes, r.last_change) == (53, 13, 12, 3)
        assert course.history.sum() == 3863
