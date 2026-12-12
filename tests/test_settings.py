import dataclasses

import pytest

from wnv import settings


class TestSettings:
    def test_defaults_to_the_papers_setup(self):
        st = settings.Settings()
        assert (
            st.n,
            st.m,
            st.culture,
            st.rule,
            st.topology,
            st.mean_out_degree,
            st.weighting,
            st.weighting_params,
            st.update,
            st.turn_order,
            st.voter_type,
            st.tie_break,
        ) == (
            169,
            4,
            "tl_spatial",
            "plurality",
            "tl_er",
            8,
            "constant",
            {"p": 1.0},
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

    def test_rejects_the_tl_voter_under_another_rule(self):
        with pytest.raises(ValueError, match="plurality"):
            settings.Settings(rule="borda")
