"""The campaign loop, independent of any voter model."""

from functools import partial

import numpy as np
import pytest

from wnv.dynamics import campaign

OBSERVATION_WEIGHTS = np.array([[0, 1, 0], [0, 0, 0.5], [1, 1, 0]], dtype=float)


NEVER = 1000  # more quiet rounds than any test runs


def keep_own(i, seen_ballots, own_ballot):
    return own_ballot


def copy_first_neighbour(i, seen_ballots, own_ballot):
    return int(seen_ballots[0]) if seen_ballots[0] >= 0 else own_ballot


def record_seen(i, seen_ballots, own_ballot, *, log):
    log.setdefault(i, []).append(seen_ballots.copy())
    return own_ballot


def record_turn(i, seen_ballots, own_ballot, *, turns_taken):
    turns_taken.append(i)
    return own_ballot


def first_moves_at(i, seen_ballots, own_ballot, *, turns_taken, at):
    """Voter 0 changes her ballot at her turns in `at`; everyone else keeps theirs."""
    turns_taken[i] = turns_taken.get(i, 0) + 1
    return own_ballot + 1 if i == 0 and turns_taken[i] in at else own_ballot


class TestRunCampaign:
    class TestObservation:
        @pytest.fixture(scope="class")
        @classmethod
        def seen_by(cls):
            seen_by = {}
            campaign.run_campaign(
                OBSERVATION_WEIGHTS,
                np.array([0, 1, 2]),
                partial(record_seen, log=seen_by),
                np.random.default_rng(0),
                max_rounds=20,
                quiet_rounds=NEVER,
            )
            return seen_by

        def test_shows_each_voter_only_her_out_neighbours(self, seen_by):
            assert all(len(s) == 1 for s in seen_by[0]) and all(len(s) == 2 for s in seen_by[2])

        def test_always_shows_a_neighbour_with_weight_one(self, seen_by):
            assert seen_by[0][0].tolist() == [1]

        def test_shows_a_neighbour_with_weight_one_half_sooner_or_later(self, seen_by):
            assert [s.tolist() for s in seen_by[1]][-1] == [2]  # by round 20

    @pytest.mark.parametrize("update", ["sequential", "simultaneous"])
    def test_records_the_history_rounds_and_updates(self, update):
        run = campaign.run_campaign(
            OBSERVATION_WEIGHTS,
            np.array([0, 1, 2]),
            copy_first_neighbour,
            np.random.default_rng(1),
            update=update,
            max_rounds=30,
            quiet_rounds=1,
        )
        assert run.converged and run.rounds == len(run.history) - 1
        changes = (np.diff(run.history, axis=0) != 0).sum()
        assert run.updates == changes and run.history[-1].tolist() == run.ballots.tolist()

    def test_stops_after_the_set_number_of_rounds_in_a_row_without_change(self):
        # changes in rounds 1 and 3: the quiet round 2 doesn't count towards the stop
        run = campaign.run_campaign(
            OBSERVATION_WEIGHTS,
            np.zeros(3, int),
            partial(first_moves_at, turns_taken={}, at={1, 3}),
            np.random.default_rng(0),
            max_rounds=30,
            quiet_rounds=2,
        )
        assert run.converged and run.rounds == 5

    def test_stops_after_the_set_number_of_quiet_rounds_when_nobody_ever_changes(self):
        run = campaign.run_campaign(
            OBSERVATION_WEIGHTS,
            np.zeros(3, int),
            keep_own,
            np.random.default_rng(0),
            max_rounds=30,
            quiet_rounds=2,
        )
        assert run.converged and run.rounds == 2

    def test_reports_a_run_that_hits_the_round_cap_as_not_converged(self):
        run = campaign.run_campaign(
            OBSERVATION_WEIGHTS,
            np.array([0, 1, 2]),
            keep_own,
            np.random.default_rng(0),
            max_rounds=3,
            quiet_rounds=NEVER,
        )
        assert run.rounds == 3 and run.converged is False  # a bool: batch rows average it

    class TestSimultaneous:
        def test_voters_respond_to_the_start_of_the_round(self):
            run = campaign.run_campaign(
                OBSERVATION_WEIGHTS,
                np.array([0, 1, 2]),
                copy_first_neighbour,
                np.random.default_rng(1),
                update="simultaneous",
                max_rounds=1,
                quiet_rounds=NEVER,
            )
            assert run.ballots[0] == 1 and run.ballots[2] == 0  # 2 copied 0's old ballot

    class TestSequential:
        def test_voters_move_in_the_given_order(self):
            turns_taken = []
            campaign.run_campaign(
                OBSERVATION_WEIGHTS,
                np.zeros(3, int),
                partial(record_turn, turns_taken=turns_taken),
                np.random.default_rng(0),
                turn_order=np.array([2, 0, 1]),
                max_rounds=2,
                quiet_rounds=NEVER,
            )
            assert turns_taken == [2, 0, 1, 2, 0, 1]


class TestCampaign:
    # voter 0 moves away and back, voter 2 moves away once; round 3 is quiet
    RUN = campaign.Campaign(np.array([[0, 1, 2], [1, 1, 2], [0, 1, 0], [0, 1, 0]]), converged=True)

    def test_marks_who_changed_in_each_round(self):
        assert self.RUN.changed.tolist() == [[True, False, False], [True, False, True], [False] * 3]

    def test_counts_every_change_as_an_update(self):
        assert self.RUN.updates == 3

    def test_counts_only_changes_away_from_the_truthful_ballot_as_strategic(self):
        assert self.RUN.strategic_changes == 2

    def test_gives_the_last_round_with_a_change(self):
        assert self.RUN.last_change == 2

    def test_gives_zero_as_the_last_change_when_nobody_moved(self):
        assert campaign.Campaign(np.array([[0, 1, 2], [0, 1, 2]]), converged=True).last_change == 0
