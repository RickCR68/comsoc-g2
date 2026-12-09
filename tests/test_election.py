"""The election loop, independent of any voter model."""

import numpy as np
import pytest

from wnv import election

W = np.array([[0, 1, 0], [0, 0, 0.5], [1, 1, 0]], dtype=float)


def never_stop(changes, rounds):
    return False


class TestRunElection:
    class TestObservation:
        @pytest.fixture(scope="class")
        @classmethod
        def seen_by(cls):
            seen_by = {}

            def vote(i, seen, own):
                seen_by.setdefault(i, []).append(seen.copy())
                return own

            election.run_election(
                W,
                np.array([0, 1, 2]),
                vote,
                np.random.default_rng(0),
                max_rounds=20,
                stop=never_stop,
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
        def copy_first_neighbour(i, seen, own):
            return int(seen[0]) if seen[0] >= 0 else own

        run = election.run_election(
            W,
            np.array([0, 1, 2]),
            copy_first_neighbour,
            np.random.default_rng(1),
            update=update,
            max_rounds=30,
            stop=lambda changes, rounds: changes == 0,
        )
        assert run.converged and run.rounds == len(run.history) - 1
        changes = (np.diff(run.history, axis=0) != 0).sum()
        assert run.updates == changes and run.history[-1].tolist() == run.ballots.tolist()

    def test_reports_a_run_that_hits_the_round_cap_as_not_converged(self):
        run = election.run_election(
            W,
            np.array([0, 1, 2]),
            lambda i, s, o: o,
            np.random.default_rng(0),
            max_rounds=3,
            stop=never_stop,
        )
        assert run.rounds == 3 and not run.converged

    def test_rejects_an_unknown_update(self):
        with pytest.raises(ValueError, match="update"):
            election.run_election(
                W,
                np.zeros(3, int),
                lambda i, s, o: o,
                np.random.default_rng(0),
                update="async",
                max_rounds=1,
                stop=never_stop,
            )

    class TestSimultaneous:
        def test_voters_respond_to_the_start_of_the_round(self):
            def copy(i, seen, own):
                return int(seen[0]) if seen[0] >= 0 else own

            run = election.run_election(
                W,
                np.array([0, 1, 2]),
                copy,
                np.random.default_rng(1),
                update="simultaneous",
                max_rounds=1,
                stop=never_stop,
            )
            assert run.ballots[0] == 1 and run.ballots[2] == 0  # 2 copied 0's old ballot

    class TestSequential:
        def test_voters_move_in_the_given_order(self):
            turns = []

            def vote(i, seen, own):
                turns.append(i)
                return own

            election.run_election(
                W,
                np.zeros(3, int),
                vote,
                np.random.default_rng(0),
                order=np.array([2, 0, 1]),
                max_rounds=2,
                stop=never_stop,
            )
            assert turns == [2, 0, 1, 2, 0, 1]


class TestElection:
    # voter 0 moves away and back, voter 2 moves away once; round 3 is quiet
    RUN = election.Election(np.array([[0, 1, 2], [1, 1, 2], [0, 1, 0], [0, 1, 0]]), converged=True)

    def test_marks_who_changed_in_each_round(self):
        assert self.RUN.changed.tolist() == [[True, False, False], [True, False, True], [False] * 3]

    def test_counts_every_change_as_an_update(self):
        assert self.RUN.updates == 3

    def test_counts_only_changes_away_from_the_truthful_ballot_as_strategic(self):
        assert self.RUN.strategic_changes == 2

    def test_gives_the_last_round_with_a_change(self):
        assert self.RUN.last_change == 2

    def test_gives_zero_as_the_last_change_when_nobody_moved(self):
        assert election.Election(np.array([[0, 1, 2], [0, 1, 2]]), converged=True).last_change == 0


class TestQuiet:
    def test_stops_after_enough_rounds_in_a_row_without_change(self):
        stop = election.Quiet(2)
        assert [stop(c, t) for t, c in enumerate([0, 3, 0, 1, 0, 0], 1)] == [False] * 5 + [True]
