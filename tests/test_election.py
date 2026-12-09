"""The election loop, independent of any voter model."""

import numpy as np
import pytest

from wnv import election

W = np.array([[0, 1, 0], [0, 0, 0.5], [1, 1, 0]], dtype=float)


def never_stop(changes, rounds):
    return False


class TestRunElection:
    def test_lets_voters_see_only_their_out_neighbours_and_remember_it(self):
        seen_by = {}

        def vote(i, seen, own):
            seen_by.setdefault(i, []).append(seen.copy())
            return own

        election.run_election(
            W, np.array([0, 1, 2]), vote, np.random.default_rng(0), max_rounds=20, stop=never_stop
        )
        assert all(len(s) == 1 for s in seen_by[0]) and all(len(s) == 2 for s in seen_by[2])
        assert seen_by[0][0].tolist() == [1]  # weight 1: always seen
        assert [s.tolist() for s in seen_by[1]][-1] == [2]  # weight 0.5: seen by round 20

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
            assert (
                run.ballots[0] == 1 and run.ballots[2] == 0
            )  # 2 copied 0's old ballot, not its new one
            assert not run.converged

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
    def test_derives_changes_strategic_changes_and_the_last_change_from_the_history(self):
        run = election.Election(
            np.array([[0, 1, 2], [1, 1, 2], [0, 1, 0], [0, 1, 0]]), converged=True
        )
        assert run.changed.tolist() == [[True, False, False], [True, False, True], [False] * 3]
        # voter 0 moves away and back: only the first change is strategic
        assert (run.updates, run.strategic_changes, run.last_change) == (3, 2, 2)
        assert election.Election(np.array([[0, 1, 2], [0, 1, 2]]), converged=True).last_change == 0


class TestQuiet:
    def test_stops_after_enough_rounds_in_a_row_without_change(self):
        stop = election.Quiet(2)
        assert [stop(c, t) for t, c in enumerate([0, 3, 0, 1, 0, 0], 1)] == [False] * 5 + [True]
