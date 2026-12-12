"""The election loop, independent of any voter model."""

from functools import partial

import numpy as np
import pytest

from wnv import campaign

W = np.array([[0, 1, 0], [0, 0, 0.5], [1, 1, 0]], dtype=float)


NEVER = 1000  # more quiet rounds than any test runs


def first_moves_at(i, seen, own, *, turns, at):
    """Voter 0 changes her ballot at her turns in `at`; everyone else keeps theirs."""
    turns[i] = turns.get(i, 0) + 1
    return own + 1 if i == 0 and turns[i] in at else own


class TestRunElection:
    def test_lets_voters_see_only_their_out_neighbours_and_remember_it(self):
        seen_by = {}

        def vote(i, seen, own):
            seen_by.setdefault(i, []).append(seen.copy())
            return own

        campaign.run_election(
            W,
            np.array([0, 1, 2]),
            vote,
            np.random.default_rng(0),
            max_rounds=20,
            quiet_rounds=NEVER,
        )
        assert all(len(s) == 1 for s in seen_by[0]) and all(len(s) == 2 for s in seen_by[2])
        assert seen_by[0][0].tolist() == [1]  # weight 1: always seen
        assert [s.tolist() for s in seen_by[1]][-1] == [2]  # weight 0.5: seen by round 20

    @pytest.mark.parametrize("update", ["sequential", "simultaneous"])
    def test_records_the_history_rounds_and_updates(self, update):
        def copy_first_neighbour(i, seen, own):
            return int(seen[0]) if seen[0] >= 0 else own

        run = campaign.run_election(
            W,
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
        run = campaign.run_election(
            W,
            np.zeros(3, int),
            partial(first_moves_at, turns={}, at={1, 3}),
            np.random.default_rng(0),
            max_rounds=30,
            quiet_rounds=2,
        )
        assert run.converged and run.rounds == 5

    def test_rejects_an_unknown_update(self):
        with pytest.raises(ValueError, match="update"):
            campaign.run_election(
                W,
                np.zeros(3, int),
                lambda i, s, o: o,
                np.random.default_rng(0),
                update="async",
                max_rounds=1,
                quiet_rounds=NEVER,
            )

    class TestSimultaneous:
        def test_voters_respond_to_the_start_of_the_round(self):
            def copy(i, seen, own):
                return int(seen[0]) if seen[0] >= 0 else own

            run = campaign.run_election(
                W,
                np.array([0, 1, 2]),
                copy,
                np.random.default_rng(1),
                update="simultaneous",
                max_rounds=1,
                quiet_rounds=NEVER,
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

            campaign.run_election(
                W,
                np.zeros(3, int),
                vote,
                np.random.default_rng(0),
                order=np.array([2, 0, 1]),
                max_rounds=2,
                quiet_rounds=NEVER,
            )
            assert turns == [2, 0, 1, 2, 0, 1]


class TestElection:
    def test_derives_changes_strategic_changes_and_the_last_change_from_the_history(self):
        run = campaign.Election(
            np.array([[0, 1, 2], [1, 1, 2], [0, 1, 0], [0, 1, 0]]), converged=True
        )
        assert run.changed.tolist() == [[True, False, False], [True, False, True], [False] * 3]
        # voter 0 moves away and back: only the first change is strategic
        assert (run.updates, run.strategic_changes, run.last_change) == (3, 2, 2)
        assert campaign.Election(np.array([[0, 1, 2], [0, 1, 2]]), converged=True).last_change == 0
