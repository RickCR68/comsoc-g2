import itertools
from functools import partial

import numpy as np
import pytest

from wnv.dynamics import voter
from wnv.scenario import profiles, rules

OWN_UTILITIES = np.array([1.0, 2 / 3, 1 / 3, 0.0])  # Borda utilities of the ranking 0 > 1 > 2 > 3
PLURALITY = rules.ballot_classes("plurality", 4)


def given_splits(unseen, p, *, splits, scenario_weights):
    """Scenarios that ignore the poll: the same splits and weights every time."""
    return splits, scenario_weights


def vote(
    seen_ballots,
    own_ballot,
    n,
    scenarios=voter.exact,
    poll_smoothing=1.0,
    counts_own_ballot=True,
    switch_threshold=0.0,
    own_utilities=OWN_UTILITIES,
    classes=PLURALITY,
    memo=None,
):
    return voter.best_response(
        np.array(seen_ballots, dtype=int),
        own_ballot,
        own_utilities,
        classes,
        voter_settings=voter.VoterSettings(
            n, counts_own_ballot, poll_smoothing, switch_threshold, "lex"
        ),
        scenarios=scenarios,
        memo=memo,
        cost=classes.swaps(profiles.from_utilities(own_utilities[None]))[0],
    )


def record_vote(calls, seen_ballots, own_ballot):
    """A vote that records each call and returns how many calls there have been."""
    calls.append((seen_ballots.copy(), own_ballot))
    return len(calls)


def sampled(scenario_count, seed=0):
    return partial(voter.sampled, scenario_count=scenario_count, rng=np.random.default_rng(seed))


BOTH = pytest.mark.parametrize("scenarios", [voter.exact, sampled(200)], ids=["exact", "sampled"])


class TestPoll:
    SEEN = np.array([2, -1, 2, 0])  # -1: a neighbour she has not observed

    def test_counts_the_ballots_she_has_seen(self):
        assert voter.poll(self.SEEN, 1, 4, counts_own_ballot=False).tolist() == [1, 0, 2, 0]

    def test_adds_her_own_ballot_when_asked(self):
        assert voter.poll(self.SEEN, 1, 4, counts_own_ballot=True).tolist() == [1, 1, 2, 0]


class TestChoose:
    def test_keeps_the_fallback_unless_another_is_strictly_better(self):
        assert voter.choose(np.array([1.0, 3.0, 3.0]), fallback=2) == 2

    def test_otherwise_takes_the_first_best(self):
        assert voter.choose(np.array([1.0, 3.0, 3.0]), fallback=0) == 1

    def test_treats_scores_within_atol_as_equal(self):
        scores = np.array([0.3, 0.1 + 0.2])  # 0.30000000000000004
        assert voter.choose(scores, fallback=0, atol=1e-12) == 0

    def test_compares_strictly_without_atol(self):
        scores = np.array([0.3, 0.1 + 0.2])  # 0.30000000000000004
        assert voter.choose(scores, fallback=0) == 1

    def test_among_the_best_takes_the_lowest_cost(self):
        assert voter.choose(np.array([3.0, 1.0, 3.0]), fallback=1, cost=np.array([2, 0, 1])) == 2

    def test_switches_only_for_a_gain_above_the_threshold(self):
        scores = np.array([1.0, 3.0, 3.5])
        assert voter.choose(scores, fallback=1, threshold=0.4) == 2
        assert voter.choose(scores, fallback=1, threshold=0.5) == 1


class TestOutcomeMatrix:
    def test_gives_who_wins_for_each_of_her_ballots(self):
        # nobody unseen, seen: three for 2, two for 1 (the compromise case)
        win_probs = voter.outcome_matrix(
            np.array([0, 2, 3, 0]), np.full(4, 0.25), PLURALITY, 0, "lex", voter.exact
        )
        assert win_probs.tolist() == [[0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0]]


class TestBestResponse:
    @BOTH
    def test_compromises_when_her_favourite_cannot_win(self, scenarios):
        # everyone else seen: three for 2, two for 1; voting 1 ties it 3-3 and 1 wins on index
        assert vote([2, 2, 2, 1, 1], own_ballot=0, n=6, scenarios=scenarios) == 1

    @BOTH
    def test_keeps_her_ballot_when_nothing_she_does_matters(self, scenarios):
        assert vote([3] * 9, own_ballot=0, n=10, scenarios=scenarios) == 0
        assert vote([3] * 9, own_ballot=2, n=10, scenarios=scenarios) == 2

    def test_votes_for_her_favourite_when_the_others_are_unpredictable(self):
        # nobody seen, huge smoothing: the others vote almost uniformly at random
        assert vote([-1] * 9, own_ballot=0, n=10, poll_smoothing=1e6) == 0

    @BOTH
    def test_among_equally_good_ballots_takes_the_fewest_swaps_from_her_truth(self, scenarios):
        # truth 3 > 1 > 0 > 2; all seen, two each for 1 and 2: ballots 0, 1 and 3 all elect 1
        own_utilities = np.array([1 / 3, 2 / 3, 0.0, 1.0])
        assert (
            vote([1, 1, 2, 2], own_ballot=2, n=5, scenarios=scenarios, own_utilities=own_utilities)
            == 3
        )

    class TestHerOwnBallotInThePoll:
        # seen two votes for 3, she votes 1, one voter unseen

        def test_when_counted_makes_the_unseen_voter_likelier_to_back_her_ballot(self):
            assert vote([3, 3], own_ballot=1, n=4, counts_own_ballot=True) == 1

        def test_when_left_out_makes_her_favourite_the_better_bet(self):
            assert vote([3, 3], own_ballot=1, n=4, counts_own_ballot=False) == 0

    class TestSmoothing:
        def test_is_the_papers_one_per_candidate_under_plurality_for_any_m(self):
            # m = 3: the poll adds 1 per alternative (prior_votes = 3, not 4), and that decides her vote
            own_utilities, plurality = (
                np.array([1.0, 0.5, 0.0]),
                rules.ballot_classes("plurality", 3),
            )
            assert (
                vote([1, 2], own_ballot=2, n=7, own_utilities=own_utilities, classes=plurality) == 1
            )

    class TestRounding:
        @pytest.mark.parametrize("scale", [1, 1e6], ids=["range 1", "range 10^6"])
        def test_keeps_her_ballot_on_a_tie_lost_to_rounding(self, scale):
            # ballots 0 and 1 both give 2/3, but 0 comes out one rounding step higher; the
            # tolerance grows with her utility range
            own_utilities = OWN_UTILITIES * scale
            assert vote([1, 2], 1, n=4, counts_own_ballot=False, own_utilities=own_utilities) == 1

        def test_does_not_make_a_tied_ballot_better(self):
            # ballots 0 and 1 both elect her favourite with probability exactly 3/10, but in
            # floating point 0.1 + 0.2 > 0.3
            splits = np.array([[1, 0, 0, 2, 2, 0], [0, 2, 0, 0, 2, 1], [1, 2, 1, 2, 0, 2]])
            borda = rules.ballot_classes("borda", 3)
            scenarios = partial(
                given_splits, splits=splits, scenario_weights=np.array([0.1, 0.2, 0.3])
            )
            favourite = np.array([1.0, 0.0, 0.0])
            assert (
                vote(
                    [],
                    own_ballot=1,
                    n=1,
                    scenarios=scenarios,
                    own_utilities=favourite,
                    classes=borda,
                )
                == 1
            )

    def test_counts_the_switch_threshold_as_a_share_of_her_utility_range(self):
        # the compromise above gains her 1/3 of her utility range for certain
        assert vote([2, 2, 2, 1, 1], own_ballot=0, n=6, switch_threshold=0.3) == 1
        assert vote([2, 2, 2, 1, 1], own_ballot=0, n=6, switch_threshold=0.34) == 0

    class TestMemo:
        def test_reuses_the_outcomes_of_the_same_view_without_new_samples(self):
            rng, memo = np.random.default_rng(0), {}
            scenarios = partial(voter.sampled, scenario_count=50, rng=rng)
            vote([3] * 5, own_ballot=0, n=10, scenarios=scenarios, memo=memo)
            state = rng.bit_generator.state
            vote([3] * 5, own_ballot=0, n=10, scenarios=scenarios, memo=memo)
            assert rng.bit_generator.state == state and len(memo) == 1

        def test_computes_a_new_view_afresh(self):
            memo = {}
            vote([3] * 5, own_ballot=0, n=10, memo=memo)
            vote([0] * 5, own_ballot=0, n=10, memo=memo)
            assert len(memo) == 2


class TestTlVote:
    TIES = pytest.mark.parametrize(
        "tie_break, weighs_near_ties", [("lex", True), ("random", True), ("lex", False)]
    )

    def tl(self, seen_ballots, tie_break="lex", weighs_near_ties=True, n=10, switch_threshold=0.0):
        return voter.tl_vote(
            np.array(seen_ballots),
            0,
            OWN_UTILITIES,
            0,
            voter_settings=voter.VoterSettings(n, True, 1.0, switch_threshold, tie_break),
            weighs_near_ties=weighs_near_ties,
        )

    @TIES
    def test_compromises_when_her_favourite_cannot_win(self, tie_break, weighs_near_ties):
        # four seen for 2 and four for 1, her favourite 0 nowhere: she backs 1 over 2
        assert self.tl([2, 2, 2, 2, 1, 1, 1, 1, -1], tie_break, weighs_near_ties) == 1

    @TIES
    def test_keeps_her_truthful_vote_when_her_favourite_leads(self, tie_break, weighs_near_ties):
        assert self.tl([0, 0, 0, 0, 2, 2, 2, 1, -1], tie_break, weighs_near_ties) == 0

    def test_under_lex_ties_counts_her_favourite_one_vote_behind_as_a_chance(self):
        # with 0 one vote behind 1, her vote makes a tie that 0 wins on index: that near tie
        # keeps her on 0, while ties alone send her to 1
        seen_ballots = [1, 1, 1, 3, -1, 1, -1, 1, 3]
        assert self.tl(seen_ballots) == 0 and self.tl(seen_ballots, weighs_near_ties=False) == 1

    def test_expects_the_other_n_minus_1_voters_to_vote_like_her_poll(self):
        # nine other voters keep her on 0; eleven, in an election of twelve, make her switch
        seen_ballots = [1, 1, 1, 1, 1, 2, 2, 2, 3]
        assert self.tl(seen_ballots, n=10) == 0 and self.tl(seen_ballots, n=12) == 1

    def test_under_random_ties_weighs_each_pivot_half(self):
        # the compromise gains her about 1% of her utility range under random ties
        seen_ballots = [2, 2, 2, 2, 1, 1, 1, 1, -1]
        assert self.tl(seen_ballots, "random", switch_threshold=0.009) == 1
        assert self.tl(seen_ballots, "random", switch_threshold=0.011) == 0


class TestScenarios:
    def test_exact_splits_are_the_individual_votes_grouped(self):
        p = np.array([0.5, 0.3, 0.2])
        counts, scenario_weights = voter.exact(4, p)
        brute: dict[tuple[int, ...], float] = {}
        for votes in itertools.product(range(3), repeat=4):
            key = tuple(np.bincount(votes, minlength=3).tolist())
            brute[key] = brute.get(key, 0.0) + float(np.prod(p[list(votes)]))
        splits = dict(zip(map(tuple, counts.tolist()), scenario_weights.tolist(), strict=True))
        assert splits == pytest.approx(brute)

    def test_exact_gives_a_class_nobody_votes_no_splits_but_keeps_the_rest(self):
        counts, scenario_weights = voter.exact(3, np.array([0.5, 0.5, 0.0, 0.0]))
        assert scenario_weights.sum() == pytest.approx(1.0)
        assert scenario_weights[counts[:, 2:].sum(axis=1) > 0].max() == 0.0

    def test_sampled_splits_average_to_the_exact_mean(self):
        p = np.array([0.4, 0.3, 0.2, 0.1])
        counts, scenario_weights = voter.exact(6, p)
        draws, equal = sampled(200_000)(6, p)
        assert equal @ draws == pytest.approx(scenario_weights @ counts, abs=0.02)

    def test_exact_refuses_too_many_splits(self):
        with pytest.raises(ValueError, match="sampled voter"):
            voter.exact(100, np.full(24, 1 / 24))


class TestLastViewMemo:
    @pytest.fixture
    def calls_and_memo(self):
        calls = []
        return calls, voter.LastViewMemo(partial(record_vote, calls))

    def test_reuses_her_last_vote_when_her_view_repeats(self, calls_and_memo):
        calls, memo = calls_and_memo
        first = memo(np.array([1, -1, 2]), 0)
        assert memo(np.array([1, -1, 2]), 0) == first and len(calls) == 1

    @pytest.mark.parametrize(
        "seen_ballots, own_ballot", [([1, 2, 2], 0), ([1, -1, 2], 1)], ids=["seen", "own"]
    )
    def test_votes_afresh_when_her_view_changes(self, calls_and_memo, seen_ballots, own_ballot):
        calls, memo = calls_and_memo
        memo(np.array([1, -1, 2]), 0)
        assert memo(np.array(seen_ballots), own_ballot) == 2 and len(calls) == 2

    def test_remembers_only_her_last_view(self, calls_and_memo):
        calls, memo = calls_and_memo
        for seen_ballots in ([1, -1, 2], [1, 2, 2], [1, -1, 2]):
            memo(np.array(seen_ballots), 0)
        assert len(calls) == 3
