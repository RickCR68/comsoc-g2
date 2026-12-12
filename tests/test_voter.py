import itertools

import numpy as np
import pytest

from wnv import profiles, rules, voter

UTIL = np.array([1.0, 2 / 3, 1 / 3, 0.0])  # Borda utilities of the ranking 0 > 1 > 2 > 3
PLURALITY = rules.ballot_classes("plurality", 4)


def vote(
    seen,
    own,
    n,
    scenarios=voter.exact,
    smoothing=1.0,
    include_self=True,
    switch_threshold=0.0,
    util=UTIL,
    classes=PLURALITY,
):
    return voter.best_response(
        np.array(seen, dtype=int),
        own,
        util,
        classes,
        cost=classes.swaps(profiles.from_utilities(util[None]))[0],
        include_self=include_self,
        smoothing=smoothing,
        switch_threshold=switch_threshold,
        outcomes=voter.outcomes(classes, n, "lex", scenarios),
    )


def sampled(samples, seed=0):
    return voter.sampled(samples, np.random.default_rng(seed))


BOTH = pytest.mark.parametrize("scenarios", [voter.exact, sampled(200)], ids=["exact", "sampled"])


class TestPoll:
    def test_counts_the_ballots_she_has_seen_and_optionally_her_own(self):
        seen = np.array([2, -1, 2, 0])
        assert voter.poll(seen, 1, 4, include_self=True).tolist() == [1, 1, 2, 0]
        assert voter.poll(seen, 1, 4, include_self=False).tolist() == [1, 0, 2, 0]


class TestChoose:
    def test_keeps_the_fallback_unless_another_is_strictly_better(self):
        assert voter.choose(np.array([1.0, 3.0, 3.0]), fallback=2) == 2

    def test_otherwise_takes_the_first_best(self):
        assert voter.choose(np.array([1.0, 3.0, 3.0]), fallback=0) == 1

    def test_treats_scores_within_atol_as_equal(self):
        scores = np.array([0.3, 0.1 + 0.2])  # 0.30000000000000004
        assert voter.choose(scores, fallback=0) == 1
        assert voter.choose(scores, fallback=0, atol=1e-12) == 0
        assert voter.choose(np.array([0.1 + 0.2, 0.3, 1.0]), fallback=2, atol=1e-12) == 2

    def test_among_the_best_takes_the_lowest_cost(self):
        assert voter.choose(np.array([3.0, 1.0, 3.0]), fallback=1, cost=np.array([2, 0, 1])) == 2

    def test_switches_only_for_a_gain_above_the_threshold(self):
        assert voter.choose(np.array([1.0, 3.0, 3.5]), fallback=1, threshold=0.4) == 2
        assert voter.choose(np.array([1.0, 3.0, 3.5]), fallback=1, threshold=0.5) == 1


class TestOutcomeMatrix:
    def test_gives_who_wins_for_each_of_her_ballots(self):
        # nobody unseen, seen: three for 2, two for 1 (the compromise case)
        Q = voter.outcome_matrix(
            np.array([0, 2, 3, 0]), np.full(4, 0.25), PLURALITY, 0, "lex", voter.exact
        )
        assert Q.tolist() == [[0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0]]


class TestBestResponse:
    @BOTH
    def test_compromises_when_her_favourite_cannot_win(self, scenarios):
        # everyone else seen: three for 2, two for 1; voting 1 ties it 3-3 and 1 wins on index
        assert vote([2, 2, 2, 1, 1], own=0, n=6, scenarios=scenarios) == 1

    @BOTH
    def test_keeps_her_ballot_when_nothing_she_does_matters(self, scenarios):
        assert vote([3] * 9, own=0, n=10, scenarios=scenarios) == 0
        assert vote([3] * 9, own=2, n=10, scenarios=scenarios) == 2

    def test_votes_for_her_favourite_when_the_others_are_unpredictable(self):
        # nobody seen, huge smoothing: the others vote almost uniformly at random
        assert vote([-1] * 9, own=0, n=10, smoothing=1e6) == 0

    @BOTH
    def test_among_equally_good_ballots_takes_the_fewest_swaps_from_her_truth(self, scenarios):
        # truth 3 > 1 > 0 > 2; all seen, two each for 1 and 2: ballots 0, 1 and 3 all elect 1
        util = np.array([1 / 3, 2 / 3, 0.0, 1.0])
        assert vote([1, 1, 2, 2], own=2, n=5, scenarios=scenarios, util=util) == 3

    class TestHerOwnBallotInThePoll:
        def test_pulls_the_unseen_voter_towards_it(self):
            # seen two votes for 3, she votes 1: counting her ballot makes the unseen voter
            # likelier to vote 1, so 1 can beat 3; without it, her favourite is the better bet
            assert vote([3, 3], own=1, n=4, include_self=True) == 1
            assert vote([3, 3], own=1, n=4, include_self=False) == 0

    class TestSmoothing:
        def test_is_the_papers_one_per_candidate_under_plurality_for_any_m(self):
            # m = 3: the poll adds 1 per candidate (kappa = 3, not 4), and that decides her vote
            util, plurality = np.array([1.0, 0.5, 0.0]), rules.ballot_classes("plurality", 3)
            assert vote([1, 2], own=2, n=7, util=util, classes=plurality) == 1

    class TestRounding:
        def test_keeps_her_ballot_on_a_tie_lost_to_rounding(self):
            # ballots 0 and 1 both give 2/3, but 0 comes out one rounding step higher
            assert vote([1, 2], own=1, n=4, include_self=False) == 1

        def test_does_not_make_a_tied_ballot_better(self):
            # ballots 0 and 1 both elect her favourite with probability exactly 3/10, but in
            # floating point 0.1 + 0.2 > 0.3
            splits = np.array([[1, 0, 0, 2, 2, 0], [0, 2, 0, 0, 2, 1], [1, 2, 1, 2, 0, 2]])
            borda = rules.ballot_classes("borda", 3)

            def scenarios(unseen, p):
                return splits, np.array([0.1, 0.2, 0.3])

            favourite = np.array([1.0, 0.0, 0.0])
            assert vote([], own=1, n=1, scenarios=scenarios, util=favourite, classes=borda) == 1

    class TestSwitchThreshold:
        def test_above_her_gain_keeps_her_ballot(self):
            # the compromise above gains her 1/3 of her utility range for certain
            assert vote([2, 2, 2, 1, 1], own=0, n=6, switch_threshold=0.3) == 1
            assert vote([2, 2, 2, 1, 1], own=0, n=6, switch_threshold=0.34) == 0


class TestMemoised:
    def test_reuses_the_outcomes_of_the_same_view_without_new_samples(self):
        rng = np.random.default_rng(0)
        outcomes = voter.memoised(voter.outcomes(PLURALITY, 10, "lex", voter.sampled(50, rng)))
        observed, p = np.array([0, 0, 0, 5]), np.full(4, 0.25)
        first = outcomes(observed, p)
        state = rng.bit_generator.state
        assert outcomes(observed, p) is first
        assert rng.bit_generator.state == state

    def test_computes_a_new_view_afresh(self):
        outcomes = voter.memoised(voter.outcomes(PLURALITY, 10, "lex", voter.exact))
        p = np.full(4, 0.25)
        assert outcomes(np.array([0, 0, 0, 5]), p) is not outcomes(np.array([5, 0, 0, 0]), p)


class TestScenarios:
    def test_exact_splits_are_the_individual_votes_grouped(self):
        p = np.array([0.5, 0.3, 0.2])
        counts, weights = voter.exact(4, p)
        brute: dict[tuple[int, ...], float] = {}
        for votes in itertools.product(range(3), repeat=4):
            key = tuple(np.bincount(votes, minlength=3).tolist())
            brute[key] = brute.get(key, 0.0) + float(np.prod(p[list(votes)]))
        splits = dict(zip(map(tuple, counts.tolist()), weights.tolist(), strict=True))
        assert splits == pytest.approx(brute)

    def test_sampled_splits_average_to_the_exact_mean(self):
        p = np.array([0.4, 0.3, 0.2, 0.1])
        counts, weights = voter.exact(6, p)
        draws, equal = sampled(200_000)(6, p)
        assert equal @ draws == pytest.approx(weights @ counts, abs=0.02)

    def test_exact_refuses_too_many_splits(self):
        with pytest.raises(ValueError, match="sampled voter"):
            voter.exact(100, np.full(24, 1 / 24))


class TestTlVote:
    TIES = pytest.mark.parametrize(
        "tie_break, weighs_near_ties", [("lex", True), ("random", True), ("lex", False)]
    )

    def tl(self, seen, tie_break, weighs_near_ties):
        return voter.tl_vote(
            np.array(seen),
            0,
            UTIL[[0, 1, 2]],
            0,
            n=10,
            include_self=True,
            smoothing=1.0,
            switch_threshold=0.0,
            tie_break=tie_break,
            weighs_near_ties=weighs_near_ties,
        )

    @TIES
    def test_compromises_when_her_favourite_cannot_win(self, tie_break, weighs_near_ties):
        # four seen for 2 and four for 1, her favourite 0 nowhere: she backs 1 over 2
        assert self.tl([2, 2, 2, 2, 1, 1, 1, 1, -1], tie_break, weighs_near_ties) == 1

    @TIES
    def test_keeps_her_truthful_vote_when_her_favourite_leads(self, tie_break, weighs_near_ties):
        assert self.tl([0, 0, 0, 0, 2, 2, 2, 1, -1], tie_break, weighs_near_ties) == 0
