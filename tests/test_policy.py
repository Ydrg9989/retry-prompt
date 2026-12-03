"""Accuracy after a retry, break-even shares and the two-retry rules on hand-worked values (retry_prompt.policy)."""

import numpy as np
import pandas as pd
import pytest

from retry_prompt.policy import accuracy, break_even, fixed_by_round, two_retries, vote_rejects


def test_accuracy_after_one_retry():
    # three in four attempts judged incorrect are wrong: 0.75 * 0.2 fixed + 0.25 * (1 - 0.1) kept
    assert accuracy(0.2, 0.1, 0.25) == pytest.approx(0.375)
    assert accuracy(0.2, 0.1, 0.0) == 0.2 and accuracy(0.2, 0.1, 1.0) == pytest.approx(0.9)
    assert accuracy(np.array([0.2, 0.4]), np.array([0.1, 0.3]), 0.5).tolist() == pytest.approx([0.55, 0.55])


def test_break_even_share():
    # X fixes 10 points more and breaks 10 points more than Y: equal at q = 0.1 / (0.1 + 0.1)
    assert break_even(0.3, 0.2, 0.2, 0.1) == pytest.approx(0.5)
    assert accuracy(0.3, 0.2, 0.5) == pytest.approx(accuracy(0.2, 0.1, 0.5))
    # 6 points more fixes for 2 points more breaks: X leads until q = 6 / 8
    assert break_even(0.26, 0.12, 0.20, 0.10) == pytest.approx(0.75)


COLUMNS = ["setting", "problem_id", "attempt_id", "attempt_correct", "attempt_correct_at_selection",
           "attempt_weight", "condition_shown", "sample_idx", "retry_correct", "outcome", "n_output_tokens"]  # fmt: skip


def frame(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def test_two_retry_rules_average_both_orders():
    retries = frame([
        # a1: the first retry repeats the wrong answer (100 tokens), the second fixes it (50 tokens)
        ("s", "p1", "a1", False, False, 2.0, "X", 0, False, "w", 100),
        ("s", "p1", "a1", False, False, 2.0, "X", 1, True, "gold", 50),
        # a2: another wrong answer (30 tokens), then the wrong answer again (40 tokens)
        ("s", "p2", "a2", False, False, 1.0, "X", 0, False, "other", 30),
        ("s", "p2", "a2", False, False, 1.0, "X", 1, False, "w", 40),
        # a3: the first retry fixes it (20 tokens), the second gives another wrong answer (60 tokens)
        ("s", "p4", "a3", False, False, 1.0, "X", 0, True, "gold", 20),
        ("s", "p4", "a3", False, False, 1.0, "X", 1, False, "other", 60),
        ("s", "p2", "a2", False, False, 1.0, "Y", 0, True, "gold", 9),  # another condition
        ("s", "p2", "a2", False, False, 1.0, "Y", 1, True, "gold", 9),
        ("s", "p3", "c1", True, True, 1.0, "X", 0, True, "gold", 9),  # a correct attempt
        ("s", "p3", "c1", True, True, 1.0, "X", 1, True, "gold", 9),
    ])  # fmt: skip
    rules = two_retries(retries, "X")
    assert rules.index.get_level_values("attempt_id").tolist() == ["a1", "a2", "a3"]
    a1, a2 = rules.loc[("s", "p1", "a1")], rules.loc[("s", "p2", "a2")]
    assert (a1.one, a1.one_tokens, a1.weight) == (0.5, 75.0, 2.0)
    # a second retry when the first repeats: order (1st, 2nd) repeats, then fixes with 150 tokens; order (2nd, 1st)
    # fixes at once with 50 tokens
    assert (a1.after_repeat, a1.after_repeat_tokens) == (1.0, 100.0)
    # a second retry when the first is wrong: the same here, since a1's wrong retry is a repeat
    assert (a1.after_wrong, a1.after_wrong_tokens) == (1.0, 100.0)
    # a2, order (1st, 2nd): another answer, so no second retry after a repeat (30 tokens); order (2nd, 1st): a
    # repeat, so the other retry follows (70 tokens). Both retries are wrong, so after a wrong one always 70.
    assert (a2.one, a2.after_repeat, a2.after_repeat_tokens) == (0.0, 0.0, 50.0)
    assert (a2.after_wrong, a2.after_wrong_tokens) == (0.0, 70.0)
    # a3: no repeat, so never a second retry after one (20 or 60 tokens); after a wrong one: right at once (20),
    # or wrong first and then right (60 + 20)
    a3 = rules.loc[("s", "p4", "a3")]
    assert (a3.one, a3.after_repeat, a3.after_repeat_tokens) == (0.5, 0.5, 40.0)
    assert (a3.after_wrong, a3.after_wrong_tokens) == (1.0, 50.0)


def test_two_retry_rules_need_two_retries():
    retries = frame([("s", "p1", "a1", False, False, 1.0, "X", 0, True, "gold", 5)])
    with pytest.raises(ValueError, match="a1"):
        two_retries(retries, "X")


def votes(rows):
    return pd.DataFrame(rows, columns=["setting", "problem_id", "attempt_id", "key"])


def test_vote_of_the_settings_own_other_attempts():
    first = votes([
        ("s", "p", "a1", "gold"), ("s", "p", "a2", "gold"), ("s", "p", "a3", "7"),
        ("s", "p", "a4", "7"), ("s", "p", "a5", "9"),
    ])  # fmt: skip
    rejected = vote_rejects(first, across_settings=False)
    # a1's votes: gold 1, 7 2, 9 1 -> 7 wins, a1 rejected; a3's votes: gold 2, 7 1 -> rejected; a5's votes: gold 2,
    # 7 2 -> a tie without 9, rejected. No attempt is the single most frequent answer of the others here.
    assert rejected.to_dict() == {"a1": True, "a2": True, "a3": True, "a4": True, "a5": True}
    first = votes(
        [("s", "p", "a1", "gold"), ("s", "p", "a2", "gold"), ("s", "p", "a3", "gold"), ("s", "p", "a4", "7")]
    )
    # a1's votes: gold 2, 7 1 -> accepted; a4's votes: gold 3 -> rejected
    assert vote_rejects(first, across_settings=False).to_dict() == {
        "a1": False,
        "a2": False,
        "a3": False,
        "a4": True,
    }
    # one vote and no rival answer is a plurality
    first = votes([("s", "p", "a1", "gold"), ("s", "p", "a2", "gold")])
    assert vote_rejects(first, across_settings=False).to_dict() == {"a1": False, "a2": False}


def test_vote_of_the_other_settings():
    first = votes([
        ("s", "p", "a1", "7"), ("s", "p", "a2", "7"),  # s's own answers do not vote for each other
        ("t", "p", "b1", "gold"), ("t", "p", "b2", "7"), ("u", "p", "c1", "7"), ("u", "q", "c2", "9"),
    ])  # fmt: skip
    rejected = vote_rejects(first, across_settings=True)
    # a1: votes of t and u at p are gold 1, 7 2 -> accepted; b1: s and u give 7 three times -> rejected;
    # b2 and c1: 7 three times, gold once -> accepted; c2 at q has no votes -> rejected
    assert rejected.to_dict() == {"a1": False, "a2": False, "b1": True, "b2": False, "c1": False, "c2": True}


def test_fixed_by_round_keeps_the_first_fix_and_stops_at_a_missing_retry():
    chains = pd.DataFrame(
        {"y1": [1.0, 0.0, 0.0, 0.0], "y2": [np.nan, 1.0, 0.0, np.nan], "y3": [np.nan, np.nan, 1.0, 1.0]}
    )
    fixed = fixed_by_round(chains, 3)
    np.testing.assert_array_equal(fixed.fixed_1, [1, 0, 0, 0])
    np.testing.assert_array_equal(fixed.fixed_2, [1, 1, 0, np.nan])  # the 4th chain lacks its second retry
    np.testing.assert_array_equal(fixed.fixed_3, [1, 1, 1, np.nan])
