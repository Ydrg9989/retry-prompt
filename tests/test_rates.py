"""Rates and differences on a hand-worked table, and one registered result (retry_prompt.rates)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from retry_prompt.rates import (
    bootstrap,
    budget_of_full,
    capped,
    draws,
    equal_budgets,
    equivalent,
    estimate,
    holm,
    resample,
    reweighted_to,
    with_replacements,
)

COLUMNS = ["setting", "problem_id", "attempt_id", "attempt_correct", "attempt_correct_at_selection",
           "attempt_weight", "condition_shown", "retry_correct", "outcome"]  # fmt: skip
# Each attempt has two retries per condition X and Y. Retry outcomes: gold (correct), w (the attempt's wrong answer
# again), other (another answer), none (no answer).
ROWS = [
    (
        "a",
        "p1",
        "a1",
        False,
        False,
        2.0,
        "X",
        True,
        "gold",
    ),  # wrong attempt, weight 2: X fixes 1/2, repeats 1/2
    ("a", "p1", "a1", False, False, 2.0, "X", False, "w"),
    ("a", "p1", "a1", False, False, 2.0, "Y", False, "w"),  # Y fixes 0
    ("a", "p1", "a1", False, False, 2.0, "Y", False, "other"),
    (
        "a",
        "p2",
        "a2",
        False,
        False,
        1.0,
        "X",
        True,
        "gold",
    ),  # wrong attempt, weight 1: X fixes 1, Y fixes 1/2
    ("a", "p2", "a2", False, False, 1.0, "X", True, "gold"),
    ("a", "p2", "a2", False, False, 1.0, "Y", True, "gold"),
    ("a", "p2", "a2", False, False, 1.0, "Y", False, "none"),
    ("b", "p1", "b1", False, False, 1.0, "X", False, "other"),  # wrong attempt of the second setting: fixes 0
    ("b", "p1", "b1", False, False, 1.0, "X", False, "none"),
    ("b", "p1", "b1", False, False, 1.0, "Y", False, "other"),
    ("b", "p1", "b1", False, False, 1.0, "Y", False, "other"),
    ("a", "p2", "c1", True, True, 3.0, "X", True, "gold"),  # correct attempt: X breaks 1/2, Y breaks 0
    ("a", "p2", "c1", True, True, 3.0, "X", False, "other"),
    ("a", "p2", "c1", True, True, 3.0, "Y", True, "gold"),
    ("a", "p2", "c1", True, True, 3.0, "Y", True, "gold"),
    ("a", "p3", "r1", True, False, np.nan, "X", False, "other"),  # re-labelled after sampling: in no rate
    ("a", "p3", "r1", True, False, np.nan, "X", False, "other"),
]
RETRIES = pd.DataFrame(ROWS, columns=COLUMNS)
RELEASED = Path(__file__).resolve().parents[1] / "data" / "release" / "retries.parquet"
THINKING = ["qwen35_9b.think", "gemma4_26b.think", "gptoss_20b.high", "olmo3_7b_think.think"]


# setting b has one problem, so most resamples leave it empty (0/0); only the estimates are checked here
@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_fix_rate_under_each_weighting():
    assert estimate(RETRIES, "fix", "X")["estimate"] == 0.5  # (2 * 1/2 + 1 * 1 + 1 * 0) / 4
    assert (
        estimate(RETRIES, "fix", "X", weighting="every attempt once")["estimate"] == 0.5
    )  # (1/2 + 1 + 0) / 3
    # the mean of the settings' estimates (paper, Appendix B): a gives (2 * 1/2 + 1 * 1) / 3 with its attempt
    # weights, b gives 0
    assert estimate(RETRIES, "fix", "X", weighting="every setting once")["estimate"] == pytest.approx(1 / 3)


def test_every_setting_once_resamples_problems_shared_by_the_settings():
    # settings a and b both have problems p1 and p2; a: 1 (weight 1) and 0 (weight 3), b: 0 and 1 (weights 1)
    values, weights = np.array([1.0, 0.0, 0.0, 1.0]), np.array([1.0, 3.0, 1.0, 1.0])
    problems, settings = np.array(["p1", "p2", "p1", "p2"]), np.array(["a", "a", "b", "b"])
    result = bootstrap(values, problems, weights, settings)
    assert result["estimate"] == 0.375  # (1/4 + 1/2) / 2
    # a resample is p1 twice (a 1, b 0: 0.5), p2 twice (a 0, b 1: 0.5) or both (0.375 again), each setting's mean
    # taken within the resample; one weighted mean over all four values would give 0.75, 0.25 and 0.375 instead
    assert (result["lo95"], result["hi95"]) == (0.375, 0.5)


def test_repeat_and_break_rates():
    assert estimate(RETRIES, "repeat", "X")["estimate"] == 0.25  # (2 * 1/2 + 1 * 0 + 1 * 0) / 4
    # the re-labelled attempt r1 would make it (3 * 1/2 + 1) / 4 under equal weights; it is left out
    result = estimate(RETRIES, "break", "X")
    assert (result["estimate"], result["attempts"]) == (0.5, 1)


def test_difference_is_taken_attempt_by_attempt():
    result = estimate(RETRIES, "fix", "X", minus="Y")
    assert result["estimate"] == 0.375  # (2 * 1/2 + 1 * 1/2 + 1 * 0) / 4
    assert (result["attempts"], result["problems"]) == (3, 2)  # a1 and b1 share problem p1
    assert estimate(RETRIES, "break", "X", minus="Y")["estimate"] == 0.5


def test_unknown_weighting_is_an_error():
    with pytest.raises(ValueError, match="every model"):
        estimate(RETRIES, "fix", "X", weighting="every model")


def test_bootstrap_of_constant_values_and_its_p_value():
    result = bootstrap(np.array([0.5, 0.5, 0.5]), np.array(["p1", "p1", "p2"]), np.ones(3))
    assert [result[k] for k in ("lo95", "hi95", "lo90", "hi90")] == [0.5] * 4
    assert result["p"] == 1 / 2000  # every resample is above zero: the floor of one in 2,000
    assert bootstrap(np.zeros(4), np.array(["p1", "p2", "p3", "p4"]), np.ones(4))["p"] == 1.0


def test_bootstrap_interval_covers_the_spread_of_problem_means():
    # two problems with means 0 and 1: a resample mean is k/2 for k problems of mean 1 among 2 draws
    result = bootstrap(np.array([0.0, 1.0]), np.array(["p1", "p2"]), np.ones(2))
    assert result["estimate"] == 0.5 and (result["lo95"], result["hi95"]) == (0.0, 1.0)


def test_equal_budgets_regrade_retries_that_wrote_past_the_full_attempts_budget():
    columns = ["attempt_id", "condition_shown", "max_tokens", "max_model_len", "n_prompt_tokens", "n_output_tokens",
               "retry_correct", "outcome"]  # fmt: skip
    retries = pd.DataFrame([
        ("a1", "full", 100, 1000, 950, 50, False, "w"),  # budget min(100, 1000 - 950) = 50
        ("a1", "short", 100, 1000, 10, 50, True, "gold"),  # 50 tokens: within the budget, keeps its grade
        ("a1", "short", 100, 1000, 10, 51, True, "gold"),  # 51 tokens: would have been cut, so no answer
        ("a1", "other", 100, 1000, 10, 99, False, "w"),  # another condition is left alone
        ("a2", "full", 100, 1000, 500, 100, False, "w"),  # budget min(100, 500) = 100
        ("a2", "short", 100, 1000, 10, 99, False, "w"),
        ("a3", "short", 100, 1000, 10, 99, True, "gold"),  # no full request: nothing to compare with
    ], columns=columns)  # fmt: skip
    budget = budget_of_full(retries, "short", full="full")
    np.testing.assert_array_equal(budget, [np.nan, 50, 50, np.nan, np.nan, 100, np.nan])
    scored = equal_budgets(retries, "short", full="full")
    assert scored.outcome.tolist() == ["w", "gold", "none", "w", "w", "w", "gold"]
    assert scored.retry_correct.tolist() == [False, True, False, False, False, False, True]
    assert retries.outcome[2] == "gold"  # the input is not changed


def test_capped_scores_retries_past_the_cap_as_no_answer():
    retries = pd.DataFrame({"n_output_tokens": [4096, 4097, 10], "retry_correct": [True, True, False],
                            "outcome": ["gold", "gold", "w"]})  # fmt: skip
    scored = capped(retries, 4096)  # 4,096 tokens fit a 4,096-token cap; 4,097 do not
    assert scored.outcome.tolist() == ["gold", "none", "w"]
    assert scored.retry_correct.tolist() == [True, False, False]


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")  # resamples without p1 and p2 give 0/0
def test_quantities_drawn_over_one_universe_share_their_draws():
    universe = pd.Index(["p1", "p2", "p3"])
    one, ones = resample(np.array([1.0, 0.0]), np.array(["p1", "p2"]), np.ones(2), universe=universe)
    two, twos = resample(np.array([1.0, 0.0]), np.array(["p2", "p3"]), np.ones(2), universe=universe)
    assert (one, two) == (0.5, 0.5)
    # the first is 1 exactly in the resamples without p2; there the second, which is positive only with p2, must be
    # 0 or undefined. Drawn independently, it would often be positive.
    no_p2 = ones == 1
    assert no_p2.any() and np.all((twos[no_p2] == 0) | np.isnan(twos[no_p2]))
    with pytest.raises(ValueError, match="p4"):  # the message names the problem outside, not the first one
        resample(np.array([1.0, 1.0]), np.array(["p1", "p4"]), np.ones(2), universe=universe)


def test_draws_give_the_rate_and_its_resamples():
    point, boots = draws(RETRIES[RETRIES.setting == "a"], "fix", "X", pd.Index(["p1", "p2"]))
    assert point == pytest.approx(2 / 3)  # a1: 1/2 with weight 2, a2: 1 with weight 1
    assert boots.shape == (2000,) and set(np.round(boots, 6)) <= {0.5, round(2 / 3, 6), 1.0}


def test_breaks_split_into_no_answer_and_another_answer():
    # the correct attempt c1 under X: one retry keeps the answer, one moves to another; under Y both keep it
    assert estimate(RETRIES, "another answer", "X")["estimate"] == 0.5
    assert estimate(RETRIES, "no answer", "X")["estimate"] == 0.0
    retries = RETRIES.assign(outcome=RETRIES.outcome.replace({"other": "none"}))
    assert estimate(retries, "no answer", "X")["estimate"] == 0.5


def test_draws_with_other_weights():
    weights = pd.Series({"a1": 0.0, "a2": 1.0, "b1": 1.0, "c1": 1.0, "r1": 1.0})
    point, _ = draws(RETRIES, "fix", "X", pd.Index(["p1", "p2"]), weights=weights)
    assert point == 0.5  # a1 left out: (1 * 1 + 1 * 0) / 2
    with pytest.raises(ValueError, match="b1"):
        draws(RETRIES, "fix", "X", pd.Index(["p1", "p2"]), weights=weights.drop("b1"))


def test_draws_of_a_difference_follow_the_attempts_that_have_both():
    point, boots = draws(RETRIES, "fix", "X", pd.Index(["p1", "p2"]), minus="Y")
    assert point == estimate(RETRIES, "fix", "X", minus="Y")["estimate"] == 0.375
    assert boots.shape == (2000,)


def test_with_replacements_puts_a_continued_retry_in_place_of_the_stored_one():
    columns = ["source", "request_id", "sample_idx", "attempt_id", "retry_correct", "outcome", "n_output_tokens",
               "replaces_source", "replaces_request_id", "replaces_sample_idx"]  # fmt: skip
    retries = pd.DataFrame([
        ("run", "q1", 0, "a1", False, "none", 100, None, None, None),  # stopped inside its reasoning
        ("run", "q1", 1, "a1", True, "gold", 90, None, None, None),
        ("other", "q1", 0, "a9", False, "none", 100, None, None, None),  # same request id in another run
        ("close", "c1", 0, "a1", True, "gold", 120, "run", "q1", 0),  # its continuation after the close marker
    ], columns=columns).astype({"replaces_sample_idx": "Int64"})  # fmt: skip
    out = with_replacements(retries, "close")
    assert out.source.tolist() == ["run", "run", "other"]
    assert out.outcome.tolist() == ["gold", "gold", "none"] and out.retry_correct.tolist() == [
        True,
        True,
        False,
    ]
    assert out.n_output_tokens.tolist() == [120, 90, 100] and out.request_id.tolist() == ["q1", "q1", "q1"]
    missing = pd.DataFrame([("close", "c2", 0, "a2", True, "gold", 50, "run", "q2", 0)], columns=columns)
    with pytest.raises(ValueError, match="q2"):  # the message names the missing retry, not the first one
        with_replacements(pd.concat([retries, missing.astype({"replaces_sample_idx": "Int64"})]), "close")


def test_reweighting_matches_the_population_within_setting_and_level():
    columns = ["setting", "level", "attempt_id", "attempt_weight"]
    sample = pd.DataFrame([("s", 1, "a1", 1.0), ("s", 1, "a1", 1.0), ("s", 2, "a2", 1.0), ("s", 2, "a3", 2.0)],
                          columns=columns)  # a1 has two retries; it counts once in the totals  # fmt: skip
    population = pd.DataFrame([("s", 1, "p1", 3.0), ("s", 1, "p4", 1.0), ("s", 2, "p2", 1.0), ("s", 2, "p3", 2.0),
                               ("s", 2, "p3", 2.0)], columns=columns)  # fmt: skip
    # level 1: the sample weighs 1, all attempts 4, so a1 weighs 4; level 2: 3 and 3, unchanged
    assert reweighted_to(sample, population).attempt_weight.tolist() == [4.0, 4.0, 1.0, 2.0]
    assert sample.attempt_weight.tolist() == [1.0, 1.0, 1.0, 2.0]


def test_holm():
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.03})
    assert holm(p).to_dict() == pytest.approx(
        {"a": 0.03, "b": 0.06, "c": 0.06}
    )  # 3 * .01; 2 * .03; max(.06, .04)
    assert holm(pd.Series([0.5, 0.6])).tolist() == [1.0, 1.0]


def test_equivalence_margins():
    assert equivalent({"lo90": -0.049, "hi90": 0.03}, "fix")
    assert not equivalent({"lo90": -0.049, "hi90": 0.03}, "break")
    assert equivalent({"lo90": -0.019, "hi90": 0.01}, "break")
    assert not equivalent({"lo90": -0.06, "hi90": 0.01}, "fix")  # both ends must lie inside
    # strictly inside, as in the registered analysis: an end on the margin is not equivalent
    assert not equivalent({"lo90": -0.05, "hi90": 0.0}, "fix")
    assert not equivalent({"lo90": 0.0, "hi90": 0.05}, "fix")


def test_registered_comparison_from_the_released_table():
    """The central comparison (P2) as registered, from data/release/retries.parquet (scripts/export_tables.py). The
    expected values are those the analysis of October 2026 computed and froze before the code was rewritten."""
    retries = pd.read_parquet(RELEASED)
    thinking = retries[(retries.source == "carry_core") & retries.setting.isin(THINKING)]
    result = estimate(thinking, "fix", "trace_verdict", minus="final_verdict")
    assert [result[k] for k in ("estimate", "lo95", "hi95", "lo90", "hi90", "p", "attempts", "problems")] == [
        -0.18626399755604742, -0.21513345735876993, -0.15955773273601923, -0.21036507317779277,
        -0.16275804717879203, 0.0005, 977, 548,
    ]  # fmt: skip
    once = estimate(thinking, "fix", "trace_verdict", minus="final_verdict", weighting="every attempt once")
    assert (once["estimate"], once["lo95"], once["hi95"]) == (-0.3075742067553736, -0.33601949966181865,
                                                              -0.2777177335243305)  # fmt: skip
    # every setting once: as frozen in October 2026 (P2, thinking settings)
    macro = estimate(thinking, "fix", "trace_verdict", minus="final_verdict", weighting="every setting once")
    assert [macro[k] for k in ("estimate", "lo95", "hi95", "lo90", "hi90")] == pytest.approx([
        -0.19626486651796865, -0.22804010543236589, -0.16662668900101338, -0.2227759567074615, -0.1715191835694497,
    ], abs=1e-12)  # fmt: skip
