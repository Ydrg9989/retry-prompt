"""The rows of the released tables on hand-made records (retry_prompt.tables)."""

import math
from dataclasses import replace

import pandas as pd
import pytest

from retry_prompt.attempts import Attempt, attempt_id
from retry_prompt.grading import VERIFIER_VERSION
from retry_prompt.problems import AnswerSpace, Item
from retry_prompt.tables import (
    ATTEMPTS,
    RETRIES,
    attempt_row,
    attempt_weight,
    attempts_table,
    continued,
    first_attempt_row,
    gives_original_answer,
    gives_other_problems_answer,
    mentions_after_redirect,
    names,
    parquet_bytes,
    released_answer,
    retries_table,
    retry_row,
    revised,
    searchable,
    share_giving,
    value_is_correct,
)

SUM = Item(item_id="sum", benchmark="aime", source_id="7", problem="What is 2 + 2?", gold="4",
           answer_space=AnswerSpace(kind="integer"), license="none")  # fmt: skip
CHOICE = Item(item_id="choice", benchmark="gpqa", source_id="1", problem="Which?", gold="b",
              answer_space=AnswerSpace(kind="mc", options=["c", "a", "b"]), license="none")  # fmt: skip


def first(sample_idx, correct, outcome=None, truncated=False, closed=True, **other):
    return {"request_id": "r", "sample_idx": sample_idx, "benchmark": "aime", "correct": correct,
            "revised_outcome": outcome or ("gold" if correct else "other"), "truncated": truncated,
            "reasoning_closed": closed} | other  # fmt: skip


def test_the_revised_state_of_each_first_attempt():
    rows = [first(0, True), first(1, False), first(2, False, "none", truncated=True),
            first(3, False, closed=False), first(4, False), first(5, False, "none")]  # fmt: skip
    now = revised({"sum": rows}, "s.think")
    assert list(now) == [attempt_id("s.think", "r", i) for i in range(6)]
    # one of six is correct: for it none of the five others is (level 1); for a wrong one, one of five (level 2)
    assert now[attempt_id("s.think", "r", 0)] == {
        "item_id": "sum", "Z": 1, "p_hat_cf": 0.0, "bin": 1, "n_first_attempts": 1,
    }  # fmt: skip
    # two wrong attempts are eligible: finished, and with a readable answer
    assert now[attempt_id("s.think", "r", 1)] == {
        "item_id": "sum", "Z": 0, "p_hat_cf": 0.2, "bin": 2, "n_first_attempts": 2,
    }  # fmt: skip
    assert {now[attempt_id("s.think", "r", i)]["n_first_attempts"] for i in (2, 3, 4, 5)} == {2}
    # the levels: more than 1/8, 3/8, 5/8, 7/8 of the others correct
    for n_correct, level in ((1, 1), (2, 2), (4, 3), (6, 4), (8, 5)):
        rows = [first(i, i < n_correct) for i in range(9)]
        assert revised({"sum": rows}, "s")[attempt_id("s", "r", 8)]["bin"] == level, n_correct


def test_an_attempts_weight():
    now = {"Z": 0, "n_first_attempts": 2}
    assert attempt_weight(now, False, 1.5, "a") == 3.0
    assert math.isnan(attempt_weight(now, True, 1.5, "a"))  # the revised grader changed its grade
    assert math.isnan(attempt_weight({"Z": 1, "n_first_attempts": 0}, False, 1.5, "a"))
    for broken, weight in (({"Z": 0, "n_first_attempts": 0}, 1.5), (now, 0.0), (now, float("nan"))):
        with pytest.raises(ValueError, match="attempt a: no eligible first attempt of its correctness"):
            attempt_weight(broken, False, weight, "attempt a")


def test_the_retry_that_a_continuation_or_a_rerun_replaces():
    assert continued("stageD/E27", {"sample_idx": 1}) == (None, None, None)
    new = {"source_store": "stageC/E20", "source_request_id": "q", "source_sample_idx": 0, "sample_idx": 3}
    assert continued("anything", new) == ("stageC/E20", "q", 0)
    old = {"core_request_id": "q", "core_sample_idx": 1, "e19b_mode": "continuation", "sample_idx": 0}
    assert continued("stageC/E19b", old) == ("carry_core", "q", 1)
    assert continued("stageC/E19b", {"core_request_id": "q", "e19b_mode": "rerun", "sample_idx": 1}) == (
        "carry_core", "q", 1,
    )  # fmt: skip
    close = {"source_request_id": "q", "source_sample_idx": 1, "sample_idx": 0}
    assert continued("stageC/close", close | {"close_source": "core"}) == ("carry_core", "q", 1)
    assert continued("stageC/close", close | {"close_source": "E20"}) == ("stageC/E20", "q", 1)
    # another store's record with a field of that name is no continuation (the 27B retries hold core_request_id)
    assert continued("stageC/E25", {"core_request_id": "q", "sample_idx": 0}) == (None, None, None)


def test_the_released_answer():
    assert released_answer(SUM, "\\boxed{5}", "5", "x") == "5"
    assert (
        released_answer(SUM, "no answer", None, "x") is None
        and released_answer(CHOICE, "", None, "x") is None
    )
    assert released_answer(CHOICE, "Answer: B", "a", "x") == "B"  # the letter, not the option's text
    with pytest.raises(ValueError, match="retry x: letter B does not give the graded option"):
        released_answer(CHOICE, "Answer: B", "c", "retry x")
    with pytest.raises(ValueError, match="letter None does not give the graded option"):
        released_answer(CHOICE, "It is a.", "a", "x")


RECORD = {
    "request_id": "q", "sample_idx": 1, "item_id": "sum", "benchmark": "aime", "kind": "integer", "attempt_id": "a1",
    "carried_correct": False, "w": "5", "sel_weight": 1.5, "carrier": "trace", "carrier_effective": "trace",
    "frame": "neutral", "placement": "user", "condition_id": "c", "final_text": "\\boxed{4}", "truncated": False,
    "reasoning_closed": True, "finish_reason": "stop", "n_prompt_tokens": 40, "n_output_tokens": 9,
}  # fmt: skip
NOW = {"item_id": "sum", "Z": 0, "p_hat_cf": 0.25, "bin": 2, "n_first_attempts": 2}


def grade(answer, outcome, correct):
    return {"parsed_answer": answer, "category": outcome, "correct": correct, "verifier": VERIFIER_VERSION}


def test_a_released_retry():
    row = retry_row("carry_core", "s.think", RECORD, grade("4", "gold", True), SUM, NOW, (128, 1000))
    assert row == {
        "source": "carry_core", "model_mode": "s.think", "item_id": "sum", "benchmark": "aime", "family": "math",
        "attempt_id": "a1", "parent_attempt_id": "a1", "edit_type": "none", "Z": 0, "Z_selection": 0, "bin": 2,
        "p_hat_cf": 0.25, "sel_weight": 1.5, "w_nat": 3.0, "carrier": "trace", "carrier_effective": "trace",
        "frame": "neutral", "placement": "user", "condition_id": "c", "round": 1, "request_id": "q", "sample_idx": 1,
        "replaces_source": None, "replaces_request_id": None, "replaces_sample_idx": None, "Y": 1,
        "category": "gold", "answer": "4", "truncated": 0, "reasoning_closed": True, "finish_reason": "stop",
        "n_prompt_tokens": 40, "n_output_tokens": 9, "max_tokens": 128, "max_model_len": 1000,
    }  # fmt: skip
    assert list(row) == list(RETRIES)
    # a later record holds its own cap, window and round; an edited copy names the attempt it was made from; a
    # continuation counts the tokens written before it and names the retry it continues
    later = RECORD | {"max_tokens": 64, "max_model_len": 500, "round": 3, "edit_type": "conclusion_removed",
                      "parent_attempt_id": "a0", "n_output_tokens_total": 30, "source_store": "carry_core",
                      "source_request_id": "q0", "source_sample_idx": 0, "truncated": True}  # fmt: skip
    row = retry_row("stageD/E37", "s.think", later, grade("7", "other", False), SUM, NOW, (128, 1000))
    assert (row["max_tokens"], row["max_model_len"], row["round"], row["n_output_tokens"]) == (64, 500, 3, 30)
    assert (row["edit_type"], row["parent_attempt_id"], row["attempt_id"]) == (
        "conclusion_removed",
        "a0",
        "a1",
    )
    assert (row["replaces_source"], row["replaces_request_id"], row["replaces_sample_idx"]) == (
        "carry_core",
        "q0",
        0,
    )
    assert (row["Y"], row["category"], row["answer"], row["truncated"]) == (0, "other", "7", 1)
    # a correct attempt at selection that the revised grader calls wrong keeps its row without a weight
    relabelled = retry_row(
        "carry_core", "s", RECORD | {"carried_correct": True}, grade("4", "gold", True), SUM, NOW, (1, 1)
    )
    assert (relabelled["Z"], relabelled["Z_selection"]) == (0, 1) and math.isnan(relabelled["w_nat"])
    # in the chat history the full attempt is shown as its final response, whatever the record of 30 Sep says
    turn = RECORD | {"placement": "assistant_turn"}
    assert (
        retry_row("carry_place", "s", turn, grade("4", "gold", True), SUM, NOW, (1, 1))["carrier_effective"]
        == "final_only"
    )
    kept = turn | {"carrier": "pt_final_note", "carrier_effective": "pt_final_note"}
    assert (
        retry_row("stageC/E20", "s", kept, grade("4", "gold", True), SUM, NOW, (1, 1))["carrier_effective"]
        == "pt_final_note"
    )
    native = RECORD | {"placement": "native"}
    assert (
        retry_row("carry_place", "s", native, grade("4", "gold", True), SUM, NOW, (1, 1))["carrier_effective"]
        == "trace"
    )
    # records of the first runs have no selection weight field in the planning stage: one
    bare = {k: v for k, v in RECORD.items() if k != "sel_weight"}
    assert retry_row("carry_core", "s", bare, grade("4", "gold", True), SUM, NOW, (1, 1))["w_nat"] == 2.0


def test_the_retry_table():
    rows = [
        retry_row(
            "carry_core", "s", RECORD | {"sample_idx": i}, grade("4", "gold", True), SUM, NOW, (128, 1000)
        )
        for i in (1, 0)
    ]
    table = retries_table(pd.DataFrame(rows))
    assert list(table.columns) == list(RETRIES.values()) and table.sample_idx.tolist() == [0, 1]
    assert table.dtypes[["attempt_correct", "retry_correct", "truncated"]].tolist() == [bool, bool, bool]
    assert table.replaces_sample_idx.isna().all() and str(table.replaces_sample_idx.dtype) == "Int64"
    assert table.answer.dtype == object and table.replaces_source.dtype == object
    with pytest.raises(ValueError, match="1 retries twice"):
        retries_table(pd.DataFrame([rows[0], rows[0]]))
    assert table.index.tolist() == [0, 1]
    # the file holds the columns only, whatever the frame's index
    assert parquet_bytes(table)[:4] == b"PAR1" and parquet_bytes(table.set_axis([5, 9])) == parquet_bytes(
        table
    )


def test_a_released_first_attempt():
    row = first(2, False, n_output_tokens=9, final_response=" \\boxed{5}\n", reasoning="I add.\n", revised_answer="5",
                correct_at_selection=False, outcome_at_selection="other")  # fmt: skip
    released = first_attempt_row("s.think", SUM, row, False, len)
    assert released == {
        "setting": "s.think", "problem_id": "sum", "benchmark": "aime", "family": "math",
        "attempt_id": attempt_id("s.think", "r", 2), "request_id": "r", "sample_idx": 2, "answer": "5",
        "correct": False, "outcome": "other", "correct_at_selection": False, "outcome_at_selection": "other",
        "truncated": False, "reasoning_closed": True, "n_output_tokens": 9, "sampled": "wrong",
        "reasoning_tokens": 6, "final_response_tokens": 9,
    }  # fmt: skip
    unsampled = first_attempt_row("s.think", SUM, row, None, len)
    assert (unsampled["sampled"], unsampled["reasoning_tokens"], unsampled["final_response_tokens"]) == (
        None,
    ) * 3
    plain = first_attempt_row(
        "s.nothink", SUM, row | {"reasoning": None, "correct_at_selection": True}, True, len
    )
    assert (plain["sampled"], plain["reasoning_tokens"], plain["final_response_tokens"]) == (
        "correct",
        None,
        9,
    )
    with pytest.raises(ValueError, match="of s.think: sampled as correct=True, graded False"):
        first_attempt_row("s.think", SUM, row, True, len)


def test_a_released_attempt_and_the_attempt_table():
    wrong = Attempt("a1", "sum", "aime", "s.think", "r", 0, "T", "F", "5", False, False, 0.5, 3, 1.5)
    row = attempt_row(wrong, SUM, NOW)
    assert row == {
        "setting": "s.think", "attempt_id": "a1", "problem_id": "sum", "benchmark": "aime", "family": "math",
        "correct": False, "correct_at_selection": False, "level": 2, "p_hat_cf": 0.25, "selection_weight": 1.5,
        "attempt_weight": 3.0, "n_first_attempts": 2,
    }  # fmt: skip
    regraded = attempt_row(
        Attempt("a2", "sum", "aime", "s.think", "r", 1, "T", "F", "4", True, False, 0.5, 3), SUM, NOW
    )
    assert math.isnan(regraded["attempt_weight"]) and regraded["n_first_attempts"] is None
    firsts = pd.DataFrame([
        {"setting": "s.think", "attempt_id": "a1", "answer": "5", "reasoning_tokens": 6, "final_response_tokens": 9, "sampled": "wrong"},
        {"setting": "s.think", "attempt_id": "a2", "answer": "4", "reasoning_tokens": None, "final_response_tokens": 3, "sampled": "correct"},
        {"setting": "s.think", "attempt_id": "a3", "answer": "9", "reasoning_tokens": None, "final_response_tokens": None, "sampled": None},
    ])  # fmt: skip
    judge = pd.DataFrame([{"setting": "s.think", "attempt_id": "a1", "judge": "reject"}])
    table = attempts_table(pd.DataFrame([regraded, row]), firsts, judge)
    assert list(table.columns) == ATTEMPTS and table.attempt_id.tolist() == ["a1", "a2"]
    assert table.judge.tolist()[0] == "reject" and pd.isna(table.judge.tolist()[1])
    assert table.n_first_attempts.tolist()[0] == 2 and pd.isna(table.n_first_attempts.tolist()[1])
    assert str(table.reasoning_tokens.dtype) == "Int64" and table.answer.tolist() == ["5", "4"]
    with pytest.raises(ValueError, match="judged attempts that were not sampled: a9"):
        attempts_table(
            pd.DataFrame([row]),
            firsts,
            pd.DataFrame([{"setting": "s.think", "attempt_id": "a9", "judge": "accept"}]),
        )


# ---- what the paper reads from texts -------------------------------------------------------------------------------
LONG = Item(item_id="long", benchmark="gpqa", source_id="2", problem="Which?", gold="the red one",
            answer_space=AnswerSpace(kind="mc", options=["the red one", "the blue ball", "a"]), license="none")  # fmt: skip
PUZZLE = Item(item_id="puzzle", benchmark="kk", source_id="3", problem="Who?", gold="{}",
              answer_space=AnswerSpace(kind="puzzle"), license="none")  # fmt: skip


def test_whether_a_text_names_an_answer():
    # math: as a standalone number, not inside a longer one
    assert names("So x = 12, then 3.", SUM, "12") is True
    assert names("So x = 120, or 1.12, or 12.5.", SUM, "12") is False
    assert names(None, SUM, "12") is False
    # an answer of one character is not tested, nor a missing one, nor a puzzle's
    assert names("It is 4.", SUM, "4") is None and names("It is 4.", SUM, None) is None
    assert names("{}", PUZZLE, "{}") is None
    assert (searchable(SUM, "12"), searchable(SUM, "4"), searchable(SUM, ""), searchable(PUZZLE, "a long answer")) == (
        True, False, False, False,
    )  # fmt: skip
    # multiple choice: the option's text of at least eight characters, white space and case aside
    assert names("I pick The  Blue\nBall here.", LONG, "the blue ball") is True
    assert names("I pick the red one.", LONG, "the blue ball") is False
    assert (
        names("a", LONG, "a") is None and searchable(LONG, "the red ") is False
    )  # seven characters without the space
    assert searchable(LONG, "the  red  one") is True
    assert searchable(LONG, "red ball") is True and searchable(LONG, "red bal") is False  # eight characters


def test_a_math_statement_whose_value_is_correct():
    assert value_is_correct(SUM, "x=4") is True and value_is_correct(SUM, "\\max S=4.") is True
    assert value_is_correct(SUM, "\\text{The sum is }4") is True
    assert value_is_correct(SUM, "\\displaystyle x = 4 \\approx 4.0") is True
    assert value_is_correct(SUM, "x=5") is False
    # a plain value is the grader's business; other answer types are not read
    assert value_is_correct(SUM, "4") is False and value_is_correct(SUM, None) is False
    assert value_is_correct(SUM, "x=") is False
    assert value_is_correct(LONG, "x=the red one") is False


def test_the_share_of_retries_giving_an_answer():
    assert share_giving(SUM, ["5", "6", None, "5.0"], "5") == 0.5
    assert share_giving(SUM, ["6"], "5") == 0.0
    assert share_giving(SUM, [], "5") is None and share_giving(SUM, ["5"], None) is None


def test_mentions_of_the_answer_left_after_its_conclusion_was_replaced():
    wrong = Attempt("a1", "sum", "aime", "s.think", "r", 0, "Add: 12. Then 12 again, not 120.",
                    "So 12 it is.\nThe answer is \\boxed{12}.", "12", False, False, 0.5, 3)  # fmt: skip
    # two in the reasoning, one in the final response outside the boxed conclusion
    assert mentions_after_redirect(SUM, wrong) == 3
    # mentions right before and right after the conclusion count; the boxed one does not
    around = "12\\boxed{12}12"
    assert mentions_after_redirect(SUM, replace(wrong, reasoning=None, final_response=around)) == 2
    assert mentions_after_redirect(SUM, replace(wrong, reasoning=None, final_response="\\boxed{12}")) == 0
    assert mentions_after_redirect(SUM, replace(wrong, reasoning=None)) == 1
    # not counted: an answer of one character or written as a statement, no conclusion, another answer type
    assert mentions_after_redirect(SUM, replace(wrong, answer="1")) is None
    assert mentions_after_redirect(SUM, replace(wrong, answer="x=12")) is None
    assert mentions_after_redirect(SUM, replace(wrong, final_response="So 12 it is.")) is None
    assert (
        mentions_after_redirect(LONG, replace(wrong, answer="the red one", final_response="Answer: A"))
        is None
    )


def test_whether_a_retry_gives_another_problems_answer():
    assert gives_other_problems_answer(SUM, "7.0", None, "7") is True
    assert gives_other_problems_answer(SUM, "8", None, "7") is False
    assert gives_other_problems_answer(SUM, None, None, "7") is False
    # multiple choice: by the letter of the other problem's answer, whatever its text
    assert gives_other_problems_answer(LONG, "the blue ball", "B", "something else") is True
    assert gives_other_problems_answer(LONG, "the blue ball", "A", "the blue ball") is False
    assert gives_other_problems_answer(LONG, None, "B", "x") is False
    assert gives_other_problems_answer(PUZZLE, "{}", None, "{}") is None


def test_whether_a_retry_gives_the_original_answer():
    def gives(parsed, correct=False, shown="6", original="5"):
        return gives_original_answer(SUM, {"parsed_answer": parsed, "correct": correct}, shown, original)

    assert gives("5") is True and gives("5.0") is True
    assert gives("6") is False  # the conclusion it was shown
    assert gives("7") is False and gives(None) is False
    assert gives("4", correct=True, original="4") is False  # a correct retry does not count
    assert gives("5", original=None) is False
    assert gives("5", shown="5") is False
