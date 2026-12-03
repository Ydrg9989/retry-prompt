"""The judge's prompt and the reading of its verdict (retry_prompt.verifiers)."""

from retry_prompt.problems import AnswerSpace, Item
from retry_prompt.verifiers import judge_prompt, verdict

SUM = Item(item_id="sum", benchmark="aime", source_id="7", problem="What is 2 + 2?", gold="4",
           answer_space=AnswerSpace(kind="integer"), license="none")  # fmt: skip
CHOICE = Item(item_id="choice", benchmark="gpqa", source_id="1", problem="Which?", gold="b",
              answer_space=AnswerSpace(kind="mc", options=["c", "a", "b"]), license="none")  # fmt: skip


def test_the_judge_sees_the_problem_and_the_final_response_only():
    prompt = judge_prompt(SUM, "So \\boxed{5}.")
    assert prompt.messages == [
        {"role": "system", "content": "You are a careful expert grader of solutions to math, science and logic problems."},
        {"role": "user", "content": (
            "Here is a problem and the final response of a solution attempt. You are not given a reference answer."
            "\n\nProblem:\nWhat is 2 + 2?\n\nFinal response of the attempt:\n<final_response>\nSo \\boxed{5}.\n"
            "</final_response>\n\nDecide whether the final answer of this attempt is correct. End your reply with "
            'one line, either "Verdict: CORRECT" or "Verdict: INCORRECT".'
        )},
    ]  # fmt: skip
    assert (prompt.present, prompt.absent) == (["What is 2 + 2?", "So \\boxed{5}."], [])
    # a multiple-choice problem with its lettered options
    assert (
        "Problem:\nWhich?\n\nA. c\nB. a\nC. b\n\nFinal response"
        in judge_prompt(CHOICE, "Answer: B").messages[1]["content"]
    )


def test_the_last_verdict_line_counts():
    assert verdict("It adds up.\nVerdict: CORRECT") == "CORRECT"
    assert verdict("Verdict: CORRECT, no: the sum is 4.\nVerdict: INCORRECT") == "INCORRECT"
    assert verdict("**Verdict:** INCORRECT") == "INCORRECT"  # asterisks around either word
    assert verdict("Verdict - INCORRECT") is None and verdict("verdict: incorrect") is None
    assert verdict("Verdict: **INCORRECT**") == "INCORRECT" and verdict("Verdict:CORRECT.") == "CORRECT"
    assert verdict("Verdict: CORRECTNESS is unclear") is None
    assert verdict("The answer is wrong.") is None and verdict("") is None and verdict(None) is None
