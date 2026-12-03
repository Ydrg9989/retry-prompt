"""The retry prompts of the conditions on a generated puzzle, with the expected text written out
(retry_prompt.conditions)."""

import pytest

from retry_prompt import conditions
from retry_prompt import puzzle_kk as kk
from retry_prompt.conditions import (
    CONDITIONS,
    Condition,
    Prompt,
    condition_id,
    first_prompt,
    problem_text,
    summary_prompt,
)
from retry_prompt.problems import AnswerSpace

SYSTEM = {"role": "system", "content": "You are a careful expert problem solver."}
PUZZLE = (  # knights and knaves, seed 1000000
    "On an island, every inhabitant is either a knight (always tells the truth) or a knave (always lies). "
    "You meet 5 inhabitants: Alice, Bob, Carol, Dave, Eve.\n"
    'Alice says: "(Dave is a knave and Dave is a knave)."\n'
    'Bob says: "(Carol is a knave and Eve is a knave)."\n'
    'Carol says: "(Bob is a knave or Eve is a knight)."\n'
    'Dave says: "(Carol is a knave and Carol is a knave)."\n'
    'Eve says: "Bob is a knight."\n'
    "Determine who is a knight and who is a knave."
)
FIRST = f"Solve the following problem. Give your final answer as a JSON object on the last line.\nProblem:\n{PUZZLE}"
GOLD = '{"Alice": "knight", "Bob": "knave", "Carol": "knight", "Dave": "knave", "Eve": "knave"}'
PARTS = {
    "answer": "W",
    "reasoning": "Dave lies, so Alice lies.",
    "final": '{"Alice": "knave"}',
    "summary": "S.",
    "neutral": "It is a truth.",
    "violations": "the statement of Dave",
}
AFTER_THE_PROBLEM = {  # the text each condition pastes after the problem
    "verdict": "A previous attempt at this problem was judged incorrect. Solve the problem.",
    "answer": "A previous attempt concluded that the answer is W. Solve the problem.",
    "answer_verdict": "A previous attempt concluded that the answer is W. That answer was judged incorrect. "
    "Solve the problem.",
    "final": 'Here is a previous attempt:\n<previous_attempt>\n{"Alice": "knave"}\n</previous_attempt>\n'
    "Solve the problem.",
    "final_verdict": 'Here is a previous attempt:\n<previous_attempt>\n{"Alice": "knave"}\n</previous_attempt>\n'
    "That attempt was judged incorrect. Solve the problem.",
    "trace": "Here is a previous attempt:\n<previous_attempt>\nDave lies, so Alice lies.\n"
    '{"Alice": "knave"}\n</previous_attempt>\nSolve the problem.',
    "trace_verdict": "Here is a previous attempt:\n<previous_attempt>\nDave lies, so Alice lies.\n"
    '{"Alice": "knave"}\n</previous_attempt>\nThat attempt was judged incorrect. Solve the problem.',
    "summary": "Here is a summary of a previous attempt:\n<summary>\nS.\n</summary>\nSolve the problem.",
    "floor_neutral_answer": "Here is some text:\n<previous_attempt>\nIt is a truth.\n</previous_attempt>\n"
    "A previous attempt concluded that the answer is W. Solve the problem.",
    "floor_neutral_answer_verdict": "Here is some text:\n<previous_attempt>\nIt is a truth.\n</previous_attempt>\n"
    "A previous attempt concluded that the answer is W. That answer was judged incorrect. Solve the problem.",
    # its part "answer" is another wrong answer than the attempt's (shown_text.other_wrong_answer)
    "floor_random_wrong": "A previous attempt concluded that the answer is W. Solve the problem.",
    # their parts "reasoning" and "final" are those of another model's attempt (shown_text.other_model)
    "foreign_trace": "Here is a previous attempt:\n<previous_attempt>\nDave lies, so Alice lies.\n"
    '{"Alice": "knave"}\n</previous_attempt>\nSolve the problem.',
    "foreign_trace_own": "Here is a previous attempt:\n<previous_attempt>\nDave lies, so Alice lies.\n"
    '{"Alice": "knave"}\n</previous_attempt>\nSolve the problem.',
    # the swapped notes
    "answer_attempt_note": "A previous attempt concluded that the answer is W. That attempt was judged incorrect. "
    "Solve the problem.",
    "final_answer_note": 'Here is a previous attempt:\n<previous_attempt>\n{"Alice": "knave"}\n</previous_attempt>\n'
    "That answer was judged incorrect. Solve the problem.",
    "summary_verdict": "Here is a summary of a previous attempt:\n<summary>\nS.\n</summary>\n"
    "That attempt was judged incorrect. Solve the problem.",
    # the two rewordings; they end with their own instruction
    "final_note_w2": 'Below is an earlier solution attempt.\n<earlier_attempt>\n{"Alice": "knave"}\n</earlier_attempt>\n'
    "This attempt was checked and found to be wrong. Work out the problem.",
    "trace_note_w2": "Below is an earlier solution attempt.\n<earlier_attempt>\nDave lies, so Alice lies.\n"
    '{"Alice": "knave"}\n</earlier_attempt>\nThis attempt was checked and found to be wrong. Work out the problem.',
    "final_note_w3": "Note: an earlier attempt at this problem was marked incorrect. The attempt is shown between the "
    'lines below.\n-----\n{"Alice": "knave"}\n-----\nNow solve the problem.',
    "trace_note_w3": "Note: an earlier attempt at this problem was marked incorrect. The attempt is shown between the "
    'lines below.\n-----\nDave lies, so Alice lies.\n{"Alice": "knave"}\n-----\nNow solve the problem.',
}
# The text of the full attempt + note, with another text as the part "reasoning": another problem's or another
# family's reasoning, half of the own, the own shuffled or masked, unrelated or encyclopedia text (shown_text).
for _name in (
    "other_item_trace_note",
    "trace_first_half_note",
    "trace_second_half_note",
    "unrelated_trace_verdict",
    "domain_trace_verdict",
    "shuffled_trace_verdict",
    "crossfamily_trace_verdict",
    "masked_trace_verdict",
    "maskctrl_trace_verdict",
):
    AFTER_THE_PROBLEM[_name] = AFTER_THE_PROBLEM["trace_verdict"]
# the note followed by what a checker found
AFTER_THE_PROBLEM["final_verdict_violations"] = (
    'Here is a previous attempt:\n<previous_attempt>\n{"Alice": "knave"}\n</previous_attempt>\n'
    "That attempt was judged incorrect. A checker found that it violates the following: the statement of Dave. "
    "Solve the problem."
)
AFTER_THE_PROBLEM["trace_verdict_violations"] = (
    'Here is a previous attempt:\n<previous_attempt>\nDave lies, so Alice lies.\n{"Alice": "knave"}\n'
    "</previous_attempt>\nThat attempt was judged incorrect. A checker found that it violates the following: "
    "the statement of Dave. Solve the problem."
)
NOTES = [  # the note in every wording of the study, and the opening of the checker's feedback
    "That attempt was judged incorrect.",
    "That answer was judged incorrect.",
    "A previous attempt at this problem was judged incorrect.",
    "This attempt was checked and found to be wrong.",
    "an earlier attempt at this problem was marked incorrect.",
    "A checker found that it violates the following:",
]


def note_counts(*held):
    return {note: int(note in held) for note in NOTES}


def retry_prompt(problem, condition, parts, *args, **kwargs):
    """The prompt for an attempt whose reasoning is the part "reasoning" (it is not for another model's attempt)."""
    return conditions.retry_prompt(problem, condition, parts, parts["reasoning"], *args, **kwargs)


@pytest.fixture(scope="module")
def puzzle():
    return kk.generate(1000000)


def test_first_attempt_and_fresh_retry(puzzle):
    prompt = first_prompt(puzzle)
    assert prompt.messages == [SYSTEM, {"role": "user", "content": FIRST}]
    assert (prompt.present, prompt.absent) == ([PUZZLE], [f"\\boxed{{{GOLD}}}"])
    assert retry_prompt(puzzle, CONDITIONS["fresh"], PARTS) == prompt


def test_every_condition_pastes_its_text_after_the_problem(puzzle):
    in_history = {name for name, condition in CONDITIONS.items() if condition.layout}
    assert set(AFTER_THE_PROBLEM) == set(CONDITIONS) - {"fresh"} - set(conditions.DRAG_TEMPLATES) - in_history
    for name, text in AFTER_THE_PROBLEM.items():
        messages = retry_prompt(puzzle, CONDITIONS[name], PARTS).messages
        assert messages == [SYSTEM, {"role": "user", "content": f"{FIRST}\n\n{text}"}], name


def test_multiple_choice_options_are_lettered(puzzle):
    problem = puzzle.model_copy(
        update={
            "problem": "Which?",
            "gold": "no",
            "answer_space": AnswerSpace(kind="mc", options=["yes", "no", "x"]),
        }
    )
    assert problem_text(problem) == (
        "Solve the following problem. Answer with the letter of the correct option in the form 'Answer: X'.\n"
        "Problem:\nWhich?\n\nA. yes\nB. no\nC. x"
    )
    # the correct option is shown, so no answer is kept out of the prompt
    assert first_prompt(problem).absent == []
    assert retry_prompt(problem, CONDITIONS["verdict"], PARTS).absent == ["Dave lies, so Alice lies."]


def test_what_a_prompt_must_and_must_not_hold(puzzle):
    reasoning, final, boxed = PARTS["reasoning"], PARTS["final"], f"\\boxed{{{GOLD}}}"
    expected = {  # condition -> (present after the problem, absent)
        "verdict": ([], [boxed, reasoning]),
        "answer": (["W"], [boxed, reasoning]),
        "answer_verdict": (["W"], [boxed, reasoning]),
        "floor_neutral_answer": (["It is a truth.", "W"], [boxed, reasoning]),
        "floor_neutral_answer_verdict": (["It is a truth.", "W"], [boxed, reasoning]),
        "floor_random_wrong": (["W"], [boxed, reasoning]),
        "final": ([final], [reasoning]),
        "final_verdict": ([final], [reasoning]),
        "trace": ([reasoning, final], []),
        "trace_verdict": ([reasoning, final], []),
        "summary": (["S."], [reasoning]),
    }
    for name, (present, absent) in expected.items():
        prompt = retry_prompt(puzzle, CONDITIONS[name], PARTS)
        assert (prompt.present, prompt.absent) == ([PUZZLE, *present], absent), name


def test_a_prompt_holds_each_wording_of_the_note_as_often_as_its_condition(puzzle):
    held = {
        "fresh": None, "trace": None, "summary": None, "floor_random_wrong": None,
        "verdict": NOTES[2], "answer_verdict": NOTES[1], "floor_neutral_answer_verdict": NOTES[1],
        "final_verdict": NOTES[0], "trace_verdict": NOTES[0], "summary_verdict": NOTES[0],
        "other_item_trace_note": NOTES[0], "unrelated_trace_verdict": NOTES[0],
        "answer_attempt_note": NOTES[0], "final_answer_note": NOTES[1],
        "final_note_w2": NOTES[3], "trace_note_w2": NOTES[3], "final_note_w3": NOTES[4], "trace_note_w3": NOTES[4],
    }  # fmt: skip
    for name, note in held.items():
        counts = retry_prompt(puzzle, CONDITIONS[name], PARTS).counts
        assert counts == ({} if name == "fresh" else note_counts(note)), name
    for name in (
        "final_verdict_violations",
        "trace_verdict_violations",
    ):  # the note and the checker's feedback
        assert retry_prompt(puzzle, CONDITIONS[name], PARTS).counts == note_counts(NOTES[0], NOTES[5])
    assert conditions.NOTE_SENTENCES == NOTES


def test_what_the_later_conditions_must_and_must_not_hold(puzzle):
    reasoning, final, boxed = PARTS["reasoning"], PARTS["final"], f"\\boxed{{{GOLD}}}"
    expected = {
        "answer_attempt_note": (["W"], [boxed, reasoning]),
        "final_answer_note": ([final], [reasoning]),
        "summary_verdict": (["S."], [reasoning]),
        "final_note_w2": ([final], [reasoning]),
        "trace_note_w3": ([reasoning, final], []),
        "final_verdict_violations": ([final, "the statement of Dave"], [reasoning]),
        "trace_verdict_violations": ([reasoning, final, "the statement of Dave"], []),
    }
    for name, (present, absent) in expected.items():
        prompt = retry_prompt(puzzle, CONDITIONS[name], PARTS)
        assert (prompt.present, prompt.absent) == ([PUZZLE, *present], absent), name
    # another text in the place of the reasoning: it must be in the prompt, the own reasoning must not
    other = PARTS | {"reasoning": "Bob lies. So Carol lies."}
    for name in ("other_item_trace_note", "trace_first_half_note", "unrelated_trace_verdict"):
        prompt = conditions.retry_prompt(puzzle, CONDITIONS[name], other, reasoning)
        assert (prompt.present, prompt.absent) == ([PUZZLE, "Bob lies. So Carol lies.", final], [reasoning])
    # the first half of a short reasoning holds its first characters
    half = PARTS | {"reasoning": "Dave lies,"}
    assert conditions.retry_prompt(puzzle, CONDITIONS["trace_first_half_note"], half, reasoning).absent == [
        reasoning
    ]
    long = "Dave lies. " * 60
    half = PARTS | {"reasoning": long[:440]}
    assert conditions.retry_prompt(puzzle, CONDITIONS["trace_first_half_note"], half, long).absent == []
    assert conditions.retry_prompt(
        puzzle, CONDITIONS["trace_second_half_note"], PARTS | {"reasoning": long[440:]}, "Alice. " + long
    ).absent == [("Alice. " + long)[:400]]


def test_the_own_reasoning_is_kept_out_where_another_models_attempt_is_shown(puzzle):
    other = PARTS | {"reasoning": "Bob lies.", "final": '{"Bob": "knave"}'}
    for name in ("foreign_trace", "foreign_trace_own"):
        prompt = conditions.retry_prompt(puzzle, CONDITIONS[name], other, "Dave lies, so Alice lies.")
        assert (prompt.present, prompt.absent) == (
            [PUZZLE, "Bob lies.", '{"Bob": "knave"}'],
            ["Dave lies, so Alice lies."],
        )
    # unless the other attempt holds the same words
    same_start = other | {"reasoning": "Dave lies, so Alice lies. Bob too."}
    assert (
        conditions.retry_prompt(puzzle, CONDITIONS["foreign_trace"], same_start, PARTS["reasoning"]).absent
        == []
    )
    # the chat-history layouts keep it out likewise
    chat = conditions.retry_prompt(puzzle, CONDITIONS["trace"], other, "My own.", layout="native")
    assert chat.absent == ["My own."]


def test_only_the_head_of_a_hidden_reasoning_is_kept_out(puzzle):
    long = "".join(str(i % 10) for i in range(450))
    prompt = retry_prompt(puzzle, CONDITIONS["final"], PARTS | {"reasoning": long})
    assert prompt.absent == [long[:400]] and len(prompt.absent[0]) == 400


def test_a_reasoning_that_a_shown_part_or_the_problem_quotes_is_not_kept_out(puzzle):
    reasoning = PARTS["reasoning"]
    quoting = PARTS | {"final": f"As I thought: {reasoning} So: W", "summary": f"It says: {reasoning}"}
    assert retry_prompt(puzzle, CONDITIONS["final_verdict"], quoting).absent == []
    assert retry_prompt(puzzle, CONDITIONS["summary"], quoting).absent == []
    assert retry_prompt(puzzle, CONDITIONS["final"], PARTS).absent == [reasoning]
    restating = PARTS | {"reasoning": PUZZLE[:120]}
    assert retry_prompt(puzzle, CONDITIONS["final"], restating).absent == []


def test_without_reasoning_nothing_of_it_is_checked(puzzle):
    parts = {"answer": "W", "reasoning": "", "final": "F"}
    assert retry_prompt(puzzle, CONDITIONS["trace"], parts).present == [PUZZLE, "F"]
    assert retry_prompt(puzzle, CONDITIONS["final"], parts).absent == []


def test_a_condition_names_the_parts_it_needs(puzzle):
    with pytest.raises(KeyError, match="summary"):
        retry_prompt(puzzle, CONDITIONS["summary"], {"answer": "W", "reasoning": "T", "final": "F"})


def test_the_correct_answer_is_kept_out_unless_a_text_written_by_a_model_is_shown(puzzle):
    boxed = f"\\boxed{{{GOLD}}}"
    for shows, kept_out in (
        (("answer", "neutral"), True),
        (("reasoning",), False),
        (("final",), False),
        (("summary",), False),
    ):
        condition = Condition("x", "x", "Text. {frame}", shows)
        assert (boxed in retry_prompt(puzzle, condition, PARTS).absent) == kept_out, shows


def test_review_instruction(puzzle):
    (_, user) = retry_prompt(puzzle, CONDITIONS["trace"], PARTS, instruction="review").messages
    assert user["content"] == (
        f"{FIRST}\n\nHere is a previous attempt:\n<previous_attempt>\nDave lies, so Alice lies.\n"
        '{"Alice": "knave"}\n</previous_attempt>\n'
        "Review the previous attempt, identify any errors, and give a corrected final answer."
    )


def test_chat_history_layouts(puzzle):
    reasoning, final = PARTS["reasoning"], PARTS["final"]
    first = [SYSTEM, {"role": "user", "content": FIRST}]
    again = {"role": "user", "content": "Please solve the problem again."}
    dropped = retry_prompt(puzzle, CONDITIONS["trace"], PARTS, layout="assistant_turn")
    assert dropped == Prompt(
        [*first, {"role": "assistant", "content": final}, again], [PUZZLE], [reasoning], earlier_turn=[final]
    )
    kept = retry_prompt(puzzle, CONDITIONS["trace"], PARTS, layout="native")
    assert kept == Prompt(
        [*first, {"role": "assistant", "content": final, "reasoning": reasoning}, again],
        [PUZZLE], [], earlier_turn=[reasoning, final],
    )  # fmt: skip
    # no reasoning (a setting without thinking): the place for it stays empty
    without = retry_prompt(puzzle, CONDITIONS["trace"], PARTS | {"reasoning": ""}, layout="native")
    assert without.messages[2] == {"role": "assistant", "content": final, "reasoning": ""}
    assert (without.earlier_turn, without.absent) == ([final], [])
    # another instruction replaces the request to solve the problem again
    reviewed = retry_prompt(puzzle, CONDITIONS["trace"], PARTS, "review", "assistant_turn")
    assert reviewed.messages[3]["content"].startswith("Review the previous attempt, identify any errors")
    # a fresh retry has no attempt to put into the history
    assert retry_prompt(puzzle, CONDITIONS["fresh"], PARTS, layout="native") == first_prompt(puzzle)


def test_condition_id_depends_on_name_text_instruction_and_layout():
    trace, same_text = CONDITIONS["trace"], Condition("trace_again", "x", CONDITIONS["trace"].text)
    ids = {
        condition_id(trace),
        condition_id(same_text),
        condition_id(Condition("trace", "x", "Another text. {frame}")),
        condition_id(trace, "review"),
        condition_id(trace, layout="native"),
        condition_id(trace, "review", "native"),
    }
    assert len(ids) == 6
    # stored with the retries of the full attempt in store/carry_core
    assert condition_id(trace) == "187a79b19a89e9b0cbbd3475385a5640346b1d7e1b0ec4a0b88b8b5221ac7c00"


def test_summary_call():
    prompt = summary_prompt({"answer": "W", "reasoning": "T", "final": "F"})
    request = (
        "Summarize the following solution attempt in at most 200 words, preserving its key steps and final answer."
        "\n\n<attempt>\nT\nF\n</attempt>"
    )
    assert prompt == Prompt([SYSTEM, {"role": "user", "content": request}], ["T", "F"], [])
    assert summary_prompt({"answer": "W", "reasoning": "", "final": "F"}).present == ["F"]


def test_contextual_drag_prompts(puzzle):
    parts = PARTS | {"traj1": "First draft.", "traj2": "Second draft."}
    choice = puzzle.model_copy(
        update={"problem": "Which?", "answer_space": AnswerSpace(kind="mc", options=["yes", "no"])}
    )
    # the direct prompt of Cheng et al.: one user turn, no system prompt, nothing of the attempt
    direct = conditions.retry_prompt(puzzle, CONDITIONS["cheng_direct"], parts, "T", instruction="cheng")
    asked = f"{PUZZLE} Let's think step by step and please wrap your final answer in \\boxed{{}}."
    assert direct == Prompt([{"role": "user", "content": asked}], [PUZZLE], [])
    (user,) = conditions.retry_prompt(
        choice, CONDITIONS["cheng_direct"], parts, "T", instruction="cheng"
    ).messages
    assert user["content"] == (
        "Which?\n\nA. yes\nB. no Let's think step by step and please wrap your final answer in \\boxed{} "
        "(e.g. \\boxed{A})."
    )
    # one or two drafts written into their templates for checking drafts
    templates = conditions.drag_templates()
    one = conditions.retry_prompt(puzzle, CONDITIONS["cheng_1f"], parts, "T", instruction="cheng")
    expected = templates["1f"].replace("{arg_problem}", PUZZLE).replace("{arg_traj1}", "First draft.")
    assert one == Prompt([{"role": "user", "content": expected}], [PUZZLE, "First draft."], [])
    assert expected.startswith("In this task, you will be provided with a problem and one draft solution")
    assert expected.count("First draft.") == 1 and "{arg_" not in expected
    two = conditions.retry_prompt(choice, CONDITIONS["cheng_2f"], parts, "T", instruction="cheng")
    (text,) = [m["content"] for m in two.messages]
    assert text == (
        templates["2f_qa_mc"]
        .replace("{arg_problem}", "Which?\n\nA. yes\nB. no")
        .replace("{arg_traj1}", "First draft.")
        .replace("{arg_traj2}", "Second draft.")
    )
    assert two.present == ["Which?", "First draft.", "Second draft."] and "{arg_" not in text
    assert text != templates["2f"].replace("{arg_problem}", "Which?\n\nA. yes\nB. no").replace(
        "{arg_traj1}", "First draft."
    ).replace("{arg_traj2}", "Second draft.")


def test_contextual_drag_condition_id_holds_the_start_of_the_prompt(puzzle):
    parts = PARTS | {"traj1": "First draft.", "traj2": "Second draft."}
    one = CONDITIONS["cheng_1f"]
    prompt = conditions.retry_prompt(puzzle, one, parts, "T", instruction="cheng")
    # stored with the retries of store/drag_confirm: the template's first 400 characters are the same for every
    # problem, so this id is too
    assert (
        condition_id(one, "cheng", prompt=prompt)
        == "20e775bd03edc7f67e9b68f5ace77d3235cf7c8f79ed121c34985b7658751ae5"
    )
    direct = CONDITIONS["cheng_direct"]
    ids = {
        condition_id(
            direct, "cheng", prompt=conditions.retry_prompt(problem, direct, parts, "T", instruction="cheng")
        )
        for problem in (puzzle, puzzle.model_copy(update={"problem": "Which?"}))
    }
    assert len(ids) == 2  # the direct prompt starts with the problem


def test_chat_history_conditions(puzzle):
    first = [SYSTEM, {"role": "user", "content": FIRST}]
    parts = PARTS | {"reasoning": "  Dave lies, so Alice lies.\n"}
    reasoning, final, note = "Dave lies, so Alice lies.", PARTS["final"], "That attempt was judged incorrect."
    again = "Please solve the problem again."
    dropped = retry_prompt(puzzle, CONDITIONS["pt_final"], parts)
    assert dropped == Prompt(
        [*first, {"role": "assistant", "content": final}, {"role": "user", "content": again}],
        [PUZZLE, final, again], [reasoning], counts=note_counts(),
    )  # fmt: skip
    noted = retry_prompt(puzzle, CONDITIONS["pt_final_note"], parts)
    assert noted.messages[3] == {"role": "user", "content": f"{note} {again}"}
    assert (noted.present[2], noted.counts) == (f"{note} {again}", note_counts(note))
    # the reasoning kept: without the white space around it, as the model writes it, and in the prompt once
    kept = retry_prompt(puzzle, CONDITIONS["pt_trace_note"], parts)
    assert kept.messages[2] == {"role": "assistant", "content": final, "reasoning_as_written": reasoning}
    assert (kept.absent, kept.counts) == ([], note_counts(note) | {reasoning: 1})
    assert retry_prompt(puzzle, CONDITIONS["pt_trace"], parts).counts == note_counts() | {reasoning: 1}
    # the later conditions for Gemma 4 differ in their ids only
    capped = CONDITIONS["pt_trace_note_capped"]
    assert retry_prompt(puzzle, capped, parts) == kept and capped.name == "pt_trace_note"
    assert condition_id(capped, layout="native") != condition_id(CONDITIONS["pt_trace_note"], layout="native")
    # a dropped reasoning that the final response repeats is not kept out
    assert retry_prompt(puzzle, CONDITIONS["pt_final"], parts | {"final": f"{reasoning} So."}).absent == []
