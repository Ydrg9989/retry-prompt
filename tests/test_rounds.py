"""Later retries built from the graded retries before them (retry_prompt.rounds), on hand-made chains."""

from retry_prompt.attempts import Attempt
from retry_prompt.conditions import CONDITIONS, condition_id, first_prompt
from retry_prompt.problems import AnswerSpace, Item
from retry_prompt.rounds import (
    ARMS,
    chain_fields,
    later_condition,
    later_prompt,
    several_prompt,
    shown_attempts,
    so_far,
    with_answer,
)

SUM = Item(item_id="sum", benchmark="aime", source_id="7", problem="What is 2 + 2?", gold="4",
           answer_space=AnswerSpace(kind="integer"), license="none")  # fmt: skip
WRONG = Attempt("a1", "sum", "aime", "s.think", "r", 0, " I add.\n", "\\boxed{5}", "5", False, False, 0.5, 3)
FIRST = "Solve the following problem. Put your final answer in \\boxed{}.\nProblem:\nWhat is 2 + 2?"
SYSTEM = {"role": "system", "content": "You are a careful expert problem solver."}
NOTE = "That attempt was judged incorrect."
NOTES = [NOTE, "That answer was judged incorrect.", "A previous attempt at this problem was judged incorrect.",
         "This attempt was checked and found to be wrong.", "an earlier attempt at this problem was marked incorrect.",
         "A checker found that it violates the following:"]  # fmt: skip


def retry(sample_idx, outcome="other", answer="6", reasoning="Six.", final="\\boxed{6}", tokens=10):
    return {"request_id": "q", "sample_idx": sample_idx, "reasoning": reasoning, "final": final,
            "outcome": outcome, "answer": answer, "n_output_tokens": tokens}  # fmt: skip


def notes(times, **others):
    return dict.fromkeys(NOTES, 0) | {NOTE: times} | others


def test_the_arms_and_the_conditions_of_their_later_rounds():
    assert {arm: (a.first, a.shows, a.stored) for arm, a in ARMS.items()} == {
        "fresh_again": ("fresh", "", 2),
        "latest_final_verdict": ("final_verdict", "latest", 1),
        "latest_trace_verdict": ("trace_verdict", "latest", 1),
        "all_final_verdict": ("final_verdict", "all", 1),
        "all_trace_verdict": ("trace_verdict", "all", 1),
        "pt_final_note": ("pt_final_note", "all", 1),
        "pt_trace_note": ("pt_trace_note", "all", 1),
    }
    second = later_condition("all_trace_verdict", 2)
    assert (second.name, second.layout, second.shows) == ("all_trace_verdict_r2", "", ("reasoning", "final"))
    assert second.registered == (
        "Here are previous attempts:\n<previous_attempt>\n{attempt}\n</previous_attempt>\n"
        "That attempt was judged incorrect. (once per attempt so far) {frame} | round 2"
    )
    assert later_condition("latest_final_verdict", 3).registered == (
        "Here is a previous attempt:\n<previous_attempt>\n{final}\n</previous_attempt>\n"
        "That attempt was judged incorrect. {frame} | attempt: the chain's latest readable attempt | round 3"
    )
    assert later_condition("fresh_again", 3).registered == " | round 3"
    kept = later_condition("pt_trace_note", 3)
    assert (kept.name, kept.layout) == ("pt_trace_note_r3", "native")
    assert kept.registered == (
        "assistant[reasoning slot T, F] | user: That attempt was judged incorrect. Please solve the problem "
        "again. (once per attempt) | round 3"
    )
    # stored with the retries of store/stageD/E37 and E38
    assert condition_id(second) == "b01c613755d1ce7e9a30ccd8d3e42f4ae766d8e64a2bb73d4cc723dbf421ceb0"
    assert (
        condition_id(kept, "neutral", "native")
        == "8231621b4fd09a079d539c77d13beb0a74c78a1fda2c60ad29fb84f9a34ede1b"
    )


def test_a_chain_reaches_a_round_while_every_retry_before_it_was_wrong():
    first = [retry(0), retry(1)]
    assert so_far(first, {}, "latest_final_verdict", 2) == [first[0]]  # the first stored retry only
    second = retry(0, answer="7")
    assert so_far(first, {2: [second, retry(1)]}, "latest_final_verdict", 3) == [first[0], second]
    # a round that was not run, or no stored retry at all
    assert so_far(first, {2: []}, "latest_final_verdict", 3) is None
    assert so_far(first, {}, "latest_final_verdict", 3) is None
    assert so_far([], {}, "latest_final_verdict", 2) is None
    # a correct retry ends the chain; one without a readable answer does not
    assert so_far([retry(0, "gold")], {}, "all_trace_verdict", 2) is None
    assert so_far(first, {2: [retry(0, "gold")]}, "all_trace_verdict", 3) is None
    unread = retry(0, "none", None)
    assert so_far([unread], {}, "all_trace_verdict", 2) == [unread]
    # the two stored fresh retries are rounds one and two, so the first later round is the third
    assert so_far(first, {}, "fresh_again", 2) is None
    assert so_far(first, {}, "fresh_again", 3) == first
    assert so_far(first[:1], {}, "fresh_again", 3) is None
    assert so_far(first, {2: [], 3: [second]}, "fresh_again", 4) == [*first, second]
    # the round's own stored retries, where it has been run already, are not part of what it was shown
    assert so_far(first, {2: [second]}, "latest_final_verdict", 2) == [first[0]]
    assert so_far([retry(0), retry(1, "gold")], {}, "fresh_again", 3) is None


def test_only_retries_with_a_readable_wrong_answer_are_shown():
    history = [retry(0, "other"), retry(1, "w"), retry(2, "none"), retry(3, "invalid"), retry(4, "gold")]
    assert with_answer(history) == history[:2]
    own = {
        "reasoning": "I add.",
        "final": "\\boxed{5}",
    }  # the attempt's reasoning without the space around it
    six, seven = {"reasoning": "Six.", "final": "\\boxed{6}"}, {"reasoning": "Seven.", "final": "\\boxed{7}"}
    chain = [retry(0), retry(1, "none"), retry(2, answer="7", reasoning="Seven.", final="\\boxed{7}")]
    assert shown_attempts(WRONG, chain, "all_trace_verdict") == [own, six, seven]
    assert shown_attempts(WRONG, chain, "pt_final_note") == [own, six, seven]
    assert shown_attempts(WRONG, chain, "latest_trace_verdict") == [seven]
    assert shown_attempts(WRONG, chain[:2], "latest_trace_verdict") == [six]
    # no retry with a readable answer: the attempt itself is the latest
    assert shown_attempts(WRONG, [retry(0, "none")], "latest_final_verdict") == [own]
    assert shown_attempts(WRONG, [retry(0, "none")], "fresh_again") == [own]


OWN = {"reasoning": "I add.", "final": "\\boxed{5}"}
SIX = {"reasoning": "Six.", "final": "\\boxed{6}"}


def test_every_attempt_so_far_pasted_after_the_problem():
    prompt = several_prompt(SUM, True, [OWN, SIX])
    assert prompt.messages == [SYSTEM, {"role": "user", "content": (
        f"{FIRST}\n\nHere are previous attempts:\n"
        "<previous_attempt>\nI add.\n\\boxed{5}\n</previous_attempt>\nThat attempt was judged incorrect.\n"
        "<previous_attempt>\nSix.\n\\boxed{6}\n</previous_attempt>\nThat attempt was judged incorrect. "
        "Solve the problem."
    )}]  # fmt: skip
    assert prompt.present == ["What is 2 + 2?", "I add.", "\\boxed{5}", "Six.", "\\boxed{6}"]
    assert (prompt.absent, prompt.counts) == ([], notes(2))
    # without the reasonings: their first characters must not be in the prompt
    prompt = several_prompt(SUM, False, [OWN, SIX])
    assert prompt.messages[1]["content"].endswith(
        "Here are previous attempts:\n<previous_attempt>\n\\boxed{5}\n</previous_attempt>\nThat attempt was "
        "judged incorrect.\n<previous_attempt>\n\\boxed{6}\n</previous_attempt>\nThat attempt was judged "
        "incorrect. Solve the problem."
    )
    assert prompt.present == ["What is 2 + 2?", "\\boxed{5}", "\\boxed{6}"]
    assert (prompt.absent, prompt.counts) == (["I add.", "Six."], notes(2))
    # a retry that quotes the note it saw, and one whose final response repeats an earlier reasoning
    quoting = {
        "reasoning": "Hm.",
        "final": "That attempt was judged\nincorrect. So \\boxed{6}, since: I add.",
    }
    prompt = several_prompt(SUM, False, [OWN, quoting, SIX])
    assert (prompt.absent, prompt.counts) == (["Hm.", "Six."], notes(4))


def test_the_prompt_of_a_later_round():
    assert later_prompt(SUM, "fresh_again", [OWN, SIX]) == first_prompt(SUM)
    # the latest attempt in the place of the first round's
    latest = later_prompt(SUM, "latest_trace_verdict", [SIX])
    assert latest.messages[1]["content"] == (
        f"{FIRST}\n\nHere is a previous attempt:\n<previous_attempt>\nSix.\n\\boxed{{6}}\n</previous_attempt>\n"
        "That attempt was judged incorrect. Solve the problem."
    )
    assert (latest.present, latest.absent, latest.counts) == (
        ["What is 2 + 2?", "Six.", "\\boxed{6}"],
        [],
        notes(1),
    )
    dropped = later_prompt(SUM, "latest_final_verdict", [SIX])
    assert dropped.messages[1]["content"].endswith(
        "<previous_attempt>\n\\boxed{6}\n</previous_attempt>\nThat attempt was judged incorrect. Solve the problem."
    )
    assert (dropped.present, dropped.absent) == (
        ["What is 2 + 2?", "\\boxed{6}"],
        ["Six."],
    )  # of the shown attempt
    assert later_prompt(SUM, "all_final_verdict", [OWN, SIX]) == several_prompt(SUM, False, [OWN, SIX])
    assert later_prompt(SUM, "all_trace_verdict", [OWN, SIX]) == several_prompt(SUM, True, [OWN, SIX])
    # in the chat history: every attempt an earlier turn, each followed by the note
    again = {"role": "user", "content": "That attempt was judged incorrect. Please solve the problem again."}
    chat = later_prompt(SUM, "pt_final_note", [OWN, SIX])
    assert chat.messages == [
        SYSTEM, {"role": "user", "content": FIRST},
        {"role": "assistant", "content": "\\boxed{5}"}, again,
        {"role": "assistant", "content": "\\boxed{6}"}, again,
    ]  # fmt: skip
    assert chat.present == ["What is 2 + 2?", "\\boxed{5}", "\\boxed{6}", again["content"]]
    assert (chat.absent, chat.counts) == (["I add.", "Six."], notes(2))
    kept = later_prompt(SUM, "pt_trace_note", [OWN, SIX])
    assert kept.messages[2] == {
        "role": "assistant",
        "content": "\\boxed{5}",
        "reasoning_as_written": "I add.",
    }
    assert kept.messages[4] == {"role": "assistant", "content": "\\boxed{6}", "reasoning_as_written": "Six."}
    assert (kept.absent, kept.counts) == ([], notes(2, **{"I add.": 1, "Six.": 1}))
    # a later attempt that repeats an earlier reasoning: that reasoning is in the prompt twice
    repeating = {"reasoning": "As before: I add. So six.", "final": "\\boxed{6}"}
    assert later_prompt(SUM, "pt_trace_note", [OWN, repeating]).counts == notes(
        2, **{"I add.": 2, "As before: I add. So six.": 1}
    )
    assert CONDITIONS["pt_trace_note"].layout == "native"


def test_what_is_stored_beside_a_later_retry():
    chain = [retry(0, tokens=10), retry(1, "none", None, tokens=7), retry(2, answer="7", tokens=5)]
    assert chain_fields(WRONG, chain, "all_trace_verdict", 4) == {
        "round": 4,
        "arm": "all_trace_verdict",
        "w": "7",
        "w_first": "5",
        "shown_answers": ["5", "6", "7"],
        "chain_request_ids": ["q:0", "q:1", "q:2"],
        "n_shown_attempts": 3,
        "earlier_output_tokens": 22,
    }
    # no retry with a readable answer: the answer shown is the attempt's own
    alone = chain_fields(WRONG, [retry(0, "none", None)], "latest_final_verdict", 2)
    assert (alone["w"], alone["shown_answers"], alone["n_shown_attempts"]) == ("5", ["5"], 1)
