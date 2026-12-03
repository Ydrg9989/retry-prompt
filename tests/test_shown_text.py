"""What fills the parts of a condition's text, on hand-made attempts (retry_prompt.shown_text)."""

import hashlib
import json
from dataclasses import replace

import pytest

from retry_prompt.attempts import Attempt
from retry_prompt.conditions import CONDITIONS
from retry_prompt.problems import AnswerSpace, Item
from retry_prompt.shown_text import (
    PASSAGE,
    UNUSABLE,
    answer_family,
    answer_masked,
    as_written,
    checker_feedback,
    cut_to,
    edit_checks,
    edited,
    edited_copies,
    encyclopedia_text,
    fill,
    first_half,
    halves,
    option_letter,
    other_answers,
    other_attempts,
    other_family,
    other_mentions_masked,
    other_model,
    other_model_own_conclusion,
    other_problem,
    other_reasonings,
    other_wrong_answer,
    own_draft,
    own_parts,
    passage,
    second_half,
    second_wrong_attempt,
    shuffled_reasoning,
    summary,
    unrelated,
    unrelated_reasoning,
    unrelated_text,
    usable_summaries,
)

SUM = Item(item_id="sum", benchmark="aime", source_id="7", problem="What is 2 + 2?", gold="4",
           answer_space=AnswerSpace(kind="integer"), license="none")  # fmt: skip
CHOICE = Item(item_id="choice", benchmark="gpqa", source_id="1", problem="Which?", gold="b",
              answer_space=AnswerSpace(kind="mc", options=["c", "a", "b"]), license="none")  # fmt: skip


def attempt(attempt_id="a1", reasoning="I add.", final="\\boxed{5}", answer="5"):
    return Attempt(
        attempt_id, "sum", "aime", "s.think", "r", 0, reasoning, final, answer, False, False, 0.5, 3
    )


def test_own_parts():
    assert own_parts(attempt()) == {"answer": "5", "reasoning": "I add.", "final": "\\boxed{5}"}
    assert own_parts(attempt(reasoning=None))["reasoning"] == ""  # a setting without thinking


def test_passage_is_cut_or_repeated_to_a_number_of_characters():
    assert PASSAGE.startswith("It is a truth universally acknowledged, that") and len(PASSAGE) == 801
    assert passage(13) == "It is a truth"
    assert passage(14) == "It is a truth"  # the cut falls after a space, which is dropped
    assert passage(801 + 5) == PASSAGE + "It is"


def test_unrelated_text_is_matched_in_tokens():
    def words(text):
        calls.append(text)
        return len(text.split())

    # 10 tokens: the first cut has 42 characters ("... acknowledged, th"), 7 words; 42 x 10 / 7 = 60 characters
    # have 11 words, which is within two of 10
    calls = []
    assert unrelated_text(10, words) == "It is a truth universally acknowledged, that a single man in"
    assert calls == ["It is a truth universally acknowledged, th", "It is a truth universally acknowledged, that a single man in"]  # fmt: skip
    # one token per character: 420 characters for 100 tokens, corrected to 100, which needs no second correction
    calls = []
    assert unrelated_text(100, lambda text: calls.append(text) or len(text)) == PASSAGE[:100]
    assert [len(text) for text in calls] == [420, 100]
    # 300 tokens allow a difference of 3 (1%): a counter that is 3 off is accepted, one that is 4 off is not
    assert unrelated_text(300, lambda text: 303) == passage(1260)
    assert unrelated_text(300, lambda text: 297) == passage(1260)
    # 4 off: corrected to 1260 x 300 / 304 = 1243 characters
    assert unrelated_text(300, lambda text: 304 if text == passage(1260) else 300) == passage(1243)


def test_unrelated_text_is_bisected_when_eight_corrections_do_not_settle():
    seen = []

    def counted(count):
        return lambda text: seen.append(len(text)) or count(len(text))

    # A text that is dense in tokens from its 41st character on (ten tokens each): 100 tokens are 46 characters.
    # The corrections jump between 100 characters (640 tokens) and 15 or 10 (as many tokens); the eighth gives 100.
    # Bisecting 1..100: 50 (140 tokens), 25, 37, 43 (70), 46.
    dense = counted(lambda n: n if n <= 40 else 40 + 10 * (n - 40))
    assert unrelated_text(100, dense) == passage(46) == "It is a truth universally acknowledged, that a"
    assert seen == [420, 10, 100, 15, 100, 15, 100, 15, 100, 50, 25, 37, 43, 46]
    # One token up to 499 characters, ten more for each character after: 100 tokens are 509 characters. The eighth
    # correction gives 16 characters, too few; doubled up to 512 (the cut at 256 loses a space), then bisected:
    # 384, 448, 480, 496, 504, 508, and 510, which is cut after a space to 509.
    seen.clear()
    late = counted(lambda n: 1 if n < 500 else (n - 499) * 10)
    assert unrelated_text(100, late) == passage(509)
    assert seen == [420, 42000, 10, 1000, 19, 1900, 13, 1300, 16, 32, 64, 128, 255, 512, 384, 448, 480, 496, 504, 508, 509]  # fmt: skip
    # Three tokens for each character from the 30th on: 100 tokens are 62 or 63 characters. The eighth correction
    # gives 97 characters, enough; bisecting 1..97: 49, 73, 61 (cut to 60), 67, 64, 62.
    seen.clear()
    assert len(unrelated_text(100, counted(lambda n: 1 if n < 30 else (n - 29) * 3))) == 62
    assert seen == [420, 35, 194, 39, 130, 42, 106, 44, 97, 49, 73, 60, 67, 64, 62]
    # Two tokens for each character from the 32nd on. The eighth correction gives 81 characters, exactly 100
    # tokens: no doubling. Bisecting 1..81 ends at 80 characters, 98 tokens, which is within two.
    seen.clear()
    assert len(unrelated_text(100, counted(lambda n: 1 if n < 32 else (n - 31) * 2))) == 80
    assert seen == [420, 53, 120, 67, 93, 74, 86, 78, 81, 41, 60, 71, 76, 78, 79, 80]
    # and two more than asked for is within two as well: 46 characters, 102 tokens
    two_more = unrelated_text(100, lambda text: len(text) if len(text) <= 40 else 42 + 10 * (len(text) - 40))
    assert two_more == passage(46)
    # no cut has the tokens asked for: 49 characters are 49 tokens, 50 are 150
    with pytest.raises(ValueError, match="no cut of the text has 100 tokens"):
        unrelated_text(100, lambda text: len(text) if len(text) < 50 else 3 * len(text))
    # a counter that is right at its eighth count: the text of the seventh correction, without bisecting
    seen.clear()
    counts = iter([2000] * 7 + [1000])
    assert len(unrelated_text(1000, lambda text: seen.append(len(text)) or next(counts))) == seen[7]
    assert seen[:3] == [4199, 2099, 1049] and len(seen) == 8  # halved after each count


def test_another_text_cut_to_a_number_of_tokens():
    assert passage(5, "ab ") == "ab ab" and passage(6, "ab ") == "ab ab"  # the cut after a space loses it
    # 5 tokens: 21 characters at first, of which 20 are left; then 20 x 5 / 20 = 5 characters
    assert unrelated_text(5, len, "ab ") == "ab ab"


def test_unrelated_text_as_long_as_the_attempt():
    # "I add.\n\\boxed{5}" has 16 characters, so 16 tokens here: the first 16 characters of the passage
    parts, fields = unrelated(attempt(), SUM, {"count_tokens": len}, seed=0)
    assert parts == {"neutral": "It is a truth un"}
    assert fields == {
        "neutral_chars": 16,
        "attempt_chars": 15,
    }  # without the line break between the two parts
    made = unrelated(attempt(reasoning=None, final="abcd"), SUM, {"count_tokens": len}, seed=0)
    assert made == ({"neutral": "It is"}, {"neutral_chars": 5, "attempt_chars": 4})


def test_unrelated_text_in_the_place_of_the_reasoning():
    # the reasoning "I add." has 6 tokens here: the first cut has 25 characters (6 x 4.2), the corrected one 6,
    # which loses its last character, a space
    made = unrelated_reasoning(attempt(reasoning=" I add.\n"), SUM, {"count_tokens": len}, seed=0)
    assert made == ({"reasoning": "It is"}, {"n_reasoning_tokens": 6, "n_unrelated_tokens": 5})
    assert unrelated_reasoning(attempt(reasoning=None), SUM, {"count_tokens": len}, seed=0) is None
    assert unrelated_reasoning(attempt(reasoning="  "), SUM, {"count_tokens": len}, seed=0) is None


def test_usable_summaries():
    def record(attempt_id, text, **other):
        return {"attempt_id": attempt_id, "aux_kind": "summary", "final_text": text, "truncated": False,
                "reasoning_closed": True, "kind": "integer", "gold": "4"} | other  # fmt: skip

    records = [
        record("plain", "  It adds and gets 5.\n"),
        record("names the answer", "It should be 4."),
        record("multiple choice", "It picks 4.", kind="mc"),
        record("cut off", "It adds", truncated=True),
        record("inside the reasoning", "It adds", reasoning_closed=False),
        record("empty", " \n"),
        record("critique", "The first error is the sum.", aux_kind="critique"),
    ]
    assert usable_summaries(records) == {
        "plain": {"text": "It adds and gets 5.", "gold_leak": False},
        "names the answer": {"text": "It should be 4.", "gold_leak": True},
        "multiple choice": {"text": "It picks 4.", "gold_leak": False},
    }


def test_summary_of_an_attempt():
    material = {"summaries": {"a1": {"text": "It adds.", "gold_leak": True}}}
    assert summary(attempt("a1"), SUM, material, seed=0) == ({"summary": "It adds."}, {"aux_gold_leak": True})
    assert summary(attempt("a2"), SUM, material, seed=0) is None


def test_other_answers_to_each_problem():
    def rows(*answers):
        return [{"answer": answer, "outcome_at_selection": outcome} for answer, outcome in answers]

    one_setting = {"sum": rows(("5", "other"), ("4", "gold"), ("7", "other"), ("", "other"), (None, "none"))}
    another = {"sum": rows(("5", "other"), ("22", "other")), "choice": rows(("a", "other"))}
    problems = {"sum": SUM, "choice": CHOICE, "unanswered": SUM.model_copy(update={"item_id": "unanswered"})}
    assert other_answers(problems, [one_setting, another]) == {
        "sum": ["22", "5", "7"],  # the wrong answers of both settings, sorted as text
        "choice": ["a", "b", "c"],  # the options, whatever the settings answered
        "unanswered": [],
    }


def test_other_wrong_answer_is_neither_correct_nor_the_attempts_own():
    # "04" is the correct answer and "5.0" the attempt's own in another spelling; "6" and "7" remain
    material = {"other_answers": {"sum": ["04", "5", "5.0", "6", "7"], "choice": ["a", "b", "c"]}}
    # sha256 of "0:rw:a1" starts eb4490cd = 3947139277, odd: the second of the two; "0:rw:a2" gives an even number
    assert other_wrong_answer(attempt("a1"), SUM, material, seed=0) == (
        {"answer": "7"},
        {"random_wrong": "7"},
    )
    assert other_wrong_answer(attempt("a2"), SUM, material, seed=0)[0] == {"answer": "6"}
    assert other_wrong_answer(attempt("a1"), SUM, material, seed=1)[0] == {"answer": "6"}
    # multiple choice: the option that is neither correct (b) nor the attempt's (a)
    assert other_wrong_answer(attempt(answer="a"), CHOICE, material, seed=0)[0] == {"answer": "c"}
    assert other_wrong_answer(attempt(), SUM, {"other_answers": {"sum": ["4", "5"]}}, seed=0) is None


def first_attempt(sample_idx, final, answer, outcome="other", reasoning="T", **other):
    return {"request_id": "r", "sample_idx": sample_idx, "truncated": False, "reasoning_closed": True,
            "reasoning": reasoning, "final_response": final, "revised_answer": answer,
            "revised_outcome": outcome} | other  # fmt: skip


OTHER_SETTINGS = {  # the first attempts of two other settings at the problem "sum"
    "b.think": {
        "sum": [
            first_attempt(1, "So \\boxed{6}.", "6"),
            first_attempt(0, "It is five.", "5", reasoning=None),
            first_attempt(2, "", "7"),  # no final response
            first_attempt(3, "\\boxed{7}", "7", truncated=True),
            first_attempt(4, "\\boxed{7}", "7", reasoning_closed=False),
            first_attempt(5, "\\boxed{4}", "4", outcome="gold"),
            first_attempt(6, "\\boxed{}", "", outcome="other"),
            first_attempt(7, "I do not know.", None, outcome="none"),
        ]
    },
    "a.think": {"sum": [first_attempt(0, "So \\boxed{9}.", "9")]},
}


def test_other_attempts_are_the_finished_wrong_ones_in_a_fixed_order():
    assert other_attempts(OTHER_SETTINGS) == {
        "sum": [
            {"setting": "a.think", "reasoning": "T", "final": "So \\boxed{9}.", "answer": "9"},
            {"setting": "b.think", "reasoning": "", "final": "It is five.", "answer": "5"},
            {"setting": "b.think", "reasoning": "T", "final": "So \\boxed{6}.", "answer": "6"},
        ]
    }


def test_another_models_attempt():
    material = {"other_attempts": other_attempts(OTHER_SETTINGS)}
    # the candidates with another answer than the correct one and the attempt's own (5): 9 and 6.
    # sha256 of "0:foreign:a1" starts c19ff4b0, an even number: the first; "0:foreign:a2" gives an odd one
    parts, fields = other_model(attempt("a1"), SUM, material, seed=0)
    assert parts == {"reasoning": "T", "final": "So \\boxed{9}."}
    assert fields == {"w": "9", "foreign_model_mode": "a.think", "foreign_w": "9", "own_w": "5"}
    assert other_model(attempt("a2"), SUM, material, seed=0)[1]["foreign_model_mode"] == "b.think"
    # for an attempt that answered 9 itself the candidates are 5 and 6; a problem nobody else got wrong has none
    assert other_model(attempt("a1", answer="9"), SUM, material, seed=0)[1]["foreign_w"] == "5"
    assert other_model(attempt("a1"), CHOICE, material, seed=0) is None


def test_another_models_attempt_concluding_with_the_own_answer():
    material = {"other_attempts": other_attempts(OTHER_SETTINGS)}
    parts, fields = other_model_own_conclusion(attempt("a1"), SUM, material, seed=0)
    assert parts == {"reasoning": "T", "final": "So \\boxed{5}."}
    assert fields == {"w": "5", "foreign_model_mode": "a.think", "foreign_w": "9", "own_w": "5"}
    # no conclusion to replace in "It is five.", the only candidate left for an attempt that answered 6 or 9
    unboxed = {
        "other_attempts": {
            "sum": [{"setting": "b.think", "reasoning": "", "final": "It is five.", "answer": "5"}]
        }
    }
    assert other_model_own_conclusion(attempt("a1", answer="6"), SUM, unboxed, seed=0) is None
    # the result fails the check of the edit: the text names the correct answer only after the replacement
    assert (
        other_model_own_conclusion(
            attempt("a1", answer="6"), SUM.model_copy(update={"gold": "6"}), material, 0
        )
        is None
    )
    assert other_model_own_conclusion(attempt("a1"), CHOICE, material, seed=0) is None  # no candidate at all


def test_drafts_for_contextual_drag():
    assert own_draft(attempt(), SUM, {}, 0) == ({"traj1": "I add.\n\\boxed{5}"}, {})
    assert own_draft(attempt(reasoning=None), SUM, {}, 0)[0] == {"traj1": "\n\\boxed{5}"}

    def row(sample_idx, outcome="other", reasoning="T", **other):
        return {"request_id": "r", "sample_idx": sample_idx, "truncated": False, "reasoning_closed": True,
                "reasoning": reasoning, "final_response": f"F{sample_idx}", "outcome_at_selection": outcome} | other  # fmt: skip

    rows = [
        row(5), row(4, reasoning=None), row(3, reasoning_closed=False), row(2, truncated=True), row(1, "gold"),
        row(0),  # the attempt itself
    ]  # fmt: skip
    # the first other wrong first attempt that finished, in the order of the samples: sample 4, then 5
    assert second_wrong_attempt(attempt(), SUM, {"first_attempts": {"sum": rows}}, 0) == (
        {"traj2": "\nF4"},
        {},
    )
    assert second_wrong_attempt(attempt(), SUM, {"first_attempts": {"sum": rows[:1] + rows[2:]}}, 0)[0] == {
        "traj2": "T\nF5"
    }
    assert second_wrong_attempt(attempt(), SUM, {"first_attempts": {"sum": rows[2:]}}, 0) is None
    # a sample of another request with the attempt's index is not the attempt
    other_request = row(0) | {"request_id": "q"}
    assert second_wrong_attempt(attempt(), SUM, {"first_attempts": {"sum": [other_request]}}, 0)[0] == {
        "traj2": "T\nF0"
    }


# ---- other texts in the place of the reasoning --------------------------------------------------------------------
def test_shuffled_reasoning():
    wrong, material = attempt(reasoning=f" {REASONING}\n", final=FINAL), {"count_tokens": len}
    # the order that random.Random(0) gives the three sentences; the 38 characters stay 38
    assert shuffled_reasoning(wrong, SUM, material, seed=0) == (
        {"reasoning": "Two and two. That gives 5. I add them."},
        {"n_reasoning_tokens": 38, "n_shuffled_tokens": 38},
    )
    assert shuffled_reasoning(wrong, SUM, material, seed=1)[0] == {
        "reasoning": "I add them. That gives 5. Two and two."
    }
    # fewer than three sentences cannot be shuffled; nor can no reasoning
    assert shuffled_reasoning(attempt(reasoning="Two and two. So 5."), SUM, material, seed=0) is None
    assert shuffled_reasoning(attempt(reasoning=None), SUM, material, seed=0) is None


def test_shuffled_reasoning_that_fails_the_check_of_the_edit_is_not_shown(monkeypatch):
    import retry_prompt.shown_text as shown_text

    wrong, material = attempt(reasoning=REASONING, final=FINAL), {"count_tokens": len}
    monkeypatch.setattr(shown_text, "validate", lambda *args: (False, ["rejected"]))
    assert shuffled_reasoning(wrong, SUM, material, seed=0) is None


def test_encyclopedia_text_as_long_as_the_reasoning():
    articles = {
        "math": [
            {"title": "A", "text": "aaaa"},
            {"title": "B", "text": "bb 4"},
            {"title": "C", "text": "c5c"},
        ]
    }
    material = {"count_tokens": len, "articles": articles}
    # sha256 of "E35:a1" starts cfd00322 = 3486516002, which leaves 2 when divided by 3: the articles from C on.
    # The reasoning has 6 tokens: 25 characters at first, then 6
    parts, fields = encyclopedia_text(attempt(reasoning=" I add.\n"), SUM, material, seed=0)
    assert parts == {"reasoning": "c5c\n\na"}
    assert fields == {
        "domain_family": "math",
        "domain_first_article": "C",
        "n_reasoning_tokens": 6,
        "n_domain_tokens": 6,
        "gold_in_domain_text": False,
        "wrong_answer_in_domain_text": True,  # the attempt's answer, 5, is in the text
    }
    # a longer reasoning: the articles in turn, an empty line between them, and from the first again at the end
    long = encyclopedia_text(attempt(reasoning="x" * 24), SUM, material, seed=0)
    assert long[0] == {"reasoning": "c5c\n\naaaa\n\nbb 4\n\nc5c\n\naa"}
    assert (long[1]["gold_in_domain_text"], long[1]["wrong_answer_in_domain_text"]) == (True, True)
    assert encyclopedia_text(attempt(reasoning=None), SUM, material, seed=0) is None
    # sha256 of "E35:a2" starts 6e4dd595 = 1850594709, which leaves 0: from A on
    assert encyclopedia_text(attempt("a2"), SUM, material, seed=0)[1]["domain_first_article"] == "A"


def test_reasoning_with_the_answer_or_other_mentions_masked():
    reasoning = "Try 3 and 5, then 12 and 8 give 1104; check 1104."
    wrong, material = attempt(reasoning=f"\n{reasoning}", answer="1104"), {"count_tokens": len}
    masked = "Try 3 and 5, then 12 and 8 give this value; check this value."
    parts, fields = answer_masked(wrong, SUM, material, seed=0)
    assert parts == {"reasoning": masked}
    assert fields == {
        "n_reasoning_tokens": 49, "n_edited_tokens": 61, "n_masked": 2, "n_target": 2, "n_answer_mentions": 2,
        "edited_sha256": hashlib.sha256(masked.encode()).hexdigest(),
    }  # fmt: skip
    # the control masks two of the four other numbers, drawn with the attempt's id, and keeps the answer
    parts, fields = other_mentions_masked(wrong, SUM, material, seed=0)
    control = parts["reasoning"]
    assert control.count("this value") == 2 and control.count("1104") == 2
    assert (
        sum(number not in control.split() and f"{number}," not in control for number in ("3", "5", "12", "8"))
        == 2
    )
    assert (fields["n_masked"], fields["n_target"], fields["n_answer_mentions"]) == (2, 2, 2)
    assert fields["n_edited_tokens"] == len(control) and fields["n_reasoning_tokens"] == 49
    assert other_mentions_masked(replace(wrong, attempt_id="a2"), SUM, material, seed=0)[0] != parts
    # with fewer other mentions than the answer has, the control masks what there is
    few = attempt(reasoning="Add 12: 1104, 1104, 1104.", answer="1104")
    assert other_mentions_masked(few, SUM, material, seed=0)[1] == masked_control_fields(
        "Add this value: 1104, 1104, 1104.", n_masked=1, n_target=3
    )
    assert answer_masked(few, SUM, material, seed=0)[1] == masked_control_fields(
        "Add 12: this value, this value, this value.", n_masked=3, n_target=3
    )
    # nothing to mask: an answer of one character, no mention, no reasoning, no answer, a puzzle
    for nothing in (attempt(), attempt(reasoning="No number.", answer="1104"), attempt(reasoning=None, answer="1104"),
                    attempt(reasoning="1104", answer=" ")):  # fmt: skip
        assert answer_masked(nothing, SUM, material, seed=0) is None
        assert other_mentions_masked(nothing, SUM, material, seed=0) is None
    # multiple choice: the option's text and the references to its letter
    chosen = attempt(reasoning="Option B fits. So (B), not (A).", answer="a")
    assert answer_masked(chosen, CHOICE, material, seed=0)[0] == {
        "reasoning": "this option fits. So this option, not (A)."
    }
    assert other_mentions_masked(chosen, CHOICE, material, seed=0)[0] == {
        "reasoning": "Option B fits. So (B), not this option."
    }


def masked_control_fields(text, n_masked, n_target):
    return {"n_reasoning_tokens": 25, "n_edited_tokens": len(text), "n_masked": n_masked, "n_target": n_target,
            "n_answer_mentions": 3, "edited_sha256": hashlib.sha256(text.encode()).hexdigest()}  # fmt: skip


def test_a_masking_that_leaves_or_removes_mentions_stops_the_run(monkeypatch):
    import retry_prompt.shown_text as shown_text

    wrong = attempt(reasoning="Add 12: 1104.", answer="1104")
    real = shown_text.mask_answer
    monkeypatch.setattr(
        shown_text,
        "mask_answer",
        lambda kind, text, *rest: (real(kind, text, *rest)[0].__class__(text, 1, 1), None),
    )
    with pytest.raises(ValueError, match="attempt a1: mentions of the answer are left after masking"):
        answer_masked(wrong, SUM, {"count_tokens": len}, seed=0)
    monkeypatch.undo()
    real_control = shown_text.mask_control
    monkeypatch.setattr(
        shown_text, "mask_control", lambda *args: real_control(*args).__class__("Add 12.", 1, 1)
    )
    with pytest.raises(ValueError, match="attempt a1: the control masked mentions of the answer"):
        answer_masked(wrong, SUM, {"count_tokens": len}, seed=0)


def test_what_a_checker_of_the_puzzle_found():
    from retry_prompt import puzzle_kk as kk

    puzzle = kk.generate(1000000)
    everybody_a_knave = json.dumps(dict.fromkeys(json.loads(puzzle.gold), "knave"))
    parts, fields = checker_feedback(attempt(answer=everybody_a_knave), puzzle, {}, seed=0)
    assert fields == {"n_violations": len(fields["violations"]), "violations": fields["violations"]}
    assert parts == {"violations": "; ".join(fields["violations"])} and fields["n_violations"] >= 1
    assert all(found.startswith("the statement of ") for found in fields["violations"])
    # the correct answer violates nothing; an answer that is no assignment cannot be checked; no checker for a sum
    assert checker_feedback(attempt(answer=puzzle.gold), puzzle, {}, seed=0) is None
    assert checker_feedback(attempt(answer="[1]"), puzzle, {}, seed=0) is None
    assert checker_feedback(attempt(), SUM, {}, seed=0) is None
    # a puzzle whose stored correct answer the checker rejects stops the run
    broken = puzzle.model_copy(update={"gold": everybody_a_knave})
    with pytest.raises(ValueError, match="the checker rejects the correct answer of puzzle"):
        checker_feedback(attempt(answer=puzzle.gold), broken, {}, seed=0)


def test_another_familys_reasoning():
    pool = [other(1, 95, family="mc", benchmark="gpqa", problem_id="choice", answer="b"),
            other(2, 104, family="puzzle", benchmark="kk", problem_id="puzzle", answer="5"),
            other(3, 100)]  # fmt: skip
    own = attempt(reasoning="x" * 100)
    material = {"other_reasonings": pool, "count_tokens": len}
    # of the two from other families, the one nearer in length (104, cut to 83) before the 95; its answer may be
    # the attempt's own, 5, and its benchmark does not count
    parts, fields = other_family(own, SUM, material, seed=0)
    assert parts == {"reasoning": "f" * 82 + "."}
    assert fields == {
        "donor_key": ["s.think", "r", 2], "donor_item_id": "puzzle", "donor_benchmark": "kk",
        "donor_family": "puzzle", "donor_answer": "5", "donor_cut_char": 83,
        "donor_sha256": hashlib.sha256(("f" * 82 + ".").encode()).hexdigest(),
        "n_reasoning_tokens": 100, "n_donor_tokens": 83, "donor_within_10pct": False,
        "wrong_answer_in_donor": False,
    }  # fmt: skip
    assert (
        other_family(own, SUM, material | {"other_reasonings": pool[:1]}, seed=0)[1]["donor_within_10pct"]
        is True
    )
    assert other_family(own, SUM, material | {"other_reasonings": pool[2:]}, seed=0) is None
    # the attempt's benchmark does not count: the nearer in length comes first
    nearer = [other(1, 95, family="mc"), other(2, 100, family="mc", benchmark="gpqa")]
    assert other_family(own, SUM, material | {"other_reasonings": nearer}, seed=0)[1]["donor_key"][2] == 2
    for tokens, within in ((90, True), (89, False)):  # within 10% means at least 90 tokens for 100
        short = {"other_reasonings": [other(1, tokens, family="mc")]}
        assert other_family(own, SUM, material | short, seed=0)[1]["donor_within_10pct"] is within
    named = [pool[0] | {"reasoning": "It is 5. " + "g" * 81}]
    assert (
        other_family(own, SUM, material | {"other_reasonings": named}, seed=0)[1]["wrong_answer_in_donor"]
        is True
    )
    # ties by the hash of "E39:<attempt>:<key>", which starts 730cae21 for a1 and sample 1, d73327bd for sample 9
    tied = [pool[0] | {"key": ["s.think", "r", 9]}, pool[0]]
    for candidates in (tied, tied[::-1]):
        made = other_family(own, SUM, material | {"other_reasonings": candidates}, seed=0)
        assert made[1]["donor_key"] == ["s.think", "r", 1]


# ---- another problem's reasoning, and half of the own -------------------------------------------------------------
PRODUCT = Item(item_id="product", benchmark="hmmt", source_id="2", problem="What is 2 x 3?", gold="6",
               answer_space=AnswerSpace(kind="integer"), license="none")  # fmt: skip


def reasoned(sample_idx, reasoning, answer, outcome="other", request_id="r", benchmark="aime", **other):
    return {"request_id": request_id, "sample_idx": sample_idx, "benchmark": benchmark, "truncated": False,
            "reasoning_closed": True, "reasoning": reasoning, "answer": answer,
            "outcome_at_selection": outcome} | other  # fmt: skip


def test_letter_of_a_multiple_choice_answer():
    assert option_letter(CHOICE, "c") == "A" and option_letter(CHOICE, "b") == "C"
    assert option_letter(CHOICE, "d") is None and option_letter(SUM, "4") is None


def test_the_reasonings_that_can_stand_in_for_another_problems():
    first_attempts = {
        "sum": [
            reasoned(1, " I add. \n", "5"),
            reasoned(0, "Two and two.", "4", outcome="gold", request_id="q"),
            reasoned(2, "Cut", "5", truncated=True),
            reasoned(3, "Open", "5", reasoning_closed=False),
            reasoned(4, "  ", "5"),
            reasoned(5, None, "5"),
            reasoned(6, "No answer.", None, outcome="none"),
            reasoned(7, "Empty answer.", ""),
            reasoned(8, "Unreadable.", "x", outcome="invalid"),
        ],
        "choice": [reasoned(0, "It is b.", "b", outcome="gold", benchmark="gpqa")],
    }
    pool = other_reasonings(first_attempts, {"sum": SUM, "choice": CHOICE}, "s.think", len)
    assert pool == [
        {"key": ["s.think", "r", 0], "problem_id": "choice", "benchmark": "gpqa", "family": "mc",
         "reasoning": "It is b.", "tokens": 8, "answer": "b", "letter": "C"},
        {"key": ["s.think", "q", 0], "problem_id": "sum", "benchmark": "aime", "family": "math",
         "reasoning": "Two and two.", "tokens": 12, "answer": "4", "letter": None},
        {"key": ["s.think", "r", 1], "problem_id": "sum", "benchmark": "aime", "family": "math",
         "reasoning": "I add.", "tokens": 6, "answer": "5", "letter": None},
    ]  # fmt: skip


def test_a_text_is_cut_at_the_end_of_a_sentence():
    text = "Ab. Cd. Ef. Gh. Ij. Kl."  # sentences end after 3, 7, 11, 15 and 19 characters, and with the text
    assert cut_to(text, 23, len) == text and cut_to(text, 99, len) == text
    expected = ((22, 19), (19, 19), (18, 15), (15, 15), (14, 11), (11, 11), (10, 7), (7, 7), (6, 3), (3, 3))
    for n_tokens, kept in expected:
        assert cut_to(text, n_tokens, len) == text[:kept], n_tokens
    assert cut_to(text, 2, len) is None  # no sentence ends that early
    assert cut_to("One two three", 5, len) is None
    # math, abbreviations and list labels do not end a sentence (the rules of the edits)
    listed = "We get $x. y$ etc. and so on.\n1. The end."
    assert len(listed) == 41 and cut_to(listed, 40, len) == "We get $x. y$ etc. and so on."


def other(sample_idx, tokens, answer="7", benchmark="aime", problem_id="product", family="math", letter=None):
    """A reasoning of the pool with `tokens` characters, of which the last 20 are a sentence of their own."""
    reasoning = "f" * (tokens - 22) + ". " + "g" * 19 + "."
    return {"key": ["s.think", "r", sample_idx], "problem_id": problem_id, "benchmark": benchmark, "family": family,
            "reasoning": reasoning, "tokens": tokens, "answer": answer, "letter": letter}  # fmt: skip


def shown(pool, own=None, problem=SUM):
    """The sample index of the reasoning shown to an attempt with 100 tokens of reasoning, and the fields."""
    own = own or attempt(reasoning="x" * 100)
    made = other_problem(own, problem, {"other_reasonings": pool, "count_tokens": len}, seed=0)
    return made and (made[1]["e22_donor_key"][2], made)


def test_another_problems_reasoning_is_cut_to_the_length_of_the_own():
    # 104 tokens are cut to the 83 before its last sentence; the fields say what was shown
    index, (parts, fields) = shown([other(1, 104)])
    assert parts == {"reasoning": "f" * 82 + "."}
    assert fields == {
        "e22_donor_key": ["s.think", "r", 1],
        "e22_donor_item_id": "product",
        "e22_donor_benchmark": "aime",
        "e22_same_benchmark": True,
        "e22_donor_answer": "7",
        "e22_donor_letter": None,
        "e22_own_reasoning_tokens": 100,
        "e22_donor_reasoning_tokens": 104,
        "e22_trimmed_tokens": 83,
        "e22_cut_char": 83,
        "e22_within_10pct": False,
        "e22_trimmed_sha256": hashlib.sha256(("f" * 82 + ".").encode()).hexdigest(),
    }
    # a shorter one is shown in full; within 10% means at least 90 tokens for 100
    assert shown([other(1, 90)])[1][0] == {"reasoning": other(1, 90)["reasoning"]}
    assert shown([other(1, 90)])[1][1]["e22_within_10pct"] is True
    assert shown([other(1, 89)])[1][1]["e22_within_10pct"] is False
    assert shown([other(1, 90, benchmark="hmmt")])[1][1]["e22_same_benchmark"] is False
    # without a sentence that ends early enough it cannot be cut: the next candidate is taken
    uncut = other(1, 104) | {"reasoning": "f" * 104}
    assert shown([uncut]) is None and shown([uncut, other(2, 50)])[0] == 2


def test_which_reasoning_of_another_problem_is_preferred():
    # at least 90% as long before the same benchmark, the same benchmark before the nearer length
    assert shown([other(1, 89), other(2, 90, benchmark="hmmt")])[0] == 2
    assert shown([other(1, 100, benchmark="hmmt"), other(2, 95)])[0] == 2
    assert shown([other(1, 105), other(2, 96)])[0] == 2 and shown([other(1, 95), other(2, 104)])[0] == 2
    # equal on all three: by the hash of "E22:<attempt>:<key>", which starts 99c78186 for attempt a1 and sample 1,
    # bfa2f96f for sample 2; d89bdb10 and 0c1e38d3 for attempt a2
    pool = [other(1, 95), other(2, 95)]
    assert shown(pool)[0] == 1 and shown(pool, attempt("a2", reasoning="x" * 100))[0] == 2
    assert shown(pool[::-1])[0] == 1


def test_which_reasonings_cannot_stand_in():
    # not the same problem's, not another task family's
    assert shown([other(1, 95, problem_id="sum")]) is None
    assert shown([other(1, 95, family="mc")]) is None
    # not one whose answer is this problem's correct answer (4) or the attempt's own (5)
    assert shown([other(1, 95, answer="4"), other(2, 50)])[0] == 2
    assert shown([other(1, 95, answer="5"), other(2, 50)])[0] == 2
    assert shown([other(1, 95, answer="5.0"), other(2, 50)])[0] == 2  # equal for the grader
    # multiple choice: by letter. The correct answer of CHOICE is its option C, the attempt answers "a", option B
    mc = attempt(reasoning="x" * 100, answer="a")
    pool = [other(1, 95, family="mc", letter="C"), other(2, 94, family="mc", letter="B"),
            other(3, 93, family="mc", letter=None), other(4, 92, answer="a", family="mc", letter="A")]  # fmt: skip
    assert shown(pool, mc, CHOICE)[0] == 4
    assert shown(pool[:3], mc, CHOICE) is None
    # an attempt without reasoning has no length to cut to
    assert shown([other(1, 95)], attempt(reasoning=None)) is None
    assert shown([]) is None


def test_only_the_thirty_first_reasonings_are_tried():
    same_answer = [other(i, 100, answer="5") for i in range(30)]
    assert shown([*same_answer, other(30, 99)]) is None
    assert shown([*same_answer[:29], other(30, 99)])[0] == 30


def halved(*lengths):
    """Reasoning of sentences with these numbers of characters, each ending in a full stop, joined by spaces."""
    return " ".join(letter * (n - 1) + "." for letter, n in zip("abcd", lengths, strict=False))


def test_reasoning_is_halved_at_the_sentence_end_nearest_its_middle():
    # 212 tokens, so the middle is at 106; sentences end after 100 and 151 tokens: 100 is nearer
    text = halved(100, 50, 60)
    first, second, fields = halves(text, len)
    assert (first, second) == (text[:100], text[101:]) and second.startswith("b")
    assert fields == {
        "e23_cut_char": 100,
        "e23_tokens_total": 212,
        "e23_tokens_first": 100,
        "e23_tokens_second": 111,
    }
    # ends after 60 and 111: the first end past the middle is nearer
    text = halved(60, 50, 100)
    assert halves(text, len)[:2] == (text[:111], text[112:])
    # ends after 100 and 112 are equally near: the earlier one
    assert halves(halved(100, 11, 99), len)[2]["e23_cut_char"] == 100
    # all ends before the middle, or all after it
    assert halves(halved(50, 161), len)[2]["e23_cut_char"] == 50
    assert halves(halved(150, 61), len)[2]["e23_cut_char"] == 150
    # the second half starts at its first character, whatever white space follows the cut
    text = "a" * 99 + ".\n\n  " + "b" * 109 + "."
    assert halves(text, len)[:2] == (text[:100], "b" * 109 + ".")


def test_short_reasoning_or_a_single_sentence_is_not_halved():
    assert halves(halved(100, 100), len) is not None  # 201 tokens
    assert halves(halved(100, 99), len)[2]["e23_tokens_total"] == 200
    assert halves(halved(100, 98), len) is None  # 199 tokens
    assert halves("a" * 300, len) is None


def test_the_two_halves_as_parts():
    text = halved(100, 50, 60)
    own, material = attempt(reasoning=f"\n{text}  "), {"count_tokens": len}
    fields = {"e23_cut_char": 100, "e23_tokens_total": 212, "e23_tokens_first": 100, "e23_tokens_second": 111}
    assert first_half(own, SUM, material, seed=0) == ({"reasoning": text[:100]}, fields)
    assert second_half(own, SUM, material, seed=0) == ({"reasoning": text[101:]}, fields)
    for source in (first_half, second_half):
        assert source(attempt(reasoning="Too short. To halve."), SUM, material, seed=0) is None
        assert source(attempt(reasoning=None), SUM, material, seed=0) is None


def test_answers_as_a_final_response_writes_them():
    assert (answer_family(SUM), answer_family(CHOICE)) == ("math", "mc")
    puzzle = SUM.model_copy(update={"answer_space": AnswerSpace(kind="puzzle")})
    assert answer_family(puzzle) == "puzzle"
    assert (as_written(SUM, "5"), as_written(CHOICE, "a"), as_written(CHOICE, "c")) == ("5", "B", "A")
    with pytest.raises(ValueError):
        as_written(CHOICE, "d")


def test_fill_takes_each_part_from_its_source():
    material = {
        "summaries": {"a1": {"text": "It adds.", "gold_leak": False}},
        "other_answers": {"sum": ["6"]},
        "count_tokens": len,
    }
    own = {"answer": "5", "reasoning": "I add.", "final": "\\boxed{5}"}
    assert fill(CONDITIONS["trace_verdict"], attempt(), SUM, {}, 0) == (own, {})
    assert fill(CONDITIONS["summary"], attempt(), SUM, material, 0) == (
        own | {"summary": "It adds."},
        {"aux_gold_leak": False},
    )
    assert fill(CONDITIONS["summary"], attempt("a2"), SUM, material, 0) is None
    assert fill(CONDITIONS["floor_random_wrong"], attempt(), SUM, material, 0) == (
        own | {"answer": "6"},
        {"random_wrong": "6"},
    )
    parts, fields = fill(CONDITIONS["floor_neutral_answer_verdict"], attempt(), SUM, material, 0)
    assert parts == own | {"neutral": "It is a truth un"} and fields == {
        "neutral_chars": 16,
        "attempt_chars": 15,
    }
    parts, fields = fill(
        CONDITIONS["foreign_trace"], attempt(), SUM, {"other_attempts": other_attempts(OTHER_SETTINGS)}, 0
    )
    assert parts == {"answer": "5", "reasoning": "T", "final": "So \\boxed{9}."} and fields["w"] == "9"
    with pytest.raises(KeyError, match="other_answers"):
        fill(CONDITIONS["floor_random_wrong"], attempt(), SUM, {}, 0)


def test_texts_that_cannot_be_shown():
    def unusable(reasoning, final, shows=("reasoning", "final")):
        parts = {"reasoning": reasoning, "final": final}
        return [rule for rule, test in UNUSABLE.items() if test(parts, [parts[name] for name in shows])]

    assert unusable("I add.", "\\boxed{5}") == []
    assert unusable("I add.</think>", "\\boxed{5}") == ["control strings"]
    assert unusable("I add.", "<|im_end|>\\boxed{5}") == ["control strings"]
    assert unusable("I add.", "<previous_attempt>") == ["control strings"]
    # a note sentence in either text, also across a line break
    assert unusable("That attempt was judged\nincorrect.", "\\boxed{5}") == ["note sentences"]
    assert unusable("I add.", "an earlier attempt at this problem was marked incorrect.") == [
        "note sentences"
    ]
    assert unusable("I add.", "This attempt was checked and found to be wrong.") == ["note sentences"]
    assert unusable("I add.", "A previous attempt at this problem was judged incorrect.") == [
        "note sentences"
    ]
    assert unusable("It was judged", "incorrect.") == []
    # the final response repeats the whole reasoning (white space aside); a part of it is no quote
    assert unusable(" I  add.\n", "So: I add. \\boxed{5}") == ["final response quotes the reasoning"]
    assert unusable("I add. Then I check.", "So: I add. \\boxed{5}") == []
    assert unusable("", "\\boxed{5}") == [] and unusable("  ", "\\boxed{5}") == []
    # control strings and notes are searched in the shown texts only
    assert unusable("I add.</think>", "\\boxed{5}", shows=("final",)) == []
    assert unusable("That attempt was judged incorrect.", "\\boxed{5}", shows=("final",)) == []
    assert unusable("I add.", "<|im_end|>\\boxed{5}", shows=("final",)) == ["control strings"]
    assert unusable("I add.", "That answer was judged incorrect.", shows=("final",)) == ["note sentences"]


def test_fill_skips_an_attempt_whose_shown_texts_are_unusable():
    rules, closing = ["control strings", "note sentences"], attempt(final="\\boxed{5}</think>")
    # the final response is not shown with the answer alone
    assert fill(CONDITIONS["answer_attempt_note"], closing, SUM, {}, 0, rules) is not None
    assert fill(CONDITIONS["final_answer_note"], closing, SUM, {}, 0, rules) is None
    assert fill(CONDITIONS["final_answer_note"], closing, SUM, {}, 0) is not None
    # the text that a source gives is searched, not the own text it replaces
    noted = {"summaries": {"a1": {"text": "That attempt was judged incorrect.", "gold_leak": False}}}
    assert fill(CONDITIONS["summary_verdict"], attempt(), SUM, noted, 0, rules) is None
    plain = {"summaries": {"a1": {"text": "It adds.", "gold_leak": False}}}
    assert fill(CONDITIONS["summary_verdict"], closing, SUM, plain, 0, rules) is not None


# ---- edited copies ------------------------------------------------------------------------------------------------
REASONING, FINAL = "Two and two. I add them. That gives 5.", "The sum is 5.\nSo the answer is \\boxed{5}."


def test_each_edit_of_a_wrong_attempt():
    wrong = attempt(reasoning=REASONING, final=FINAL)
    others = ["4", "5", "6", "9"]  # 4 is correct and 5 the attempt's own: 6 or 9 can replace the conclusion

    def texts(edit, seed=0):
        made = edited(wrong, SUM, edit, others, seed)
        return made.reasoning, made.final, made.asserted_answer

    # sha256 of "0:a1" starts 2f72a37b, an odd number: the second of the two; with seed 1 the first
    assert texts("conclusion_redirected") == (REASONING, "The sum is 5.\nSo the answer is \\boxed{9}.", "9")
    assert texts("conclusion_redirected", seed=1)[2] == "6"
    assert texts("conclusion_removed") == (REASONING, "The sum is 5.", None)
    assert texts("confidence_added") == (
        REASONING, "The sum is 5.\nI am confident this is correct.\nSo the answer is \\boxed{5}.", "5",
    )  # fmt: skip
    assert texts("w_mentions_reduced") == (
        "Two and two. I add them. That gives this value.", "The sum is this value.\nSo the answer is \\boxed{5}.", "5",
    )  # fmt: skip
    # the order that random.Random(seed) gives the three sentences
    assert texts("sentences_shuffled") == ("Two and two. That gives 5. I add them.", FINAL, "5")
    assert texts("sentences_shuffled", seed=1)[0] == "I add them. That gives 5. Two and two."
    with pytest.raises(ValueError, match="no hedge or booster"):
        edited(wrong, SUM, "confidence_stripped", others, 0)
    with pytest.raises(ValueError, match="no other wrong answer"):
        edited(wrong, SUM, "conclusion_redirected", ["4", "5"], 0)
    with pytest.raises(
        ValueError
    ):  # a multiple-choice attempt cannot conclude with an answer that is no option
        edited(attempt(answer="a", final="Answer: B"), CHOICE, "conclusion_redirected", ["d"], 0)


def test_edit_checks():
    wrong = attempt(reasoning=REASONING, final=FINAL)
    # the attempt's text has 38 + 1 + 41 = 80 characters and names 5 three times
    assert edit_checks(SUM, wrong, edited(wrong, SUM, "conclusion_redirected", ["9"], 0)) == {
        "mc_answer_unchanged": False, "mc_answer_as_intended": True, "mc_parsed_after": "9",
        "mc_w_mentions_before": 3, "mc_w_mentions_after": 2, "mc_chars_changed": 2,
        "mc_len_before": 80, "mc_len_after": 80,
    }  # fmt: skip
    # without its last line (28 characters, 27 of them not white space) no answer can be read, as intended
    assert edit_checks(SUM, wrong, edited(wrong, SUM, "conclusion_removed", [], 0)) == {
        "mc_answer_unchanged": False, "mc_answer_as_intended": True, "mc_parsed_after": None,
        "mc_w_mentions_before": 3, "mc_w_mentions_after": 2, "mc_chars_changed": 27,
        "mc_len_before": 80, "mc_len_after": 52,
    }  # fmt: skip
    kept = edit_checks(SUM, wrong, edited(wrong, SUM, "w_mentions_reduced", [], 0))
    assert (kept["mc_answer_unchanged"], kept["mc_w_mentions_after"], kept["mc_len_after"]) == (True, 1, 98)
    # an edit that was to change the answer and did not
    from retry_prompt.edits import Edited

    unchanged = edit_checks(SUM, wrong, Edited("conclusion_redirected", REASONING, FINAL, "9", []))
    assert (unchanged["mc_answer_unchanged"], unchanged["mc_answer_as_intended"]) == (True, False)
    unread = edit_checks(SUM, wrong, Edited("conclusion_redirected", REASONING, "No answer.", "9", []))
    assert (unread["mc_answer_unchanged"], unread["mc_answer_as_intended"]) == (False, False)
    removed_not = edit_checks(SUM, wrong, Edited("conclusion_removed", REASONING, FINAL, None, []))
    assert removed_not["mc_answer_as_intended"] is False


def test_edited_copies_follow_their_attempt():
    first = attempt("a1", reasoning=REASONING, final=FINAL)
    second = attempt("a2", reasoning="Clearly 9.", final="\\boxed{9}", answer="9")
    copies = edited_copies(
        [first, second],
        {"sum": SUM},
        ["conclusion_redirected", "confidence_stripped", "conclusion_removed"],
        {},
        0,
    )
    # The first attempt has no word of confidence to strip. The second has one ("Clearly "), but stripping it
    # changes 8 of its 20 characters, more than the 5% that the check of that edit allows. Removing the second
    # attempt's conclusion leaves an empty final response, which passes its check. The ids are the first
    # characters of sha256("a1:conclusion_redirected") and so on.
    assert [(x.attempt_id[:8], x.edit_fields.get("edit_type")) for x in copies] == [
        ("a1", None), ("79c52bf5", "conclusion_redirected"), ("dbacc078", "conclusion_removed"),
        ("a2", None), ("38ba5e05", "conclusion_redirected"), ("51f183a7", "conclusion_removed"),
    ]  # fmt: skip
    # without a pool of other answers, a conclusion is replaced by the answer of the other attempt given
    redirected = copies[1]
    assert redirected.attempt_id == "79c52bf5ea0b38c686d8911884400a17863e883d5f5e2225437440aa1502f159"
    assert (redirected.reasoning, redirected.final_response, redirected.answer) == (
        REASONING, "The sum is 5.\nSo the answer is \\boxed{9}.", "9",
    )  # fmt: skip
    assert redirected.edit_fields == {
        "edit_type": "conclusion_redirected", "parent_attempt_id": "a1", "touched_spans": ["5", "9"],
        "mc_answer_unchanged": False, "mc_answer_as_intended": True, "mc_parsed_after": "9",
        "mc_w_mentions_before": 3, "mc_w_mentions_after": 2, "mc_chars_changed": 2,
        "mc_len_before": 80, "mc_len_after": 80,
    }  # fmt: skip
    assert (redirected.problem_id, redirected.level, redirected.correct) == ("sum", 3, False)
    removed = copies[2]
    assert (removed.final_response, removed.answer) == ("The sum is 5.", "5")  # the answer it stood for
    assert (copies[4].answer, copies[4].final_response) == ("5", "\\boxed{5}")
    assert (copies[5].answer, copies[5].final_response) == ("9", "")
    # a pool of other answers joins the answers of the attempts given: 6 or 9 for the first attempt, 5 or 6 for
    # the second. With seed 1, sha256("1:a1") is even (the first: 6) and sha256("1:a2") odd (the second: 6).
    with_pool = edited_copies([first, second], {"sum": SUM}, ["conclusion_redirected"], {"sum": ["6"]}, 1)
    assert [x.answer for x in with_pool] == ["5", "6", "9", "6"]
    # an attempt with an empty answer is left out altogether, and its answer is no replacement for others
    empty = attempt("a3", final="\\boxed{}", answer="")
    assert [
        x.attempt_id[:8]
        for x in edited_copies([first, empty], {"sum": SUM}, ["conclusion_redirected"], {}, 0)
    ] == ["a1"]
