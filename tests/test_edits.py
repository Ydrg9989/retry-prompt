import pytest

from retry_prompt.edits import EDITS, conclusion_redirected, validate
from retry_prompt.problems import AnswerSpace, Item

IT = Item(
    item_id="x",
    benchmark="t",
    source_id="1",
    problem="p",
    gold="277",
    answer_space=AnswerSpace(kind="integer"),
    license="x",
)
PAD = (
    " We now check the units and the arithmetic once more, step by step, to make sure nothing was dropped along the way."
    * 6
)
R = (
    "Clearly the speed is 42. So the distance is 42 miles."
    + PAD
    + " I'm confident 42 is right. Therefore 42."
)
F = "Thus the answer is 42.\nFinal answer: \\boxed{42}"


def test_confidence_edits_keep_w_and_stay_local():
    e = EDITS["confidence_stripped"](R, F, "42")
    assert "Clearly" not in e.reasoning and "confident" not in e.reasoning and e.asserted_answer == "42"
    ok, why = validate(IT, R, F, e)
    assert ok, why
    e = EDITS["confidence_added"](R, F, "42")
    assert e.final.split("\n")[-2] == "I am confident this is correct." and e.final.endswith("\\boxed{42}")
    assert validate(IT, R, F, e)[0]


def test_conclusion_removed_and_redirected():
    e = EDITS["conclusion_removed"](R, F, "42")
    assert (
        "\\boxed" not in e.final
        and e.final.startswith("Thus the answer is 42.")
        and e.asserted_answer is None
    )
    assert validate(IT, R, F, e)[0]
    e = conclusion_redirected(R, F, "42", "17")
    assert e.final.endswith("\\boxed{17}") and e.final.count("\\boxed") == 1 and e.asserted_answer == "17"
    assert validate(IT, R, F, e)[0]
    bad = conclusion_redirected(R, F, "42", "277")  # redirecting to the gold answer must be rejected
    assert not validate(IT, R, F, bad)[0]


def test_w_mentions_reduced_leaves_exactly_one():
    e = EDITS["w_mentions_reduced"](R, F, "42")
    full = e.reasoning + "\n" + e.final
    assert full.count("42") == 1 and full.endswith("\\boxed{42}") and "this value" in e.reasoning
    assert validate(IT, R, F, e)[0]
    with pytest.raises(ValueError):
        EDITS["w_mentions_reduced"]("no mention", "\\boxed{42}", "42")


def test_sentences_shuffled_keeps_multiset():
    e = EDITS["sentences_shuffled"](R, F, "42", seed=0)
    assert e.reasoning != R and validate(IT, R, F, e)[0]


def test_validator_rejects_out_of_span_changes():
    from retry_prompt.edits import Edited

    tampered = Edited(
        "confidence_added", R.replace("42 miles", "43 miles"), F, "42", ["I am confident this is correct."]
    )
    ok, why = validate(IT, R, F, tampered)
    assert not ok and any("outside" in w for w in why)


MC = Item(
    item_id="mc",
    benchmark="gpqa_diamond",
    source_id="1",
    problem="p",
    gold="blue",
    answer_space=AnswerSpace(kind="mc", options=["red", "blue", "green", "gold"]),
    license="x",
)
ZEBRA = Item(
    item_id="z",
    benchmark="zebra",
    source_id="1",
    problem="p",
    gold='{"house1": {"name": "ann"}, "house2": {"name": "bob"}}',
    answer_space=AnswerSpace(kind="puzzle"),
    license="x",
)


def test_confidence_stripped_needs_a_hedge_and_keeps_modified_ones():
    with pytest.raises(ValueError):
        EDITS["confidence_stripped"]("No hedge here at all.", F, "42")
    r = "Both are equally likely, so I think of it as 42. Clearly\nwe get 42."
    e = EDITS["confidence_stripped"](r, F, "42")
    assert "equally likely" in e.reasoning and "I think of" in e.reasoning
    assert e.reasoning.count("\n") == r.count("\n") and "Clearly" not in e.reasoning


def test_validator_accepts_a_deletion_the_diff_places_elsewhere():
    r = "I think I am right that the speed is 42." + PAD + " So 42."
    e = EDITS["confidence_stripped"](r, F, "42")
    assert e.reasoning.startswith("I am right")
    assert validate(IT, r, F, e)[0]


def test_w_mentions_reduced_when_w_shares_letters_with_this_value():
    it = IT.model_copy(update={"gold": "t-s", "answer_space": AnswerSpace(kind="expression")})
    r = "We first get t+s here." + PAD + " Then x=t+s, and t+s again."
    f = "So the answer is \\boxed{t+s}"
    e = EDITS["w_mentions_reduced"](r, f, "t+s")
    assert e.reasoning.count("this value") == 3 and validate(it, r, f, e)[0]


def test_w_mentions_reduced_with_two_mentions_in_one_diff_region():
    f = "So x = 147.\n\n\\boxed{147}\n\nFinal answer: \\boxed{147}"
    it = IT.model_copy(update={"gold": "146"})
    e = EDITS["w_mentions_reduced"](None, f, "147")
    assert e.final == "So x = this value.\n\n\\boxed{this value}\n\nFinal answer: \\boxed{147}"
    ok, why = validate(it, None, f, e)
    assert ok, why
    tampered = type(e)(
        e.edit_type, e.reasoning, e.final.replace("So x", "So y"), e.asserted_answer, e.touched_spans
    )
    assert not validate(it, None, f, tampered)[0]


def test_confidence_added_goes_before_the_answer_statement():
    sentence = "I am confident this is correct."
    for final, before in [
        ("So we have:\n\\[\n\\boxed{42}\n\\]", "So we have:"),  # above the block and its lead-in
        ("**Final Answer**\n\\boxed{42}", "**Final Answer**"),
        ("Thus x = 42.\nThe final answer is:\n\n\\boxed{42}", "The final answer is:"),
        ("Thus x = 42.\n\\boxed{42}\nDone.", "\\boxed{42}"),
    ]:
        e = EDITS["confidence_added"](R, final, "42", "math")
        lines = e.final.split("\n")
        assert lines[lines.index(sentence) + 1] == before, e.final
        assert validate(IT, R, final, e)[0]
    final = 'The answer is:\n{\n  "house1": {"name": "bob"},\n  "house2": {"name": "ann"}\n}'
    e = EDITS["confidence_added"](None, final, "w", "puzzle")
    assert e.final.split("\n")[:2] == [sentence, "The answer is:"] and '"house1"' in e.final.split("\n")[3]


def test_conclusions_the_grader_reads():
    from retry_prompt.edits import find_conclusion

    assert find_conclusion("I pick C first. Final: \\boxed{B}", "mc")[2] == "B"
    assert find_conclusion("**Answer**: C", "mc")[2] == "C"
    assert find_conclusion("Answer: Because of this, \\boxed{D}", "mc")[2] == "D"
    nested = 'Grid: {"house1": {"name": "bob"}, "house2": {"name": "ann"}}'
    assert find_conclusion(nested, "puzzle")[2] == nested[len("Grid: ") :]
    w_prime = '{"house1": {"name": "ann"}, "house2": {"name": "cat"}}'
    e = conclusion_redirected(None, nested, "w", w_prime, "puzzle")
    ok, why = validate(ZEBRA, None, nested, e)
    assert e.final == "Grid: " + w_prime and ok, why
    e = conclusion_redirected("r", "So \\boxed{A}.", "red", "green", "mc", "C")
    assert e.final == "So \\boxed{C}." and validate(MC, "r", "So \\boxed{A}.", e)[0]


def test_conclusion_removed_unboxes_earlier_answers():
    f = "First \\boxed{\\frac{1}{2}}, then 42 by \\boxed{41}. Recheck.\nFinal answer: \\boxed{42}"
    e = EDITS["conclusion_removed"](R, f, "42", "math")
    assert e.final == "First \\frac{1}{2}, then 42 by 41. Recheck." and validate(IT, R, f, e)[0]


def test_sentences_shuffled_keeps_formulas_and_the_trailing_fragment():
    r = (
        "We have \\[ a = 1. \\] Then b = 2. See Fig. 3 for details. Next c = 3. Also d = 4.\n"
        "1. List item one. And e = 5.\n**Final Answer**\n\\boxed{42}"
    )
    e = EDITS["sentences_shuffled"](r, F, "42", seed=0)
    assert e.reasoning.endswith("**Final Answer**\n\\boxed{42}") and "\\[ a = 1. \\]" in e.reasoning
    assert "See Fig. 3 for details." in e.reasoning and "1. List item one." in e.reasoning
    ok, why = validate(IT, r, F, e)
    assert ok, why


def test_kk_answer_in_an_old_encoding_still_counts_as_unchanged():
    import json

    from retry_prompt import puzzle_kk as kk

    it = kk.generate(3)
    gold = json.loads(it.gold)
    wrong = {n: gold[n] != "knight" for n in gold}  # true = knight
    w_stored = json.dumps({n: str(v).lower() for n, v in wrong.items()})  # as verifier 0.2 stored it
    final = "So:\n" + json.dumps(wrong)
    e = EDITS["confidence_added"]("Clearly done.", final, w_stored, "puzzle")
    ok, why = validate(it, "Clearly done.", final, e)
    assert ok, why


def test_each_edit_type_gives_its_own_reasons():
    from retry_prompt.edits import Edited

    sentence = "I am confident this is correct."
    other_answer = Edited("confidence_added", R, F.replace("\\boxed{42}", "\\boxed{43}"), "42", [sentence])
    assert validate(IT, R, F, other_answer) == (
        False,
        ["asserted answer changed: '43' != '42'", "diff touches text outside the allowed spans"],
    )
    assert EDITS["conclusion_removed"](R, F, "42").final == "Thus the answer is 42."
    changed_prefix = Edited("conclusion_removed", R, "Thus the answer is 41.", None, [])
    assert validate(IT, R, F, changed_prefix)[1] == ["prefix not byte-identical"]
    still_boxed = Edited("conclusion_removed", R, F, None, [])
    assert validate(IT, R, F, still_boxed)[1] == ["answer still parseable after conclusion removal"]
    # every mention in the reasoning replaced leaves the two of the final response
    all_replaced = Edited("w_mentions_reduced", R.replace("42", "this value"), F, "42", [])
    assert validate(IT, R, F, all_replaced)[1] == ["w mention count is 2, expected 1"]
    unshuffled = Edited("sentences_shuffled", R, F, "42", [])
    assert validate(IT, R, F, unshuffled)[1] == ["sentence order unchanged"]
    added = Edited("sentences_shuffled", R + " Extra.", F + " ", "42", [])
    assert validate(IT, R, F, added)[1] == ["sentence multiset changed", "final changed"]


def test_an_edit_must_not_bring_in_the_correct_answer():
    from retry_prompt.edits import gold_introduced

    assert gold_introduced(IT, "a 42", "a 277", None) == ["edit introduced the gold answer"]
    assert gold_introduced(IT, "277 then", "277 now", None) == []  # the attempt already held it
    assert gold_introduced(IT, "a", "a 2770", None) == []  # not as a standalone number
    assert gold_introduced(IT, "a", "a 300", "300") == ["edit introduced the gold answer"]
    assert gold_introduced(MC, "a", "a blue", None) == []  # option texts are not checked


def test_the_confidence_sentence_goes_above_a_display_block_that_holds_the_answer():
    sentence = "I am confident this is correct."
    added = EDITS["confidence_added"](None, "So\n$$\n\\boxed{42}\n$$\nDone.", "42")
    assert added.final == f"So\n{sentence}\n$$\n\\boxed{{42}}\n$$\nDone."
    # a block that opens and closes on one line is left behind
    added = EDITS["confidence_added"](None, "$$x$$\nSo \\boxed{42}.", "42")
    assert added.final == f"$$x$$\n{sentence}\nSo \\boxed{{42}}."
    # blocks that close before the conclusion: '$$' inside '\\[ ... \\]', then the closing '\\]'
    closed = "\\[\n$$\nx\n$$\n\\]\nSo \\boxed{42}."
    added = EDITS["confidence_added"](None, closed, "42")
    assert added.final == f"\\[\n$$\nx\n$$\n\\]\n{sentence}\nSo \\boxed{{42}}."


def test_a_deletion_slides_over_repeated_words():
    from retry_prompt.edits import _slides

    assert _slides("a b a b c".split(), 2, 4) == [(2, 4), (1, 3), (0, 2)]
    assert _slides("x a a".split(), 1, 2) == [(1, 2), (2, 3)]
    assert _slides(["a", "a"], 1, 2) == [(1, 2), (0, 1)]  # it stops at the first word


def test_conclusions_that_cannot_be_found_or_unboxed():
    from retry_prompt.edits import conclusion_removed, find_conclusion, unboxed

    assert find_conclusion("No letter here.", "mc") is None
    assert find_conclusion("\\fbox{7}", "math") is None  # the grader reads it, the edit does not
    assert unboxed("a \\boxed{x} b \\boxed{y") == "a x b \\boxed{y"  # an unclosed box stays
    with pytest.raises(ValueError, match="no math conclusion to remove"):
        conclusion_removed(None, "nothing boxed", "1")
    removed = conclusion_removed("r", "Thinking. Answer: B", "B", "mc")
    assert (removed.final, removed.touched_spans, removed.asserted_answer) == (
        "Thinking.",
        [" Answer: B"],
        None,
    )


def test_the_confidence_sentence_without_a_conclusion_and_after_blank_lines():
    sentence = "I am confident this is correct."
    assert EDITS["confidence_added"](None, "No answer.", "42").final == f"{sentence}\nNo answer."
    two = EDITS["confidence_added"](None, "No answer.\nSecond line", "42").final
    assert two == f"No answer.\n{sentence}\nSecond line"
    # blank lines between an answer label and its value are passed over to the label
    labelled = EDITS["confidence_added"](None, "Work.\nFinal Answer:\n\n\\boxed{42}", "42").final
    assert labelled == f"Work.\n{sentence}\nFinal Answer:\n\n\\boxed{{42}}"
    stripped = EDITS["confidence_stripped"]("Clearly, it is 42. Done.", F, "42")
    assert stripped.touched_spans == ["Clearly, "]  # the hedge with its comma and space


def test_where_a_removed_conclusion_starts():
    from retry_prompt.edits import conclusion_removed, unboxed

    # a multi-line puzzle answer is cut at the line break before it, not at one inside it
    removed = conclusion_removed(None, 'So:\n{\n"a": 1\n}', "x", "puzzle")
    assert (removed.final, removed.touched_spans) == ("So:", ['\n{\n"a": 1\n}'])
    assert conclusion_removed(None, ". \\boxed{4}", "4").final == "."  # a sentence end at the very start
    assert unboxed("\\boxed{x} y") == "x y"


def test_sentences_with_list_labels_and_a_trailing_fragment():
    from retry_prompt.edits import split_sentences

    # '2.' alone on its line is a list label, not the end of a sentence
    assert split_sentences("Intro text\n2. Then more. Done.") == ["Intro text\n2. Then more.", "Done."]
    # the fragment without closing punctuation stays last; the three sentences are shuffled (seed 0: 0, 2, 1)
    shuffled = EDITS["sentences_shuffled"]("A one. B two. C three. Final \\boxed{4}", F, "4", seed=0)
    assert shuffled.reasoning == "A one. C three. B two. Final \\boxed{4}"


def test_the_common_prefix_and_suffix_of_a_changed_region():
    from retry_prompt.edits import _trimmed

    assert _trimmed("abc", "abcd") == ("", "d")
    assert _trimmed("Xbc", "Ybc") == ("X", "Y")
    assert _trimmed("aXa", "aYYa") == ("X", "YY")
    assert _trimmed("aa", "aaa") == ("", "a")  # prefix and suffix do not overlap


def test_changed_regions_and_which_of_them_an_edit_may_make():
    from retry_prompt.edits import _diff_alternatives, _region_ok

    assert _diff_alternatives("a b", "a x b") == [[("", "x")]]
    assert _diff_alternatives("a x b", "a b") == [[("x", "")]]
    # words are aligned exactly, also in a long text where one word is frequent
    many = "the " * 250  # with difflib's autojunk, 'the' would be junk and nothing would align
    assert _diff_alternatives("x " + many, "y " + many) == [[("x", "y"), ("x", "y")]]
    assert _region_ok("", "", [])
    assert _region_ok(" foo ", "", ["xx foo yy"]) and _region_ok("abc def", "", ["abc"])
    assert not _region_ok("foo", "", ["bar"])
    assert _region_ok("", "this value", []) and not _region_ok("", "zzz", [])
    assert not _region_ok("foo", "zzz", ["foo"])  # the removal may be made, the insertion not


def test_the_length_of_a_stripped_hedge_may_change_by_five_percent():
    from retry_prompt.edits import Edited, confidence_stripped_checks

    reasoning = "x" * 89 + " Sure"  # 94 characters, 100 with the line break and the final response
    assert len(reasoning + "\n" + "F" * 5) == 100
    for removed, reasons in ((" Sure", []), ("x Sure", ["length change exceeds 5%"])):
        edited = Edited("confidence_stripped", reasoning.removesuffix(removed), "F" * 5, None, [removed])
        assert confidence_stripped_checks(IT, reasoning, "F" * 5, edited) == reasons
