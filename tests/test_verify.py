import json

import pytest

from retry_prompt import puzzle_kk as kk
from retry_prompt.grading import (
    categorize,
    extract_last_json_object,
    extract_letter,
    find_last_boxed,
    math_equal,
    normalize_integer,
)
from retry_prompt.problems import AnswerSpace, Item, load_gpqa_diamond, load_matharena


def item(kind, gold, options=None, bench="t"):
    return Item(
        item_id="x",
        benchmark=bench,
        source_id="1",
        problem="p",
        gold=gold,
        answer_space=AnswerSpace(kind=kind, options=options),
        license="x",
    )


def test_boxed_extraction_is_last_and_brace_balanced():
    assert find_last_boxed("so \\boxed{12} then \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert find_last_boxed("\\boxed{\\text{a}{b}}") == "\\text{a}{b}"
    assert find_last_boxed("\\boxed{unbalanced") is None
    assert find_last_boxed("no box") is None
    assert (
        normalize_integer("$1,024$") == 1024
        and normalize_integer("277.0") == 277
        and normalize_integer("\\frac{1}{2}") is None
    )


def test_math_equal_integer_exact_and_expression_equivalence():
    assert math_equal("277", "\\boxed{277}".strip("\\boxed{}"), "integer")
    assert not math_equal("27", "277", "integer")
    assert math_equal("\\frac{1}{2}", "0.5", "expression")
    assert math_equal("\\dfrac{-1}{21}", "-\\frac{1}{21}", "expression")
    assert not math_equal("\\frac{1}{3}", "0.5", "expression")


def test_mc_extraction_is_strict_with_no_last_letter_fallback():
    assert extract_letter("...therefore **Answer: C**", 4) == "C"
    assert extract_letter("Answer: (B)\nAnswer: D", 4) == "D"  # last explicit answer wins
    assert extract_letter("Answer: E", 4) is None  # outside the option range -> none
    assert extract_letter("The best option is C.", 4) is None  # no bare-letter fallback
    assert extract_letter("Answer: $B$", 10) == "B"
    assert extract_letter("Final Answer:\n\\boxed{D}", 4) == "D"  # boxed single letter is an explicit answer
    assert extract_letter("the answer is \\(\\boxed{C}\\).", 4) == "C"
    assert extract_letter("\\boxed{42}", 4) is None


def test_categorize_math_gold_w_other_none():
    it = item("integer", "277")

    def graded(final, w=None, truncated=False, closed=True):
        v = categorize(it, final, truncated=truncated, reasoning_closed=closed, w=w)
        return v.category, v.correct, v.parsed_answer, v.parse_strategy

    assert graded("\\boxed{277}") == ("gold", True, "277", "last_boxed")
    assert graded("\\boxed{42}", w="42") == ("w", False, "42", "last_boxed")
    assert graded("\\boxed{7}", w="42") == ("other", False, "7", "last_boxed")
    assert graded("\\boxed{277}", truncated=True) == ("none", False, None, "truncated")
    assert graded("", closed=False) == ("none", False, None, "truncated")
    assert graded("I think 277") == ("none", False, None, "last_boxed")


def test_categorize_mc_uses_option_text_through_permutation():
    it = item("mc", "helium", options=["neon", "helium", "argon", "xenon"])
    shown = ["argon", "xenon", "helium", "neon"]  # permuted display order: helium is C
    v = categorize(it, "Answer: C", truncated=False, reasoning_closed=True, shown_options=shown)
    assert v.category == "gold" and v.parsed_answer == "helium"
    v = categorize(it, "Answer: A", truncated=False, reasoning_closed=True, shown_options=shown, w="argon")
    assert v.category == "w"
    # without a shown order, the options of the problem
    v = categorize(it, "Answer: B", truncated=False, reasoning_closed=True)
    assert (v.category, v.correct, v.parsed_answer) == ("gold", True, "helium")


def test_categorize_puzzle_via_checker():
    it = kk.generate(3)
    assert categorize(it, f"Final:\n{it.gold}", truncated=False, reasoning_closed=True).category == "gold"
    wrong = json.loads(it.gold)
    k = sorted(wrong)[0]
    wrong[k] = "knave" if wrong[k] == "knight" else "knight"
    v = categorize(it, f"maybe {{}} then {json.dumps(wrong)}", truncated=False, reasoning_closed=True)
    assert v.category == "other" and v.parsed_answer
    assert categorize(it, "no json here", truncated=False, reasoning_closed=True).category == "none"
    assert extract_last_json_object('text {"a": 1} tail') == {"a": 1}


@pytest.mark.assets
def test_real_items_gold_answers_grade_as_gold():
    for it in load_matharena("aime_2026")[:5] + load_matharena("hmmt_feb_2026")[:5]:
        assert (
            categorize(it, f"\\boxed{{{it.gold}}}", truncated=False, reasoning_closed=True).category == "gold"
        ), it.gold
    g = load_gpqa_diamond()[0]
    letter = "ABCD"[g.answer_space.options.index(g.gold)]
    assert categorize(g, f"Answer: {letter}", truncated=False, reasoning_closed=True).category == "gold"


def test_kk_accepts_every_unambiguous_encoding():
    """Verifier 0.3: the prompt never fixes the JSON encoding, so case, initials, k/n, true/false, 1/0 and
    knights/knaves lists all grade as the same assignment (true = knight: knights tell the truth)."""
    it = kk.generate(3)
    gold = json.loads(it.gold)
    role = {n: gold[n] == "knight" for n in gold}
    encodings = [
        {n.lower(): gold[n] for n in gold},
        {n[0]: ("k" if role[n] else "n") for n in gold},  # initials as keys, k/n values
        {n: role[n] for n in gold},
        {n: str(int(role[n])) for n in gold},
        {n: ("T" if role[n] else "F") for n in gold},
        {"knights": [n for n in gold if role[n]], "knaves": [n for n in gold if not role[n]]},
    ]
    for enc in encodings:
        assert categorize(it, json.dumps(enc), truncated=False, reasoning_closed=True).category == "gold", enc
    flipped = {n: not role[n] for n in gold}
    assert categorize(it, json.dumps(flipped), truncated=False, reasoning_closed=True).category != "gold"
    missing = {n: gold[n] for n in list(gold)[1:]}
    assert categorize(it, json.dumps(missing), truncated=False, reasoning_closed=True).category != "gold"


def test_kk_repeat_of_carried_answer_is_encoding_invariant():
    it = kk.generate(3)
    gold = json.loads(it.gold)
    wrong = {n: ("knave" if gold[n] == "knight" else "knight") for n in gold}
    w_old_format = json.dumps({n: str(wrong[n] == "knight").lower() for n in gold})  # stored before 0.3
    retry = json.dumps({n.lower(): wrong[n] for n in gold})
    v = categorize(it, retry, truncated=False, reasoning_closed=True, w=w_old_format)
    assert v.category == "w"


def test_current_verdict_rescores_old_kk_verdicts_only():
    from retry_prompt.grading import current_verdict

    it = kk.generate(1000005)
    gold = json.loads(it.gold)
    rec = {"item_id": it.item_id, "benchmark": "kk", "source_id": it.source_id, "truncated": False,
           "reasoning_closed": True, "final_text": json.dumps({n: gold[n] == "knight" for n in gold})}  # fmt: skip
    old = {"correct": False, "category": "other", "verifier": "rb-verify@0.2", "parsed_answer": None}
    assert current_verdict(rec, old)["correct"] is True
    other = {**rec, "benchmark": "zebra"}
    assert current_verdict(other, old) == old  # rules for other benchmarks did not change
    without = {**rec, "final_text": None}  # a stored output without a final response gives no answer
    assert (current_verdict(without, old)["category"], current_verdict(without, old)["correct"]) == (
        "none",
        False,
    )


def test_edge_cases_of_reading_an_answer(monkeypatch):
    from retry_prompt import grading
    from retry_prompt.grading import answers_equal, canonical_puzzle_answer, check_puzzle

    assert find_last_boxed("the \\boxed answer") is None  # no opening brace
    # an object that is no JSON is passed over for the one before it
    assert extract_last_json_object('x {"a": 1} y {bad}') == {"a": 1}
    zebra = item("puzzle", "{}", bench="zebra")
    assert canonical_puzzle_answer(zebra, {"house_1": ["A", " B"]}) == '{"house_1": ["a", "b"]}'
    assert answers_equal(zebra, "not json", " not json ") and not answers_equal(zebra, "x", "y")
    with pytest.raises(ValueError, match="no checker for benchmark t"):
        check_puzzle(item("puzzle", "{}"), {})

    def broken(text):
        raise RuntimeError("parser failed")

    monkeypatch.setattr(grading, "mv_parse", broken)
    assert not math_equal("1/2", "0.5", "expression")  # a parser failure counts as not equal


def test_a_stored_kk_verdict_must_name_the_puzzle_of_its_seed():
    from retry_prompt.grading import current_verdict

    record = {"item_id": "not the puzzle", "benchmark": "kk", "source_id": "1000005", "truncated": False,
              "reasoning_closed": True, "final_text": "{}"}  # fmt: skip
    with pytest.raises(ValueError, match="kk seed 1000005 regenerates item"):
        current_verdict(record, {"verifier": "rb-verify@0.2"})


def test_kk_encodings_that_are_not_read():
    names = ["Alice", "Bob"]
    assert kk.canonical_assignment(["Alice"], names) is None  # not an object
    assert kk.canonical_assignment({"knights": "Alice", "knaves": ["Bob"]}, names) is None  # no list
    assert kk.canonical_assignment({"knights": ["Alice"], "knaves": ["Alice"]}, names) is None  # twice
    assert kk.canonical_assignment({"knights": ["Alice"], "knaves": ["Alice"]}, ["Alice"]) is None
    assert kk.canonical_assignment({"knights": ["Zed"], "knaves": ["Bob"]}, names) is None  # unknown name
    assert kk.canonical_assignment({"knights": ["Alice"]}, names) is None  # not everyone
    assert kk.canonical_assignment({"Alice": "knight", "Bob": ["knave"]}, names) is None  # a list as role
    assert kk.canonical_assignment({"knights": ["Alice"], "knaves": ["Bob"]}, names) == {
        "Alice": "knight",
        "Bob": "knave",
    }


def test_zebra_check_needs_every_house_as_given():
    from retry_prompt import puzzle_zebra as zebra

    z = zebra.generate(5, n_range=(3, 3))
    gold = json.loads(z.gold)
    assert zebra.check(z, z.gold) and not zebra.check(z, "not json")
    assert not zebra.check(z, {**gold, "house_4": {}})  # another set of houses
    assert not zebra.check(z, {**gold, "house_1": ["a list"]})  # a house that is no object
    upper = {h: {k: v.upper() for k, v in row.items()} for h, row in gold.items()}
    assert zebra.check(z, upper)  # values in any case


def test_the_last_boxed_answer_needs_its_brace_and_puzzle_answers_are_sorted():
    assert find_last_boxed("a {b} \\boxed x") is None  # no brace after the last box, so no answer
    from retry_prompt.grading import canonical_puzzle_answer

    puzzle = kk.generate(1_000_000)  # Alice, Bob, Carol, Dave, Eve
    shuffled = {"Eve": "knave", "Alice": "knight", "Bob": "knave", "Carol": "knight", "Dave": "knave"}
    assert canonical_puzzle_answer(puzzle, shuffled) == (
        '{"Alice": "knight", "Bob": "knave", "Carol": "knight", "Dave": "knave", "Eve": "knave"}'
    )
    zebra = item("puzzle", "{}", bench="zebra")
    grid = {"house_2": {"b": "Y", "a": "X"}, "house_1": {"a": "z"}}
    assert canonical_puzzle_answer(zebra, grid) == '{"house_1": {"a": "z"}, "house_2": {"a": "x", "b": "y"}}'


def test_a_name_is_read_from_its_initial_only_when_the_initials_differ():
    from retry_prompt.puzzle_kk import _name_of

    assert _name_of(" BOB ", ["Alice", "Bob"]) == "Bob"
    assert _name_of("b", ["Alice", "Bob"]) == "Bob"
    assert _name_of("z", ["Alice", "Bob"]) is None  # no such initial
    assert _name_of("a", ["Alice", "Adam"]) is None  # two names share it
    assert _name_of("al", ["Alice", "Bob"]) is None  # more than an initial, less than a name
