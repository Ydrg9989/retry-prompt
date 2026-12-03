from retry_prompt import edits as M


def test_math_masks_every_standalone_mention_only():
    T = "So x = 1104. Not 11040 or 1104.5. Final: \\boxed{1104}"
    m, why = M.mask_answer("integer", T, "1104")
    assert why is None and m.n_masked == 2
    assert m.text == "So x = this value. Not 11040 or 1104.5. Final: \\boxed{this value}"
    assert M.remaining_mentions("integer", m.text, "1104") == 0


def test_math_left_out_cases():
    assert M.mask_answer("integer", "7 and 7", "7")[1] == "math answer of one character or decorated"
    assert M.mask_answer("expression", "x", "\\max S=2")[1] is not None
    assert M.mask_answer("integer", "no answer here", "42")[1] == "the reasoning never mentions the answer"
    assert M.mask_answer("puzzle", "x", "{}")[1] == "puzzle answers are not masked"


def test_math_control_masks_as_many_other_numbers():
    T = "Try 3 and 5, then 12 and 8 give 1104; check 1104."
    m, _ = M.mask_answer("integer", T, "1104")
    c = M.mask_control("integer", T, "1104", None, m.n_masked, "att1")
    assert c.n_masked == 2 and c.n_target == 2
    assert M.remaining_mentions("integer", c.text, "1104") == 2
    assert c.text.count(M.VALUE) == 2
    assert c == M.mask_control("integer", T, "1104", None, m.n_masked, "att1")  # seeded


def test_mc_letter_and_text():
    opts = ["$2,006 and $1,996", "$1,990 and $1,970", "11.8"]
    T = "Option A: $2,006 and $1,996. Option B is off.\nA. $2,006 and $1,996\nThus answer is A. (A) fits; **A** it is."
    m, why = M.mask_answer("mc", T, "$2,006 and $1,996", opts)
    assert why is None
    assert "Option A" not in m.text and "$2,006 and $1,996" not in m.text and "(A)" not in m.text
    assert "answer is this option" in m.text and "Option B" in m.text
    assert M.remaining_mentions("mc", m.text, "$2,006 and $1,996", opts) == 0
    c = M.mask_control("mc", T, "$2,006 and $1,996", opts, m.n_masked, "x")
    assert M.remaining_mentions("mc", c.text, "$2,006 and $1,996", opts) == m.n_masked
    assert c.n_masked == 1  # only 'Option B' is another option's mention


def test_overlapping_references_count_once_and_an_unknown_answer_is_left_out():
    # 'answer (C)' and '(C)' overlap: the longer, earlier match is kept, with its kept prefix
    assert M._spans("answer (C)", M.letter_patterns("C")) == [(0, 10, "answer (")]
    assert M.mention_spans("mc", "text", "purple", ["red", "blue"]) == (
        None,
        "answer is not one of the options",
    )


def test_how_overlapping_and_adjacent_matches_are_kept():
    import re

    # of two matches starting together the longer is kept; a match that starts where another ends is kept
    assert M._spans("abc", [re.compile("a"), re.compile("abc")]) == [(0, 3, "")]
    assert M._spans("ab", [re.compile("a"), re.compile("b")]) == [(0, 1, ""), (1, 2, "")]


def test_control_candidates_of_the_other_options_outside_the_masked_mentions():
    opts = ["red", "blue", "green", "gold"]
    text = "red or gold or green, answer is B"
    # options of four or more characters other than the answer; 'red' is too short, B is the answer's letter;
    # the masked span (11, 15) touches but does not overlap 'gold' and 'green'
    assert M.control_spans("mc", text, "blue", opts, [(11, 15, "")]) == [(7, 11, ""), (15, 20, "")]
    assert M.control_spans("integer", "3 and 42 and 5", "42", None, [(0, 1, "")]) == [(13, 14, "")]
    masked, _ = M.mask_answer("mc", "I pick blue.", "blue", opts)  # an answer text of exactly four characters
    assert masked.text == "I pick this option."
