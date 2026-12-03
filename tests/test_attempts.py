"""Sampling attempts from first attempts on hand-made rows (retry_prompt.attempts). The draws and hash orders below
were worked out once with Python's random and hashlib and are written out, so a change of a seed string shows."""

import pytest

from retry_prompt.attempts import (
    Attempt,
    attempt_id,
    chosen,
    interleave,
    level_of,
    quotas,
    sample,
    seed_from,
    stratify,
)


def row(sample_idx, outcome, truncated=False, reasoning_closed=True):
    return {
        "request_id": "r1",
        "sample_idx": sample_idx,
        "benchmark": "kk",
        "truncated": truncated,
        "reasoning_closed": reasoning_closed,
        "reasoning": f"reasoning {sample_idx}",
        "final_response": f"final {sample_idx}",
        "answer": f"answer {sample_idx}",
        "outcome_at_selection": outcome,
        "correct_at_selection": outcome == "gold",
        "correct": outcome == "gold",
    }


def test_level_edges_belong_to_the_lower_level():
    assert [level_of(p) for p in (0.0, 0.125, 0.126, 0.375, 0.5, 0.625, 0.875, 0.876, 1.0)] == [
        1, 1, 2, 2, 3, 3, 4, 5, 5,
    ]  # fmt: skip


def test_attempt_id():
    # sha256 of "test.think:r:1"
    assert (
        attempt_id("test.think", "r", 1) == "546b6693811b781566b80e682894a3163a577c0b4ea1d1483ea488f25e9415bf"
    )


def test_sample_draws_one_wrong_and_one_correct_attempt_among_the_eligible():
    rows = [
        row(0, "other"), row(1, "gold"), row(2, "other"), row(3, "gold"), row(4, "other"),
        row(5, "none"),  # no readable answer
        row(6, "other", truncated=True),
        row(7, "other", reasoning_closed=False),
    ]  # fmt: skip
    # random.Random("0:s.think:p1"): choice among the three eligible wrong rows gives the third (sample 4), then
    # choice among the two correct rows gives the first (sample 1). Given in the other order to test the sorting.
    wrong, correct = sample({"p1": rows[::-1]}, "s.think", seed=0)
    assert (
        wrong
        == Attempt(
            attempt_id="3753a442a7336265ba20f9877f0e9d850789cb1ec74dc47dccebcc9191a1b037",  # sha256 of "s.think:r1:4"
            problem_id="p1",
            benchmark="kk",
            setting="s.think",
            request_id="r1",
            sample_idx=4,
            reasoning="reasoning 4",
            final_response="final 4",
            answer="answer 4",
            correct_at_selection=False,
            correct=False,
            p_hat_cf=2 / 7,  # samples 1 and 3 among the seven others
            level=2,
            selection_weight=1.0,
        )
    )
    assert (correct.sample_idx, correct.correct_at_selection, correct.p_hat_cf, correct.level) == (
        1,
        True,
        1 / 7,
        2,
    )
    # another seed or setting draws other rows
    assert [a.sample_idx for a in sample({"p1": rows}, "s.think", seed=1)] == [4, 3]
    assert [a.sample_idx for a in sample({"p1": rows}, "t.think", seed=0)] == [2, 3]


def test_sample_keeps_the_revised_grade_beside_the_grade_at_selection():
    regraded = row(0, "other") | {"correct": True}
    (attempt,) = sample({"p1": [regraded, row(1, "none")]}, "s.think", seed=0)
    assert (attempt.correct_at_selection, attempt.correct) == (False, True)


def test_sample_leaves_out_a_problem_with_more_than_a_quarter_cut_off():
    cut = [row(i, "other", truncated=True) for i in range(3)]
    kept = {
        "p1": cut[:2] + [row(i, "gold") for i in range(2, 8)]
    }  # 2 of 8: kept, only correct attempts eligible
    left_out = {"p2": cut + [row(i, "gold") for i in range(3, 8)]}  # 3 of 8
    (attempt,) = sample(kept | left_out, "s.think", seed=0)
    assert (attempt.problem_id, attempt.correct_at_selection, attempt.p_hat_cf) == ("p1", True, 5 / 7)


def test_sample_takes_problems_in_the_order_of_their_ids():
    first = {"p2": [row(0, "other"), row(1, "other")], "p1": [row(0, "gold"), row(1, "gold")]}
    assert [a.problem_id for a in sample(first, "s.think", seed=0)] == ["p1", "p2"]


def test_quotas():
    ten = dict.fromkeys(range(1, 6), 10)
    # shares 10/25/30/25/10% of 10 give 1, 2, 3, 2, 1; the one left goes to the level with the largest share
    assert quotas(ten, 10) == {1: 1, 2: 2, 3: 4, 4: 2, 5: 1}
    # level 1 has nothing and level 2 one attempt: 20 x (0.30, 0.25, 0.25, 0.10) / 0.90 -> 6, 1 of 5, 5, 2; then the
    # 6 left over levels 3-5: 6 x (0.30, 0.25, 0.10) / 0.65 -> 2, 2, 1; then the last one to level 3
    assert quotas({1: 0, 2: 1, 3: 100, 4: 100, 5: 100}, 20) == {1: 0, 2: 1, 3: 9, 4: 7, 5: 3}
    # levels without attempts take no part in the shares: 4 x (0.25, 0.30) / 0.55 -> 1, 2; the one left to level 3
    assert quotas({1: 0, 2: 5, 3: 5, 4: 0, 5: 0}, 4) == {1: 0, 2: 1, 3: 3, 4: 0, 5: 0}
    # a level never gives more than it has: 20 x (0.30, 0.25, 0.25) / 0.80 -> 7, 1 of 6, 6; the 6 left over levels
    # 3 and 4: 6 x (0.30, 0.25) / 0.55 -> 1 of 3 (level 3 has 8), 2; the 3 left to level 4
    assert quotas({1: 0, 2: 1, 3: 8, 4: 100, 5: 0}, 20) == {1: 0, 2: 1, 3: 8, 4: 11, 5: 0}
    # more asked than there is: everything
    assert quotas({1: 2, 2: 0, 3: 1, 4: 0, 5: 0}, 10) == {1: 2, 2: 0, 3: 1, 4: 0, 5: 0}
    assert quotas(ten, 0) == dict.fromkeys(range(1, 6), 0)


def test_interleave():
    assert interleave([[1, 2, 3], [4], [5, 6]]) == [1, 4, 5, 2, 6, 3]
    assert interleave([[], []]) == []


def attempt(attempt_id, level, correct=False, benchmark="kk"):
    return Attempt(attempt_id, f"problem {attempt_id}", benchmark, "s.think", "r", 0, None, "final", "answer",
                   correct, correct, 0.5, level)  # fmt: skip


def test_stratify_takes_the_first_attempts_in_hash_order():
    # sha256 of "0:stratify:<id>" starts 8ff6 (a), b48e (b), 58d3 (c), ce27 (d), 6503 (e), 3609 (f): order f c e a b d
    wrong = [attempt(x, level=3) for x in "abcdef"]
    taken = stratify(wrong, wrong=2, correct=5, seed=0)
    assert [(x.attempt_id, x.selection_weight) for x in taken] == [("f", 3.0), ("c", 3.0)]
    # with seed 1 the hashes start 0f14 (a), 1889 (b), 2d92 (c), 955e (d), 6489 (e), 3d3e (f)
    assert [x.attempt_id for x in stratify(wrong, wrong=2, correct=5, seed=1)] == ["a", "b"]


def test_stratify_balances_benchmarks_levels_and_correctness():
    wrong = [attempt(x, level=3, benchmark="aime" if x in "ab" else "kk") for x in "abcdef"]
    # level 3, three taken: benchmarks in turn (aime: a b; kk: f c e d) -> a, f, b
    assert [x.attempt_id for x in stratify(wrong, wrong=3, correct=0, seed=0)] == ["a", "f", "b"]
    # two levels and both kinds of attempt: the result takes wrong and correct in turn, and the levels in turn
    mixed = [attempt("a", 1), attempt("b", 3), attempt("c", 3), attempt("d", 2, True), attempt("e", 5, True)]
    taken = stratify(mixed, wrong=3, correct=1, seed=0)
    # wrong: all three, level 1 then level 3 in turn (a, c, b; c before b by hash); correct: one of two, and the
    # larger share is level 2's (d), which keeps weight 1 as it is the only attempt of its level
    assert [(x.attempt_id, x.selection_weight) for x in taken] == [
        ("a", 1.0),
        ("d", 1.0),
        ("c", 1.0),
        ("b", 1.0),
    ]


def test_stratify_weights_by_level_and_correctness():
    attempts = [attempt(x, level=3) for x in "abcd"] + [attempt("e", 3, True), attempt("f", 3, True)]
    weights = {x.attempt_id: x.selection_weight for x in stratify(attempts, wrong=1, correct=2, seed=0)}
    assert weights == {"c": 4.0, "e": 1.0, "f": 1.0}  # one of four wrong (c, first by hash), both correct


def test_first_attempts_of_one_setting_are_read_with_both_grades(tmp_path):
    from retry_prompt.attempts import read_first_attempts
    from tests.conftest import ShardWriter

    samples, grades = ShardWriter(tmp_path, "samples"), ShardWriter(tmp_path / "verdicts", "grades")
    for idx, (spec, problem) in enumerate([("now", "p1"), ("now", "p2"), ("earlier", "p1"), ("now", "p1")]):
        key = {"request_id": f"r-{spec}-{problem}", "sample_idx": idx}
        samples.append(key | {"item_id": problem, "benchmark": "aime", "modespec_hash": spec, "truncated": idx == 3,
                              "reasoning_closed": True, "reasoning_text": f"T{idx}", "final_text": f"F{idx}",
                              "n_output_tokens": 10 + idx})  # fmt: skip
        grades.append(
            key | {"parsed_answer": str(idx), "category": "other", "correct": False, "verifier": "v"}
        )
    samples.finalize()
    grades.finalize()
    first = read_first_attempts(tmp_path, "now", {"p1"})
    assert list(first) == ["p1"]
    assert first["p1"] == [
        {"request_id": "r-now-p1", "sample_idx": idx, "benchmark": "aime", "truncated": idx == 3,
         "reasoning_closed": True, "reasoning": f"T{idx}", "final_response": f"F{idx}", "answer": str(idx),
         "outcome_at_selection": "other", "correct_at_selection": False, "correct": False,
         "revised_answer": str(idx), "revised_outcome": "other", "n_output_tokens": 10 + idx}
        for idx in (0, 3)
    ]  # fmt: skip
    with pytest.raises(ValueError, match="no first attempts of specification later"):
        read_first_attempts(tmp_path, "later", {"p1"})


def test_a_first_attempt_without_a_grade_is_an_error(tmp_path):
    from retry_prompt.attempts import read_first_attempts
    from tests.conftest import ShardWriter

    samples = ShardWriter(tmp_path, "samples")
    samples.append({"request_id": "r", "sample_idx": 5, "item_id": "p1", "modespec_hash": "now"})
    samples.finalize()
    (tmp_path / "verdicts").mkdir()
    with pytest.raises(ValueError, match=r"\('r', 5\)"):
        read_first_attempts(tmp_path, "now", {"p1"})


def test_seed_is_the_first_32_bits_of_the_hash_of_the_parts():
    assert seed_from(0, "a", "b") == 2741827337  # sha256 of "0:a:b" starts a36d0bc9
    assert seed_from(3, "x") == 853231989


def test_chosen_attempts():
    regraded = Attempt("r", "p", "kk", "s.think", "r", 0, None, "final", "answer", False, True, 0.5, 3)
    attempts = [attempt("a", 3), attempt("b", 3, True), regraded, attempt("c", 3), attempt("d", 3, True)]

    def ids(which, first=None):
        return [x.attempt_id for x in chosen(attempts, which, first)]

    assert ids("all") == ["a", "b", "c", "d"]  # never the attempt whose grade changed
    assert (ids("wrong"), ids("correct")) == (["a", "c"], ["b", "d"])
    # the first so many are counted before the re-graded attempt is left out
    assert (ids("all", 3), ids("wrong", 2), ids("correct", 1)) == (["a", "b"], ["a"], ["b"])
    with pytest.raises(KeyError, match="both"):
        chosen(attempts, "both", None)
