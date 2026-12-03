"""From prompts to requests without a tokenizer (retry_prompt.requests): the template of tests/conftest.py makes one
token of every character, so prompt lengths and prompt texts can be written by hand."""

import json
from dataclasses import replace

import pytest

from retry_prompt import puzzle_kk as kk
from retry_prompt import requests as built
from retry_prompt import settings
from retry_prompt.attempts import Attempt, seed_from
from retry_prompt.conditions import CONDITIONS, Prompt, condition_id
from retry_prompt.engine import make_request_id
from retry_prompt.grading import VERIFIER_VERSION
from retry_prompt.problems import AnswerSpace, Item
from retry_prompt.requests import (
    RETRIES,
    IntegrityError,
    build,
    check,
    first_attempt_requests,
    request,
    request_fields,
    summary_requests,
)
from retry_prompt.settings import Setting
from retry_prompt.shown_text import passage
from tests.conftest import CharTemplate, ShardWriter

SUM_FIRST = (  # the first-attempt prompt of `sum_problem` as the test template renders it
    "<system>You are a careful expert problem solver."
    "<user>Solve the following problem. Put your final answer in \\boxed{}.\nProblem:\nWhat is 2 + 2?"
)


def retry_requests(
    setting, problems, attempts, conditions, only_wrong=(), material=None, samples=2, seed=0, **options
):
    """requests.retry_requests under the options an experiment file gives; those not named are the defaults."""
    experiment = RETRIES | {"only_wrong": list(only_wrong), "samples": samples, "seed": seed} | options
    return built.retry_requests(setting, problems, attempts, conditions, material or {}, experiment)


def text_of(made):
    return "".join(map(chr, made.prompt_token_ids))


@pytest.fixture(scope="module")
def puzzle():
    return kk.generate(1000000).model_copy(update={"split": "confirm"})


@pytest.fixture(scope="module")
def sum_problem():
    space = AnswerSpace(kind="integer")
    return Item(item_id="sum", benchmark="aime", source_id="7", problem="What is 2 + 2?", gold="4", answer_space=space,
                license="none", split="confirm")  # fmt: skip


def attempt(attempt_id, problem, correct, reasoning="I add.", final="\\boxed{5}", answer="5"):
    return Attempt(attempt_id, problem.item_id, problem.benchmark, "test.think", "first", 3, reasoning, final, answer,
                   correct, correct, 0.25, 2, 1.5)  # fmt: skip


def test_check_compares_after_collapsing_whitespace_and_composing_characters():
    prompt = Prompt([], present=["two  words\nhere", "A\u030angstrom"], absent=["the answer"])
    check("x two words here y \u00c5ngstrom", prompt, "p")
    with pytest.raises(IntegrityError, match="p: the prompt lacks 'two  words"):
        check("x two words y \u00c5ngstrom", prompt, "p")
    with pytest.raises(IntegrityError, match="p: the prompt holds 'the answer'"):
        check("two words here \u00c5ngstrom the\n answer", prompt, "p")
    # texts that must be there a given number of times
    counted = Prompt([], [], [], counts={"a  note": 1, "never": 0})
    check("x a note y", counted, "p")
    with pytest.raises(IntegrityError, match="p: the prompt holds 'a  note' 2 times, not 1"):
        check("a note, a\nnote", counted, "p")
    with pytest.raises(IntegrityError, match="p: the prompt holds 'a  note' 0 times, not 1"):
        check("nothing", counted, "p")
    with pytest.raises(IntegrityError, match="p: the prompt holds 'never' 1 times, not 0"):
        check("a note, never", counted, "p")


def test_request_checks_the_prompt_and_keeps_room_for_the_output(make_setting):
    prompt = Prompt([{"role": "user", "content": "abc"}], ["abc"], [])  # renders to "<user>abc": 9 tokens
    setting = make_setting(window=9 + 2048)
    made = request(setting, prompt, seed=11, samples=2, max_tokens=64, what="p")
    assert (text_of(made), made.n, made.max_tokens, made.seed, made.stop_token_ids) == (
        "<user>abc",
        2,
        64,
        11,
        [7],
    )
    assert made.sampling.temperature == 0.5
    assert made.request_id == make_request_id(
        "revision", setting.hash, made.prompt_token_ids, made.sampling, 11, 2, 64
    )
    assert request(make_setting(window=9 + 2047), prompt, 11, 2, 64, "p") is None
    assert request_fields(made, setting) == {
        "n_prompt_tokens": 9,
        "payload_ok": True,
        "seed": 11,
        "max_tokens": 64,
        # sha256 of the JSON list of the nine token ids, "[60, 117, 115, 101, 114, 62, 97, 98, 99]"
        "prompt_sha": "5d385830aeff911fe48321d1a38f0cc1b6268c847feeebc3e0d6cce2e821cf76",
        "max_model_len": 9 + 2048,
    }
    with pytest.raises(IntegrityError, match="p: the prompt lacks 'abd'"):
        request(setting, Prompt(prompt.messages, ["abd"], []), 11, 2, 64, "p")
    # a text of an earlier turn that the chat template did not keep: no request, and no error
    assert request(setting, Prompt(prompt.messages, [], [], earlier_turn=["abd"]), 11, 2, 64, "p") is None
    assert request(setting, Prompt(prompt.messages, [], [], earlier_turn=["abc"]), 11, 2, 64, "p") is not None


def test_first_attempt_requests(make_setting, puzzle, sum_problem):
    setting = make_setting()
    requests, records = first_attempt_requests(setting, [puzzle, sum_problem], samples=8, seed=0)
    first, second = requests
    assert text_of(second) == SUM_FIRST
    assert (first.n, first.max_tokens, second.max_tokens) == (8, 64, 128)  # the cap of the answer kind
    assert [r.seed for r in requests] == [
        seed_from(0, p.item_id, setting.hash) for p in (puzzle, sum_problem)
    ]
    assert second.request_id == make_request_id(
        "revision", setting.hash, second.prompt_token_ids, second.sampling, second.seed, 8, 128
    )
    assert records == {
        first.request_id: {"option_permutation": None, "item_id": puzzle.item_id, "benchmark": "kk",
                           "source_id": "1000000", "split": "confirm", "kind": "puzzle",
                           **request_fields(first, setting)},
        second.request_id: {"option_permutation": None, "item_id": "sum", "benchmark": "aime", "source_id": "7",
                            "split": "confirm", "kind": "integer", **request_fields(second, setting)},
    }  # fmt: skip
    # a window with room for the short prompt only
    only_short, _ = first_attempt_requests(
        make_setting(window=len(SUM_FIRST) + 2048), [puzzle, sum_problem], 8, 0
    )
    assert [r.request_id for r in only_short] == [second.request_id]
    assert first_attempt_requests(setting, [sum_problem], 8, seed=1)[0][0].seed == seed_from(
        1, "sum", setting.hash
    )


def test_summary_requests(make_setting, sum_problem):
    setting, wrong = make_setting(), attempt("a1", sum_problem, False)
    (made,), records = summary_requests(setting, {"sum": sum_problem}, [wrong], max_tokens=16, seed=0)
    assert text_of(made) == (
        "<system>You are a careful expert problem solver."
        "<user>Summarize the following solution attempt in at most 200 words, preserving its key steps and final "
        "answer.\n\n<attempt>\nI add.\n\\boxed{5}\n</attempt>"
    )
    assert (made.n, made.max_tokens, made.seed) == (1, 16, seed_from(0, "a1", "summary", setting.hash))
    assert records == {
        made.request_id: {"item_id": "sum", "benchmark": "aime", "source_id": "7", "split": "confirm",
                          "kind": "integer", "attempt_id": "a1", "aux_kind": "summary", "gold": "4",
                          **request_fields(made, setting)}
    }  # fmt: skip
    tight = make_setting(window=len(made.prompt_token_ids) + 2047)
    assert summary_requests(tight, {"sum": sum_problem}, [wrong], 16, 0) == ([], {})


def test_retry_requests(make_setting, puzzle, sum_problem):
    setting = make_setting()
    problems = {"sum": sum_problem, puzzle.item_id: puzzle}
    wrong = attempt("a1", sum_problem, False)
    correct = attempt("a2", puzzle, True, reasoning=None, final="F", answer="A")
    summaries = {"a1": {"text": "It adds.", "gold_leak": False}}
    requests, records = retry_requests(
        setting, problems, [wrong, correct], ["fresh", "verdict", "trace_verdict", "summary"],
        only_wrong=["verdict", "trace_verdict"], material={"summaries": summaries}, samples=2, seed=0,
    )  # fmt: skip
    # the correct attempt gets no note and has no summary
    made = [(records[r.request_id]["attempt_id"], records[r.request_id]["carrier"]) for r in requests]
    assert made == [
        ("a1", "fresh"),
        ("a1", "verdict"),
        ("a1", "trace_verdict"),
        ("a1", "summary"),
        ("a2", "fresh"),
    ]
    first = SUM_FIRST
    assert [text_of(r) for r in requests[:4]] == [
        first,
        f"{first}\n\nA previous attempt at this problem was judged incorrect. Solve the problem.",
        f"{first}\n\nHere is a previous attempt:\n<previous_attempt>\nI add.\n\\boxed{{5}}\n</previous_attempt>\n"
        "That attempt was judged incorrect. Solve the problem.",
        f"{first}\n\nHere is a summary of a previous attempt:\n<summary>\nIt adds.\n</summary>\nSolve the problem.",
    ]
    note = requests[2]
    shown = condition_id(CONDITIONS["trace_verdict"])
    assert (note.n, note.max_tokens, note.seed) == (2, 128, seed_from(0, "a1", shown, setting.hash))
    assert requests[4].max_tokens == 64  # the puzzle's cap
    assert note.request_id == make_request_id(
        "revision", setting.hash, note.prompt_token_ids, note.sampling, note.seed, 2, 128
    )
    assert records[note.request_id] == {
        "item_id": "sum", "benchmark": "aime", "source_id": "7", "split": "confirm", "kind": "integer",
        "attempt_id": "a1", "carried_correct": False, "w": "5", "p_hat_cf": 0.25, "bin": 2, "sel_weight": 1.5,
        "carrier": "trace_verdict", "carrier_effective": "trace_verdict", "frame": "neutral", "placement": "user",
        "attribution": "none", "condition_id": shown, "n_prompt_tokens": len(note.prompt_token_ids),
        "payload_ok": True, "seed": note.seed, "max_tokens": 128, "prompt_sha": request_fields(note, setting)["prompt_sha"],
        "max_model_len": 100_000, "edit_type": "none", "parent_attempt_id": "a1",
    }  # fmt: skip
    assert records[requests[3].request_id]["aux_gold_leak"] is False
    assert "aux_gold_leak" not in records[requests[0].request_id]
    assert records[requests[4].request_id]["carried_correct"] is True
    # another seed, and a window with room for the fresh retry only
    assert retry_requests(setting, problems, [wrong], ["verdict"], [], {}, 2, seed=5)[0][0].seed == seed_from(
        5, "a1", condition_id(CONDITIONS["verdict"]), setting.hash
    )
    short, _ = retry_requests(
        make_setting(window=len(first) + 2048), problems, [wrong], ["fresh", "verdict"], [], {}, 2, 0
    )
    assert [text_of(r) for r in short] == [first]
    with pytest.raises(KeyError, match="no such condition"):
        retry_requests(setting, problems, [wrong], ["no such condition"], [], {}, 2, 0)


class KeepsWhatFollowsThinking(CharTemplate):
    """Like Qwen3.5's template: of an assistant turn, only the text after the last "</think>" is rendered."""

    def render(self, messages, *, thinking, template_kwargs):
        kept = [m | {"content": m["content"].rsplit("</think>", 1)[-1]} for m in messages]
        return super().render(kept, thinking=thinking, template_kwargs=template_kwargs)


def test_retries_in_the_chat_history_and_with_the_review_instruction(make_setting, sum_problem):
    setting = make_setting(template=KeepsWhatFollowsThinking())
    problems = {"sum": sum_problem}
    plain = attempt("a1", sum_problem, False)
    cut = attempt("a2", sum_problem, False, final="5?</think>\\boxed{5}")
    (made,), records = retry_requests(
        setting, problems, [plain, cut], ["trace"], [], {}, samples=2, seed=0, layout="assistant_turn"
    )
    # the attempt whose final response the template cut is skipped; the other shows its final response only
    assert text_of(made) == f"{SUM_FIRST}<assistant>\\boxed{{5}}<user>Please solve the problem again."
    shown = condition_id(CONDITIONS["trace"], "neutral", "assistant_turn")
    assert made.seed == seed_from(0, "a1", shown, setting.hash)
    fields = records[made.request_id]
    assert (fields["attempt_id"], fields["carrier"], fields["carrier_effective"]) == (
        "a1",
        "trace",
        "final_only",
    )
    assert (fields["frame"], fields["placement"], fields["condition_id"]) == (
        "neutral",
        "assistant_turn",
        shown,
    )

    (kept,), records = retry_requests(setting, problems, [plain], ["trace"], [], {}, 2, 0, layout="native")
    assert text_of(kept) == f"{SUM_FIRST}<assistant>[I add.]\\boxed{{5}}<user>Please solve the problem again."
    fields = records[kept.request_id]
    assert (fields["carrier_effective"], fields["placement"]) == ("trace", "native")
    assert kept.seed == seed_from(
        0, "a1", condition_id(CONDITIONS["trace"], "neutral", "native"), setting.hash
    )

    (review,), records = retry_requests(
        setting, problems, [plain], ["trace"], [], {}, 2, 0, instruction="review"
    )
    assert text_of(review).endswith(
        "</previous_attempt>\nReview the previous attempt, identify any errors, and give a corrected final answer."
    )
    fields = records[review.request_id]
    assert (fields["frame"], fields["placement"], fields["carrier_effective"]) == ("review", "user", "trace")
    assert review.seed == seed_from(0, "a1", condition_id(CONDITIONS["trace"], "review"), setting.hash)


class ChatML(CharTemplate):
    """Qwen3.5's way of writing turns, which Setting.render needs to put a kept reasoning back."""

    name = "qwen35"

    def render(self, messages, *, thinking, template_kwargs):
        return [ord(c) for m in messages for c in f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"]


def test_chat_history_with_the_note(make_setting, sum_problem):
    setting, problems = make_setting(template=ChatML()), {"sum": sum_problem}
    wrong = attempt("a1", sum_problem, False, reasoning=" I add.\n")
    names = ["pt_final", "pt_final_note", "pt_trace", "pt_trace_note"]
    requests, records = retry_requests(setting, problems, [wrong], names)
    first = (
        "<|im_start|>system\nYou are a careful expert problem solver.<|im_end|>\n<|im_start|>user\nSolve the "
        "following problem. Put your final answer in \\boxed{}.\nProblem:\nWhat is 2 + 2?<|im_end|>\n"
    )
    dropped, kept = (
        "<|im_start|>assistant\n\\boxed{5}<|im_end|>\n",
        ("<|im_start|>assistant\n<think>\nI add.\n</think>\n\n\\boxed{5}<|im_end|>\n"),
    )
    again = "<|im_start|>user\nPlease solve the problem again.<|im_end|>\n"
    noted = "<|im_start|>user\nThat attempt was judged incorrect. Please solve the problem again.<|im_end|>\n"
    assert [text_of(r) for r in requests] == [
        first + dropped + again, first + dropped + noted, first + kept + again, first + kept + noted,
    ]  # fmt: skip
    fields = [records[r.request_id] for r in requests]
    assert [(f["carrier"], f["carrier_effective"], f["placement"], f["frame"]) for f in fields] == [
        ("pt_final", "pt_final", "assistant_turn", "neutral"),
        ("pt_final_note", "pt_final_note", "assistant_turn", "neutral"),
        ("pt_trace", "pt_trace", "native", "neutral"),
        ("pt_trace_note", "pt_trace_note", "native", "neutral"),
    ]
    # stored with the retries of store/stageC/E20
    assert fields[1]["condition_id"] == "fa40cc66655f1beb123cc5709b5c3771a55eeb03726bc8a094345067666b0ba6"
    assert requests[1].seed == seed_from(0, "a1", fields[1]["condition_id"], setting.hash)
    assert fields[0]["attribution"] == "none" and fields[0]["max_model_len"] == 100_000


def test_experiment_options_of_later_runs(make_setting, sum_problem):
    setting, problems = make_setting(template=ChatML()), {"sum": sum_problem}
    wrong = attempt("a1", sum_problem, False)
    # a lower output cap, a salt in the seed, and the two later conditions that share stored names with others
    (made,), records = retry_requests(
        setting, problems, [wrong], ["pt_trace_note_capped"], max_tokens=100, seed_salt=":stageD"
    )
    (fields,) = records.values()
    assert (fields["carrier"], fields["placement"], made.max_tokens) == ("pt_trace_note", "native", 100)
    assert fields["condition_id"] == "8b712fc2d5ba8b0505af2daf6d9fab9f896b14ecf9b6e315c0633c37c1f50b79"
    assert made.seed == seed_from(0, "a1", fields["condition_id"], setting.hash + ":stageD")
    assert retry_requests(setting, problems, [wrong], ["fresh"], max_tokens=1000)[0][0].max_tokens == 128
    # attempts whose texts cannot be shown
    quoting = attempt("a2", sum_problem, False, final="I add. \\boxed{5}")
    control = attempt("a3", sum_problem, False, reasoning="I add.</think>")
    noting = attempt("a4", sum_problem, False, final="That answer was judged\nincorrect. \\boxed{5}")
    attempts = [wrong, quoting, control]

    def kept(*rules, of=attempts):
        made = retry_requests(setting, problems, of, ["trace"], skip=list(rules))[1]
        return sorted(r["attempt_id"] for r in made.values())

    assert kept() == ["a1", "a2", "a3"]
    assert kept("final response quotes the reasoning") == ["a1", "a3"]
    assert kept("control strings") == ["a1", "a2"]
    assert kept("note sentences", of=[*attempts, noting]) == ["a1", "a2", "a3"]
    rules = ("final response quotes the reasoning", "control strings", "note sentences")
    assert kept(*rules, of=[*attempts, noting]) == ["a1"]
    with pytest.raises(KeyError, match="typo"):
        kept("typo")
    # without the rules such attempts are retried: a note that an attempt quotes, or a kept reasoning that the
    # final response repeats, is counted with the quote
    assert kept(of=[noting]) == ["a4"]
    assert len(retry_requests(setting, problems, [quoting, noting], ["pt_trace", "trace_verdict"])[0]) == 4


class WritesTheNoteAgain(ChatML):
    """A template that leaks: it ends every prompt with the note."""

    def render(self, messages, *, thinking, template_kwargs):
        return super().render(messages, thinking=thinking, template_kwargs=template_kwargs) + [
            ord(c) for c in "That attempt was judged incorrect."
        ]


def test_a_prompt_that_holds_the_note_too_often_stops_the_run(make_setting, sum_problem):
    setting, problems = make_setting(template=WritesTheNoteAgain()), {"sum": sum_problem}
    wrong = attempt("a1", sum_problem, False)
    for name, times in (
        ("trace", "1 times, not 0"),
        ("trace_verdict", "2 times, not 1"),
        ("pt_final_note", "2 times, not 1"),
    ):
        with pytest.raises(
            IntegrityError,
            match=f"{name} of attempt a1: the prompt holds 'That attempt was judged incorrect.' {times}",
        ):
            retry_requests(setting, problems, [wrong], [name])


def test_another_text_in_the_place_of_the_reasoning(make_setting, sum_problem):
    setting, problems = make_setting(), {"sum": sum_problem}
    first, second = "a" * 99 + ".", "b" * 109 + "."  # 211 tokens: halved after the first sentence
    wrong = attempt("a1", sum_problem, False, reasoning=f"{first} {second}")
    pool = [{"key": ["test.think", "r", 4], "problem_id": "product", "benchmark": "hmmt", "family": "math",
             "reasoning": "It is six.", "tokens": 10, "answer": "6", "letter": None}]  # fmt: skip
    material = {"count_tokens": setting.count_tokens, "other_reasonings": pool}
    shown = {  # condition -> the text in the place of the reasoning
        "trace_first_half_note": first,
        "trace_second_half_note": second,
        "other_item_trace_note": "It is six.",
        "unrelated_trace_verdict": passage(211),
    }
    requests, records = retry_requests(
        setting, problems, [wrong], list(shown), material=material, seed_salt=":stageD"
    )
    for made, (name, text) in zip(requests, shown.items(), strict=True):
        assert text_of(made) == (
            f"{SUM_FIRST}\n\nHere is a previous attempt:\n<previous_attempt>\n{text}\n\\boxed{{5}}\n"
            "</previous_attempt>\nThat attempt was judged incorrect. Solve the problem."
        ), name
        assert records[made.request_id]["carrier"] == name
    halves = {"e23_cut_char": 100, "e23_tokens_total": 211, "e23_tokens_first": 100, "e23_tokens_second": 110}
    stored = [records[made.request_id] for made in requests]
    assert all(halves.items() <= fields.items() for fields in stored[:2])
    assert (stored[2]["e22_donor_key"], stored[2]["e22_trimmed_tokens"]) == (["test.think", "r", 4], 10)
    assert (stored[3]["n_reasoning_tokens"], stored[3]["n_unrelated_tokens"]) == (211, 211)
    # stored with the retries of store/stageC/E23 and store/stageD/E32
    assert stored[0]["condition_id"] == "8cedd922631cb8f7e18ce54ee652d2b6b525e6fa1ee0d05c4e6963784e013f41"
    assert stored[3]["condition_id"] == "5c0dc4f186ab8b6b8aac0b77b182f8e94794a730dd6c6b6715a071256e82eb81"
    assert requests[3].seed == seed_from(0, "a1", stored[3]["condition_id"], setting.hash + ":stageD")
    # a short reasoning is not halved, and no other problem's reasoning is known for a puzzle
    short = attempt("a2", sum_problem, False)
    assert retry_requests(setting, problems, [short], list(shown)[:2], material=material) == ([], {})
    assert retry_requests(
        setting, problems, [wrong], ["other_item_trace_note"], material=material | {"other_reasonings": []}
    ) == ([], {})


def test_a_larger_window_and_the_requests_it_was_needed_for(make_setting, sum_problem):
    # a window of 3,000 tokens: the prompt of the long attempt (over 2,900) leaves less than its output cap of 128
    setting, problems = make_setting(window=3000), {"sum": sum_problem}
    short, long = attempt("a1", sum_problem, False), attempt("a2", sum_problem, False, reasoning="x" * 2900)

    def made(**options):
        requests, records = retry_requests(setting, problems, [short, long], ["trace"], **options)
        return [
            (records[r.request_id]["attempt_id"], records[r.request_id]["max_model_len"]) for r in requests
        ]

    assert made() == [("a1", 3000)]  # the long prompt leaves less than 2,048 tokens
    assert made(window={"test.think": 10_000}) == [("a1", 10_000), ("a2", 10_000)]
    assert made(window={"test.think": 10_000}, only_cut_by_window=True) == [("a2", 10_000)]
    assert made(window={"test.nothink": 10_000}) == [("a1", 3000)]
    # a prompt that leaves exactly the output cap fits: 3,000 - 128 tokens
    edge = attempt("a3", sum_problem, False, reasoning="x" * 2000)
    (request,), _ = retry_requests(setting, problems, [edge], ["trace"], window={"test.think": 10_000})
    fitting = replace(edge, reasoning="x" * (2000 + 3000 - 128 - len(request.prompt_token_ids)))
    options = {"window": {"test.think": 10_000}, "only_cut_by_window": True}
    assert retry_requests(setting, problems, [fitting], ["trace"], **options) == ([], {})
    one_more = replace(fitting, reasoning=fitting.reasoning + "x")
    assert len(retry_requests(setting, problems, [one_more], ["trace"], **options)[0]) == 1


def test_a_condition_is_skipped_for_an_attempt_without_its_text(make_setting, sum_problem):
    # no other answer to the problem is known, so "a different wrong answer" cannot be shown
    made = retry_requests(
        make_setting(), {"sum": sum_problem}, [attempt("a1", sum_problem, False)], ["floor_random_wrong", "answer"],
        [], {"other_answers": {"sum": ["5", "4"]}}, 2, 0,
    )  # fmt: skip
    assert [r["carrier"] for r in made[1].values()] == ["answer"]


class RepeatsTheReasoning(CharTemplate):
    """A template that leaks: it ends every prompt with the words "I add."."""

    def render(self, messages, *, thinking, template_kwargs):
        return super().render(messages, thinking=thinking, template_kwargs=template_kwargs) + [
            ord(c) for c in "I add."
        ]


def test_what_an_edit_or_another_models_attempt_stores_beside_a_retry(make_setting, sum_problem):
    setting, problems = make_setting(), {"sum": sum_problem}
    edit_fields = {"edit_type": "conclusion_removed", "parent_attempt_id": "a1", "touched_spans": ["x"]}
    copy = replace(attempt("copy", sum_problem, False), edit_fields=edit_fields)
    others = {
        "sum": [{"setting": "b.think", "reasoning": "It is six.", "final": "\\boxed{6}", "answer": "6"}]
    }
    (own, other), records = retry_requests(
        setting, problems, [copy], ["trace", "foreign_trace"], [], {"other_attempts": others}, 2, 0
    )
    # an edited copy is retried under its own id, and its retries carry the edit
    fields = records[own.request_id]
    assert (fields["attempt_id"], fields["edit_type"], fields["parent_attempt_id"]) == (
        "copy",
        "conclusion_removed",
        "a1",
    )
    assert fields["touched_spans"] == ["x"] and fields["w"] == "5"
    assert own.seed == seed_from(0, "copy", condition_id(CONDITIONS["trace"]), setting.hash)
    # another model's attempt is shown in place of the own, and its answer is stored as the answer shown
    assert text_of(other) == (
        f"{SUM_FIRST}\n\nHere is a previous attempt:\n<previous_attempt>\nIt is six.\n\\boxed{{6}}\n"
        "</previous_attempt>\nSolve the problem."
    )
    fields = records[other.request_id]
    assert (fields["w"], fields["foreign_w"], fields["own_w"], fields["foreign_model_mode"]) == (
        "6",
        "6",
        "5",
        "b.think",
    )
    # the own reasoning must stay out of such a prompt; an attempt without reasoning has nothing to keep out
    leaking = make_setting(template=RepeatsTheReasoning())
    with pytest.raises(IntegrityError, match="foreign_trace of attempt copy: the prompt holds 'I add.'"):
        retry_requests(leaking, problems, [copy], ["foreign_trace"], [], {"other_attempts": others}, 2, 0)
    unreasoned = replace(copy, reasoning=None)
    assert (
        len(
            retry_requests(
                leaking, problems, [unreasoned], ["foreign_trace"], [], {"other_attempts": others}, 2, 0
            )[0]
        )
        == 1
    )


def test_contextual_drag_requests(make_setting, sum_problem):
    setting, wrong = make_setting(), attempt("a1", sum_problem, False)
    rows = [{"request_id": "first", "sample_idx": 5, "truncated": False, "reasoning_closed": True, "reasoning": "R",
             "final_response": "\\boxed{7}", "outcome_at_selection": "other"}]  # fmt: skip
    (direct, two), records = retry_requests(
        setting, {"sum": sum_problem}, [wrong], ["cheng_direct", "cheng_2f"], [], {"first_attempts": {"sum": rows}},
        2, 0, instruction="cheng",
    )  # fmt: skip
    # no system prompt; the attempt and the other wrong first attempt are the two drafts
    assert text_of(direct) == (
        "<user>What is 2 + 2? Let's think step by step and please wrap your final answer in \\boxed{}."
    )
    assert text_of(two).startswith("<user>In this task, you will be provided with a problem and two draft")
    assert "I add.\n\\boxed{5}" in text_of(two) and "R\n\\boxed{7}" in text_of(two)
    fields = records[two.request_id]
    assert (fields["carrier"], fields["frame"], fields["placement"], fields["w"]) == (
        "cheng_2f",
        "cheng",
        "user",
        "5",
    )
    assert "attribution" not in fields and fields["edit_type"] == "none"
    # the id of the condition is that of the prompt (conditions.condition_id), and the seed follows from it
    assert fields["condition_id"] == "3386bc3680be07b3ddffabfae2e72b730eb637892bee7ca67e4d2c60fb504488"
    assert two.seed == seed_from(0, "a1", fields["condition_id"], setting.hash)
    assert (
        "attribution"
        in retry_requests(setting, {"sum": sum_problem}, [wrong], ["trace"], [], {}, 2, 0)[1].popitem()[1]
    )


def test_a_prompt_that_holds_the_correct_answer_stops_the_run(make_setting, sum_problem):
    naming = sum_problem.model_copy(update={"problem": "What is 2 + 2? Not \\boxed{4}?"})
    with pytest.raises(IntegrityError, match="first attempt at aime/7: the prompt holds"):
        first_attempt_requests(make_setting(), [naming], 8, 0)
    with pytest.raises(IntegrityError, match="verdict of attempt a1: the prompt holds"):
        retry_requests(
            make_setting(), {"sum": naming}, [attempt("a1", naming, False)], ["verdict"], [], {}, 2, 0
        )


EXPERIMENTS = {
    "first_attempts": {
        "kind": "first attempts", "store": "screen", "samples": 2, "seed": 0,
        "problems": {"two puzzles": ["kk:2:1000000"]},
        "settings": {name: {"problems": "two puzzles", "wrong": 5, "correct": 5} for name in ("test.think", "test.nothink")},
    },
    "summaries": {"kind": "summaries", "store": "aux", "max_tokens": 16, "seed": 0},
    "conditions": {
        "kind": "retries", "store": "core", "conditions": ["fresh", "final", "trace_verdict", "summary"],
        "only_with_thinking": ["final"], "only_wrong": ["trace_verdict"], "samples": 2, "seed": 0,
    },
    "one_correct": {
        "kind": "retries", "store": "other", "settings": ["test.think"], "attempts": "correct", "first": 1,
        "conditions": ["answer"], "samples": 2, "seed": 0,
    },
    "two_reviewed": {
        "kind": "retries", "store": "other", "first": 2, "conditions": ["trace"], "instruction": "review",
        "layout": "native", "samples": 4, "seed": 3,
    },
    "other_answer": {
        "kind": "retries", "store": "other", "attempts": "wrong", "conditions": ["floor_random_wrong"],
        "samples": 2, "seed": 0,
    },
    "edited": {
        "kind": "retries", "store": "other", "attempts": "wrong", "conditions": ["trace"],
        "edits": ["conclusion_redirected", "confidence_stripped"], "samples": 2, "seed": 0,
    },
    "other_model": {
        "kind": "retries", "store": "other", "attempts": "wrong", "conditions": ["foreign_trace"],
        "samples": 2, "seed": 0,
    },
    "other_problem": {
        "kind": "retries", "store": "other", "attempts": "wrong", "conditions": ["other_item_trace_note"],
        "samples": 2, "seed": 0,
    },
    "history": {
        "kind": "retries", "store": "other", "attempts": "wrong", "with_attempts_of": "one_correct",
        "conditions": ["fresh", "answer"], "not_run": {"test.think": ["answer"]}, "samples": 2, "seed": 0,
    },
    "no_puzzles": {
        "kind": "retries", "store": "other", "benchmarks": ["aime"], "conditions": ["fresh"], "samples": 2, "seed": 0,
    },
    "two_drafts": {
        "kind": "retries", "store": "other", "benchmarks": ["kk"], "attempts": "wrong", "conditions": ["cheng_2f"],
        "instruction": "cheng", "samples": 2, "seed": 0,
    },
}  # fmt: skip


def store_first_attempts(root, setting, requests, records, wrong="knave"):
    """Two first attempts per puzzle: a wrong and a correct one. The wrong one of the first puzzle calls everybody
    a `wrong`. That of the second puzzle gives the correct assignment as lists, which an earlier grader did not
    read: the revised grade is "correct"."""
    samples = ShardWriter(root / "screen" / setting.name, "s")
    grades = ShardWriter(root / "screen" / setting.name / "verdicts", "g")
    for made in sorted(requests, key=lambda r: records[r.request_id]["source_id"]):
        fields = records[made.request_id]
        gold = json.loads(kk.generate(int(fields["source_id"])).gold)
        as_lists = {role + "s": [name for name in gold if gold[name] == role] for role in ("knight", "knave")}
        for idx, final in enumerate([json.dumps(as_lists), json.dumps(gold)]):
            if fields["source_id"] == "1000000" and idx == 0:
                final = json.dumps(dict.fromkeys(gold, wrong))
            key = {"request_id": made.request_id, "sample_idx": idx}
            samples.append(key | fields | {"modespec_hash": setting.hash, "truncated": False, "reasoning_closed": True,
                                           "reasoning_text": f"T{idx}", "final_text": final,
                                           "n_output_tokens": 9})  # fmt: skip
            old = fields["source_id"] == "1000001" and idx == 0
            grades.append(key | {"parsed_answer": final, "category": "gold" if idx else "other", "correct": bool(idx),
                                 "verifier": "rb-verify@0.2" if old else VERIFIER_VERSION})  # fmt: skip
    samples.finalize()
    grades.finalize()


def test_build_from_the_experiment_files(make_setting, tmp_path, monkeypatch):
    setting = make_setting()
    first, first_records = build(EXPERIMENTS, "first_attempts", setting, tmp_path)
    assert sorted(r["source_id"] for r in first_records.values()) == ["1000000", "1000001"]
    assert {r.n for r in first} == {2} and {r["split"] for r in first_records.values()} == {"confirm"}
    store_first_attempts(tmp_path, setting, first, first_records)

    # every sampled attempt gets a summary call, the re-graded one too
    summary_calls, summary_records = build(EXPERIMENTS, "summaries", setting, tmp_path)
    assert len(summary_calls) == 4 and {r.max_tokens for r in summary_calls} == {16}
    by_puzzle = {}
    for made in summary_calls:
        by_puzzle.setdefault(summary_records[made.request_id]["source_id"], []).append(made)
    # the wrong attempt of the first puzzle (its reasoning is "T0") gets a summary
    wrong_first = next(m for m in by_puzzle["1000000"] if "T0" in text_of(m))
    aux = ShardWriter(tmp_path / "aux" / setting.name, "a")
    aux.append({"request_id": wrong_first.request_id, "sample_idx": 0, "final_text": "A summary.", "truncated": False,
                "reasoning_closed": True, **summary_records[wrong_first.request_id]})  # fmt: skip
    aux.finalize()

    retries, records = build(EXPERIMENTS, "conditions", setting, tmp_path)
    made = sorted((r["source_id"], r["carried_correct"], r["carrier"]) for r in records.values())
    assert made == [
        ("1000000", False, "final"), ("1000000", False, "fresh"), ("1000000", False, "summary"),
        ("1000000", False, "trace_verdict"),
        ("1000000", True, "final"), ("1000000", True, "fresh"),
        ("1000001", True, "final"), ("1000001", True, "fresh"),  # its wrong attempt is correct for the revised grader
    ]  # fmt: skip
    assert {r.n for r in retries} == {2}
    assert {r["sel_weight"] for r in records.values()} == {1.0}

    # without thinking, the final-response condition is not run
    plain = make_setting(mode="nothink")
    store_first_attempts(
        tmp_path, plain, *build(EXPERIMENTS, "first_attempts", plain, tmp_path), wrong="knight"
    )
    (tmp_path / "aux" / plain.name).mkdir()
    _, records = build(EXPERIMENTS, "conditions", plain, tmp_path)
    assert sorted({r["carrier"] for r in records.values()}) == ["fresh", "trace_verdict"]

    with pytest.raises(ValueError, match="experiment judge: unknown kind 'judging'"):
        build(EXPERIMENTS | {"judge": {"kind": "judging"}}, "judge", setting, tmp_path)

    # only the attempts at problems of the benchmarks an experiment lists; and a second draft from the setting's
    # own first attempts (the puzzles have one wrong first attempt each, so there is none)
    assert build(EXPERIMENTS, "no_puzzles", setting, tmp_path) == ([], {})
    assert build(EXPERIMENTS, "two_drafts", setting, tmp_path) == ([], {})
    assert (
        len(
            build(
                EXPERIMENTS | {"puzzles": EXPERIMENTS["no_puzzles"] | {"benchmarks": ["kk"]}},
                "puzzles",
                setting,
                tmp_path,
            )[0]
        )
        == 3
    )

    # the attempts of another experiment besides its own (here: the first correct one), each once; and a
    # condition that is not run on one of the settings
    _, records = build(EXPERIMENTS, "history", setting, tmp_path)
    assert sorted((r["carried_correct"], r["carrier"]) for r in records.values()) == [
        (False, "fresh"),
        (True, "fresh"),
    ]
    both = EXPERIMENTS | {
        "twice": EXPERIMENTS["history"] | {"attempts": "correct", "first": 1, "not_run": {}}
    }
    assert sorted(r["carrier"] for r in build(both, "twice", setting, tmp_path)[1].values()) == [
        "answer",
        "fresh",
    ]
    _, records = build(EXPERIMENTS, "history", plain, tmp_path)
    assert sorted({r["carrier"] for r in records.values()}) == ["answer", "fresh"]

    # another problem's reasoning comes from the setting's own first attempts: here those at the other puzzle
    (made,), records = build(EXPERIMENTS, "other_problem", setting, tmp_path)
    (fields,) = records.values()
    name, _, sample_idx = fields["e22_donor_key"]
    assert (name, fields["source_id"], fields["e22_own_reasoning_tokens"]) == ("test.think", "1000000", 2)
    assert fields["e22_donor_item_id"] != fields["item_id"] and fields["e22_same_benchmark"]
    assert f"<previous_attempt>\nT{sample_idx}\n" in text_of(made)

    # the reasonings of the setting's first attempts are also read for another family's reasoning; the store
    # holds puzzles only, so there is none
    crossing = EXPERIMENTS["other_problem"] | {"conditions": ["crossfamily_trace_verdict"]}
    assert build(EXPERIMENTS | {"crossing": crossing}, "crossing", setting, tmp_path) == ([], {})

    # encyclopedia text comes from the article file of the problem's task family
    (tmp_path / "articles").mkdir()
    (tmp_path / "articles" / "puzzle.json").write_text(
        json.dumps([{"title": "Logic", "text": "Logic is old."}])
    )
    monkeypatch.setattr(built, "ARTICLES", tmp_path / "articles")
    article = EXPERIMENTS["other_problem"] | {"conditions": ["domain_trace_verdict"]}
    (made,), records = build(EXPERIMENTS | {"article": article}, "article", setting, tmp_path)
    (fields,) = records.values()
    # the wrong attempt's reasoning, "T0", has two tokens
    assert "<previous_attempt>\nLo\n" in text_of(made)
    assert (fields["domain_family"], fields["domain_first_article"]) == ("puzzle", "Logic")

    # the settings an experiment lists, and which attempts it retries
    (made,), records = build(EXPERIMENTS, "one_correct", setting, tmp_path)
    assert [r["carried_correct"] for r in records.values()] == [True] and made.n == 2
    with pytest.raises(ValueError, match="experiment one_correct does not run on test.nothink"):
        build(EXPERIMENTS, "one_correct", plain, tmp_path)
    with pytest.raises(KeyError, match="incorrect"):
        build(
            EXPERIMENTS | {"typo": EXPERIMENTS["one_correct"] | {"attempts": "incorrect"}},
            "typo",
            setting,
            tmp_path,
        )

    # the experiment's instruction, layout, samples and seed reach the requests
    retries, records = build(EXPERIMENTS, "two_reviewed", setting, tmp_path)
    assert 1 <= len(retries) <= 2
    assert {(r["frame"], r["placement"]) for r in records.values()} == {("review", "native")}
    shown = condition_id(CONDITIONS["trace"], "review", "native")
    assert {r.n for r in retries} == {4}
    assert {r.seed for r in retries} == {
        seed_from(3, r["attempt_id"], shown, setting.hash) for r in records.values()
    }


def store_retries(root, setting, requests, outputs):
    """Stored outputs of retry requests: per request, (text, finish reason, reasoning closed) for each sample."""
    writer = ShardWriter(root / setting.name, "r")
    for made, samples in zip(requests, outputs, strict=True):
        for idx, (text, finish_reason, closed) in enumerate(samples):
            tokens = [ord(c) for c in text] + ([7] if finish_reason == "stop" else [])
            writer.append({"request_id": made.request_id, "sample_idx": idx, "text": text, "token_ids": tokens,
                           "n_output_tokens": len(tokens), "finish_reason": finish_reason,
                           "reasoning_closed": closed})  # fmt: skip
    writer.finalize()


def test_build_continues_stored_retries(make_setting, tmp_path):
    from tests.test_continuation import CLOSE, Closing

    setting, plain = make_setting(template=Closing()), make_setting(mode="nothink", template=Closing())
    experiments = EXPERIMENTS | {
        "pasted": {"kind": "retries", "store": "core", "attempts": "wrong", "conditions": ["fresh", "trace"],
                   "samples": 2, "seed": 0},
        "closed": {"kind": "continuations", "store": "closed", "of": ["pasted", "one_correct"],
                   "continue": "ended inside the reasoning", "seed": 0, "seed_salt": ":close:{request}:{sample}"},
        "longer": {"kind": "continuations", "store": "longer", "of": ["pasted"], "conditions": ["fresh"],
                   "continue": "stopped at the window", "window": {"test.think": 200_000}, "seed": 4,
                   "seed_salt": ":more:{sample}"},
    }  # fmt: skip
    for one in (setting, plain):
        store_first_attempts(tmp_path, one, *build(experiments, "first_attempts", one, tmp_path))
    (fresh, pasted), records = build(experiments, "pasted", setting, tmp_path)
    assert [records[r.request_id]["carrier"] for r in (fresh, pasted)] == ["fresh", "trace"]
    # the fresh retry's first sample was cut off; the first sample of the pasted one ended inside its reasoning
    outputs = [
        [("abcde", "length", False), ("ok", "stop", True)],
        [("Hm", "stop", False), ("ok", "stop", True)],
    ]
    store_retries(tmp_path / "core", setting, [fresh, pasted], outputs)
    (one_correct,), _ = build(experiments, "one_correct", setting, tmp_path)
    store_retries(tmp_path / "other", setting, [one_correct], [[("ok", "stop", True)]])

    (made,), stored = build(experiments, "closed", setting, tmp_path)
    (fields,) = stored.values()
    assert text_of(made) == text_of(pasted) + "Hm" + CLOSE and made.n == 1
    assert made.max_tokens == pasted.max_tokens - 2 - len(CLOSE)
    about = records[pasted.request_id]
    assert fields == about | {
        "source_store": "core", "source_request_id": pasted.request_id, "source_sample_idx": 0,
        "prev_text": "Hm" + CLOSE, "prev_n_output_tokens": 2,
        "seed": seed_from(0, about["attempt_id"], about["condition_id"], f"{setting.hash}:close:{pasted.request_id}:0"),
        "max_tokens": made.max_tokens, "prompt_sha": request_fields(made, setting)["prompt_sha"],
    }  # fmt: skip
    assert fields["n_prompt_tokens"] == len(pasted.prompt_token_ids) and fields["max_model_len"] == 100_000

    # under a larger window, and only the condition the experiment names
    (made,), stored = build(experiments, "longer", setting, tmp_path)
    (fields,) = stored.values()
    assert text_of(made) == text_of(fresh) + "abcde" and made.max_tokens == fresh.max_tokens - 5
    assert (fields["source_request_id"], fields["max_model_len"]) == (fresh.request_id, 200_000)
    assert made.seed == seed_from(4, fields["attempt_id"], fields["condition_id"], f"{setting.hash}:more:0")
    # a window that the continued prompt fills leaves nothing to continue with
    tight = experiments["longer"] | {"window": {"test.think": len(fresh.prompt_token_ids) + 5}}
    assert build(experiments | {"tight": tight}, "tight", setting, tmp_path) == ([], {})

    # a source experiment that does not run on the setting is left out: one_correct runs with thinking only
    retries, _ = build(experiments, "pasted", plain, tmp_path)
    store_retries(tmp_path / "core", plain, retries, [[("Hm", "stop", False)]] * len(retries))
    made, _ = build(experiments, "closed", plain, tmp_path)
    assert len(made) == len(retries) == 2


def earlier(sample_idx, outcome="other", answer="6", reasoning="Six.", final="\\boxed{6}"):
    return {"request_id": "q", "sample_idx": sample_idx, "reasoning": reasoning, "final": final,
            "outcome": outcome, "answer": answer, "n_output_tokens": 9}  # fmt: skip


def test_a_later_retry_of_a_chain(make_setting, sum_problem):
    setting, wrong = make_setting(template=ChatML()), attempt("a1", sum_problem, False)
    experiment = {"skip": ["control strings"], "seed": 2, "seed_salt": ":later:r{round}"}

    def later(arm, history, round_=2):
        return built.later_request(setting, sum_problem, wrong, arm, round_, history, experiment)

    made, fields = later("latest_final_verdict", [earlier(0)])
    assert text_of(made).endswith(
        "<previous_attempt>\n\\boxed{6}\n</previous_attempt>\nThat attempt was judged incorrect. "
        "Solve the problem.<|im_end|>\n"
    )
    assert (made.n, made.max_tokens) == (1, 128)
    # stored with the retries of store/stageD/E37
    assert fields["condition_id"] == "965b48d33aa75efe0a907999ab35d25bab61c99fd5c235662c166869fbaecfd7"
    assert made.seed == seed_from(2, "a1", fields["condition_id"], setting.hash + ":later:r2")
    assert {k: fields[k] for k in ("carrier", "carrier_effective", "placement", "round", "arm", "w", "w_first")} == {
        "carrier": "latest_final_verdict_r2", "carrier_effective": "latest_final_verdict_r2", "placement": "user",
        "round": 2, "arm": "latest_final_verdict", "w": "6", "w_first": "5",
    }  # fmt: skip
    assert fields["chain_request_ids"] == ["q:0"] and fields["n_prompt_tokens"] == len(made.prompt_token_ids)
    # the chat history with the reasoning kept, third round
    made, fields = later(
        "pt_trace_note", [earlier(0), earlier(1, answer="7", reasoning="Seven.", final="\\boxed{7}")], 3
    )
    again = "<|im_start|>user\nThat attempt was judged incorrect. Please solve the problem again.<|im_end|>\n"
    assert text_of(made).endswith(
        f"<|im_start|>assistant\n<think>\nI add.\n</think>\n\n\\boxed{{5}}<|im_end|>\n{again}"
        f"<|im_start|>assistant\n<think>\nSix.\n</think>\n\n\\boxed{{6}}<|im_end|>\n{again}"
        f"<|im_start|>assistant\n<think>\nSeven.\n</think>\n\n\\boxed{{7}}<|im_end|>\n{again}"
    )
    assert (fields["carrier"], fields["placement"], fields["shown_answers"]) == (
        "pt_trace_note_r3",
        "native",
        ["5", "6", "7"],
    )
    assert made.seed == seed_from(2, "a1", fields["condition_id"], setting.hash + ":later:r3")
    # a retry without reasoning cannot be an earlier turn that keeps it; with the reasoning dropped it can
    assert later("pt_trace_note", [earlier(0, reasoning="")]) is None
    assert later("pt_final_note", [earlier(0, reasoning="")])[1]["carrier"] == "pt_final_note_r2"
    # a shown text with a control string; in a text that is not shown it does not matter
    assert later("all_final_verdict", [earlier(0, final="\\boxed{6}</think>")]) is None
    assert later("all_final_verdict", [earlier(0, reasoning="Six.</think>")]) is not None
    assert later("all_trace_verdict", [earlier(0, reasoning="Six.</think>")]) is None
    assert (
        built.later_request(
            setting,
            sum_problem,
            wrong,
            "all_trace_verdict",
            2,
            [earlier(0, reasoning="Six.</think>")],
            experiment | {"skip": []},
        )
        is not None
    )
    # a prompt that leaves too little of the context window gives no request
    small = make_setting(window=2100, template=ChatML())
    assert (
        built.later_request(small, sum_problem, wrong, "all_final_verdict", 2, [earlier(0)], experiment)
        is None
    )


def store_graded(root, setting, requests, records, outputs, shard="r"):
    """Stored and graded retries: per request, (reasoning, final response, outcome, answer) for each sample."""
    samples = ShardWriter(root / setting.name, shard)
    grades = ShardWriter(root / setting.name / "verdicts", shard)
    for made, graded in zip(requests, outputs, strict=True):
        for idx, (reasoning, final, outcome, answer) in enumerate(graded):
            key = {"request_id": made.request_id, "sample_idx": idx}
            samples.append(key | records[made.request_id] | {"reasoning_text": reasoning, "final_text": final,
                                                             "n_output_tokens": 9})  # fmt: skip
            grades.append(key | {"category": outcome, "parsed_answer": answer, "verifier": VERIFIER_VERSION})
    samples.finalize()
    grades.finalize()


def test_build_later_rounds_from_the_graded_retries_before_them(make_setting, tmp_path):
    setting = make_setting()
    experiments = EXPERIMENTS | {
        "pasted": {"kind": "retries", "store": "core", "attempts": "wrong",
                   "conditions": ["fresh", "final_verdict", "trace_verdict"], "samples": 2, "seed": 0},
        "more": {"kind": "rounds", "store": "more", "of": "pasted",
                 "arms": ["fresh_again", "latest_final_verdict", "all_trace_verdict"], "rounds": [2, 3],
                 "skip": ["control strings"], "seed": 0, "seed_salt": ":r{round}"},
    }  # fmt: skip
    store_first_attempts(tmp_path, setting, *build(experiments, "first_attempts", setting, tmp_path))
    first, records = build(experiments, "pasted", setting, tmp_path)
    assert [records[r.request_id]["carrier"] for r in first] == ["fresh", "final_verdict", "trace_verdict"]
    wrong = ("Hm.", "no", "other", "no")
    outputs = [
        [wrong, wrong],
        [("Ra.", "ra", "other", "ra"), wrong],
        [(" Ta.\n", "ta", "other", "ta"), wrong],
    ]
    store_graded(tmp_path / "core", setting, first, records, outputs)

    # round two of the two pasted arms; the two stored fresh retries were wrong, so a third fresh retry
    made, later = build(experiments, "more", setting, tmp_path)
    by_name = {later[r.request_id]["carrier"]: r for r in made}
    assert sorted(by_name) == ["all_trace_verdict_r2", "fresh_again_r3", "latest_final_verdict_r2"]
    assert {r.n for r in made} == {1}
    assert "<previous_attempt>\nra\n</previous_attempt>" in text_of(by_name["latest_final_verdict_r2"])
    # the attempt and its first retry, with their reasoning (stored with white space around it)
    assert "<previous_attempt>\nT0\n" in text_of(by_name["all_trace_verdict_r2"])
    assert "<previous_attempt>\nTa.\nta\n</previous_attempt>" in text_of(by_name["all_trace_verdict_r2"])
    fields = later[by_name["latest_final_verdict_r2"].request_id]
    assert (
        fields["chain_request_ids"] == [f"{first[1].request_id}:0"] and fields["earlier_output_tokens"] == 9
    )
    assert text_of(by_name["fresh_again_r3"]) == text_of(first[0])

    # round three once round two is stored and graded: the chain of the retry that was correct has ended
    second = [by_name["latest_final_verdict_r2"], by_name["all_trace_verdict_r2"]]
    store_graded(
        tmp_path / "more", setting, second, later, [[("Rb.", "rb", "w", "rb")], [("Tb.", "tb", "gold", "x")]]
    )
    made, later = build(experiments, "more", setting, tmp_path)
    names = sorted(later[r.request_id]["carrier"] for r in made)
    assert names == [
        "all_trace_verdict_r2",
        "fresh_again_r3",
        "latest_final_verdict_r2",
        "latest_final_verdict_r3",
    ]
    third = next(r for r in made if later[r.request_id]["carrier"] == "latest_final_verdict_r3")
    assert "<previous_attempt>\nrb\n</previous_attempt>" in text_of(third)
    assert later[third.request_id]["chain_request_ids"] == [
        f"{first[1].request_id}:0",
        f"{second[0].request_id}:0",
    ]

    # a fourth round is built from the third, once that is stored and graded
    four = experiments | {"four": experiments["more"] | {"rounds": [2, 3, 4]}}
    assert len(build(four, "four", setting, tmp_path)[0]) == 4
    store_graded(tmp_path / "more", setting, [third], later, [[("Rc.", "rc", "other", "rc")]], "r3")
    made, fourth = build(four, "four", setting, tmp_path)
    last = next(r for r in made if fourth[r.request_id]["carrier"] == "latest_final_verdict_r4")
    assert "<previous_attempt>\nrc\n</previous_attempt>" in text_of(last) and len(made) == 5

    # retries of correct attempts and of edited copies are no rounds of a chain; a retry without a grade is an error
    samples = ShardWriter(tmp_path / "more" / setting.name, "x")
    stored = later[second[0].request_id] | {"reasoning_text": "R", "final_text": "r", "n_output_tokens": 1}
    samples.append(stored | {"request_id": "c", "sample_idx": 0, "carried_correct": True})
    samples.append(stored | {"request_id": "e", "sample_idx": 0, "edit_type": "conclusion_removed"})
    samples.append(stored | {"request_id": "other", "sample_idx": 0, "carrier": "final"})
    samples.finalize()
    assert len(build(experiments, "more", setting, tmp_path)[0]) == 4
    samples = ShardWriter(tmp_path / "more" / setting.name, "y")
    samples.append(stored | {"request_id": "ungraded", "sample_idx": 3})
    samples.finalize()
    with pytest.raises(ValueError, match="retry ungraded:3 in .*more.test.think has no grade"):
        build(experiments, "more", setting, tmp_path)


def test_build_the_judgments_of_another_settings_attempts(make_setting, tmp_path, monkeypatch):
    judge, plain = make_setting(), make_setting(mode="nothink")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "test.yaml").write_text(json.dumps(judge.config.model_dump(mode="json")))
    monkeypatch.setattr(settings, "MODELS", tmp_path / "models")
    experiments = EXPERIMENTS | {
        "judge": {"kind": "judgments", "store": "judged", "settings": ["test.think"], "of": ["test.nothink"],
                  "max_tokens": 5000, "seed": 0, "seed_salt": "J"},
    }  # fmt: skip
    store_first_attempts(tmp_path, plain, *build(experiments, "first_attempts", plain, tmp_path))
    # the three sampled attempts of the judged setting: the re-graded one gets no judgment
    made, records = build(experiments, "judge", judge, tmp_path)
    assert len(made) == 3 and {(r.n, r.max_tokens) for r in made} == {(1, 5000)}
    assert sorted(r["carried_correct"] for r in records.values()) == [False, True, True]
    one = made[0]
    fields = records[one.request_id]
    assert text_of(one).startswith(
        "<system>You are a careful expert grader of solutions to math, science and logic problems.<user>Here is a "
        "problem and the final response of a solution attempt. You are not given a reference answer.\n\nProblem:\n"
        "On an island,"
    )
    assert one.seed == seed_from("J", fields["attempt_id"])
    assert (fields["attempt_model_mode"], fields["benchmark"], fields["bin"]) == ("test.nothink", "kk", 5)
    assert fields["max_model_len"] == 100_000 and fields["n_prompt_tokens"] == len(one.prompt_token_ids)
    # the prompt must leave the whole output cap of the judge's window
    longest = max(len(r.prompt_token_ids) for r in made)
    assert len(build(experiments, "judge", make_setting(window=longest + 5000), tmp_path)[0]) == 3
    assert len(build(experiments, "judge", make_setting(window=longest + 4999), tmp_path)[0]) < 3
    with pytest.raises(ValueError, match="experiment judge does not run on test.nothink"):
        build(experiments, "judge", plain, tmp_path)


def test_build_reads_the_other_answers_from_every_setting_with_the_same_problems(
    make_setting, tmp_path, monkeypatch
):
    setting, plain = make_setting(), make_setting(mode="nothink")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "test.yaml").write_text(json.dumps(setting.config.model_dump(mode="json")))
    monkeypatch.setattr(settings, "MODELS", tmp_path / "models")
    store_first_attempts(tmp_path, setting, *build(EXPERIMENTS, "first_attempts", setting, tmp_path))
    store_first_attempts(
        tmp_path, plain, *build(EXPERIMENTS, "first_attempts", plain, tmp_path), wrong="knight"
    )
    # the wrong attempt of the first puzzle calls everybody a knave; the only other wrong answer to the puzzle is
    # that of the setting without thinking, which calls everybody a knight
    (made,), records = build(EXPERIMENTS, "other_answer", setting, tmp_path)
    (fields,) = records.values()
    everybody_a_knight = json.dumps(dict.fromkeys(json.loads(kk.generate(1000000).gold), "knight"))
    assert (fields["source_id"], fields["random_wrong"]) == ("1000000", everybody_a_knight)
    assert f"A previous attempt concluded that the answer is {everybody_a_knight}. Solve" in text_of(made)

    # edited copies: the conclusion of the same attempt is replaced by that other answer; nothing to strip
    retries, records = build(EXPERIMENTS, "edited", setting, tmp_path)
    unedited, copy = sorted(records.values(), key=lambda r: r["edit_type"] != "none")
    assert (unedited["edit_type"], unedited["parent_attempt_id"]) == ("none", unedited["attempt_id"])
    assert (copy["edit_type"], copy["parent_attempt_id"], copy["w"]) == (
        "conclusion_redirected", unedited["attempt_id"], everybody_a_knight,
    )  # fmt: skip
    assert copy["attempt_id"] != unedited["attempt_id"] and copy["mc_parsed_after"] is not None
    with pytest.raises(ValueError, match="experiment typo: edits are made of wrong attempts only"):
        build(EXPERIMENTS | {"typo": EXPERIMENTS["edited"] | {"attempts": "all"}}, "typo", setting, tmp_path)
    stripping = EXPERIMENTS | {"stripped": EXPERIMENTS["edited"] | {"edits": ["confidence_stripped"]}}
    assert [r["edit_type"] for r in build(stripping, "stripped", setting, tmp_path)[1].values()] == ["none"]


def test_build_takes_another_models_attempts_from_the_models_with_the_same_thinking(
    make_setting, tmp_path, monkeypatch
):
    setting = make_setting()
    (tmp_path / "models").mkdir()
    for model in ("test", "peer"):
        config = setting.config.model_dump(mode="json") | {"name": model}
        (tmp_path / "models" / f"{model}.yaml").write_text(json.dumps(config))
    monkeypatch.setattr(settings, "MODELS", tmp_path / "models")
    design = EXPERIMENTS["first_attempts"]["settings"]["test.think"]
    names = ("test.think", "test.nothink", "peer.think", "peer.nothink")
    experiments = EXPERIMENTS | {
        "first_attempts": EXPERIMENTS["first_attempts"] | {"settings": dict.fromkeys(names, design)}
    }
    peer = Setting(*settings.specification("peer.think"), CharTemplate())
    store_first_attempts(tmp_path, setting, *build(experiments, "first_attempts", setting, tmp_path))
    store_first_attempts(
        tmp_path, peer, *build(experiments, "first_attempts", peer, tmp_path), wrong="knight"
    )
    # the only stored first attempts of another model with thinking are the peer's
    (made,), records = build(experiments, "other_model", setting, tmp_path)
    (fields,) = records.values()
    everybody_a_knight = json.dumps(dict.fromkeys(json.loads(kk.generate(1000000).gold), "knight"))
    assert (fields["foreign_model_mode"], fields["w"]) == ("peer.think", everybody_a_knight)
    assert f"<previous_attempt>\nT0\n{everybody_a_knight}\n</previous_attempt>" in text_of(made)
