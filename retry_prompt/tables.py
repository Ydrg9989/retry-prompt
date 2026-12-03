"""The released tables: one row per retry, per sampled attempt and per first attempt (paper Appendix A).

They are written from the stores with every grade as the revised grader gives it. An attempt whose grade the revised
grader changed keeps its rows and gets no weight: it leaves every table of the paper. No model text is released:
an answer is the extracted answer, and a multiple-choice answer its option letter (the terms of GPQA forbid its
problem text online). Column names use the paper's words; the names of conditions, settings and edits stay as stored.
"""

from __future__ import annotations

import io
import re
import string
from collections import Counter

import pandas as pd

from retry_prompt.attempts import Attempt, attempt_id, level_of
from retry_prompt.edits import SPACING, decorated, find_conclusion, standalone
from retry_prompt.grading import answers_equal, current_verdict, extract_letter
from retry_prompt.problems import Item
from retry_prompt.shown_text import answer_family

FAMILY = {"integer": "math", "expression": "math", "mc": "multiple choice", "puzzle": "puzzle"}
# stored name -> released name of the retry columns, in released order
RETRIES = {
    "source": "source",
    "model_mode": "setting",
    "item_id": "problem_id",
    "benchmark": "benchmark",
    "family": "family",
    "attempt_id": "attempt_id",
    "parent_attempt_id": "parent_attempt_id",
    "edit_type": "edit_type",
    "Z": "attempt_correct",
    "Z_selection": "attempt_correct_at_selection",
    "bin": "level",
    "p_hat_cf": "p_hat_cf",
    "sel_weight": "selection_weight",
    "w_nat": "attempt_weight",
    "carrier": "condition",
    "carrier_effective": "condition_shown",
    "frame": "frame",
    "placement": "placement",
    "condition_id": "condition_id",
    "round": "round",
    "request_id": "request_id",
    "sample_idx": "sample_idx",
    "replaces_source": "replaces_source",
    "replaces_request_id": "replaces_request_id",
    "replaces_sample_idx": "replaces_sample_idx",
    "Y": "retry_correct",
    "category": "outcome",
    "answer": "answer",
    "truncated": "truncated",
    "reasoning_closed": "reasoning_closed",
    "finish_reason": "finish_reason",
    "n_prompt_tokens": "n_prompt_tokens",
    "n_output_tokens": "n_output_tokens",
    "max_tokens": "max_tokens",
    "max_model_len": "max_model_len",
}
ATTEMPTS = ["setting", "attempt_id", "problem_id", "benchmark", "family", "correct", "correct_at_selection", "level",
            "p_hat_cf", "selection_weight", "attempt_weight", "n_first_attempts", "answer", "reasoning_tokens",
            "final_response_tokens", "judge"]  # fmt: skip
# The two stores of October whose continuations name the continued retry in their own fields: store -> (the field
# with the request id, the field with the sample index, the field with the store's name or the store itself).
# retry_prompt writes source_store, source_request_id and source_sample_idx.
CONTINUED = {
    "stageC/E19b": ("core_request_id", "core_sample_idx", "carry_core"),
    "stageC/close": ("source_request_id", "source_sample_idx", "close_source"),
}


def released_answer(problem: Item, final_response: str, parsed: str | None, what: str) -> str | None:
    """The answer as released. The grade of a multiple-choice output holds the option's text, which two options of
    one GPQA problem share, so the letter is read again with the grader's rule."""
    if parsed is None or problem.answer_space.kind != "mc":
        return parsed
    options = problem.answer_space.options
    letter = extract_letter(final_response, len(options))
    if letter is None or options[string.ascii_uppercase.index(letter)] != parsed:
        raise ValueError(f"{what}: letter {letter} does not give the graded option")
    return letter


def revised(first: dict[str, list[dict]], setting: str) -> dict[str, dict]:
    """Per first attempt of a setting, by attempt id, under the revised grader: whether it is correct, the share of
    the problem's other first attempts that are correct, its difficulty level, and how many eligible first attempts
    at the problem have its correctness (finished, with a readable answer). An attempt's weight is that count times
    its selection weight. `first` holds the rows of attempts.read_first_attempts."""
    out = {}
    for problem_id, rows in first.items():
        n_correct = sum(r["correct"] for r in rows)
        eligible = Counter(
            r["correct"]
            for r in rows
            if not r["truncated"] and r["reasoning_closed"] and r["revised_outcome"] in ("gold", "other")
        )
        for r in rows:
            p_hat = (n_correct - r["correct"]) / (len(rows) - 1)
            out[attempt_id(setting, r["request_id"], r["sample_idx"])] = {
                "item_id": problem_id,
                "Z": int(r["correct"]),
                "p_hat_cf": p_hat,
                "bin": level_of(p_hat),
                "n_first_attempts": eligible[r["correct"]],
            }
    return out


def attempt_weight(now: dict, correct_at_selection: bool, selection_weight: float, what: str) -> float:
    """The weight of a sampled attempt: the eligible first attempts at its problem with its correctness, times its
    selection weight. None for an attempt whose grade the revised grader changed."""
    if bool(now["Z"]) != bool(correct_at_selection):
        return float("nan")
    if not now["n_first_attempts"] or not selection_weight > 0:
        raise ValueError(f"{what}: no eligible first attempt of its correctness, or no selection weight")
    return now["n_first_attempts"] * selection_weight


def continued(source: str, record: dict) -> tuple:
    """(store, request id, sample index) of the stored retry that this one continues or runs again; Nones for a
    retry that does neither. A rerun keeps the sample index of the retry it replaces."""
    if "source_store" in record:
        return record["source_store"], record["source_request_id"], record["source_sample_idx"]
    if source not in CONTINUED:
        return None, None, None
    request, sample, store = CONTINUED[source]
    if source == "stageC/close":
        named = record[store]
        return "carry_core" if named == "core" else f"stageC/{named}", record[request], record[sample]
    rerun = record["e19b_mode"] != "continuation"
    return store, record[request], record["sample_idx"] if rerun else record[sample]


def retry_row(
    source: str, setting: str, record: dict, grade: dict, problem: Item, now: dict, budget: tuple[int, int]
) -> dict:
    """One released retry, under the stored column names (RETRIES gives the released ones). `now` is the revised
    state of the attempt that the retried attempt is or was edited from (`revised`); `budget` the output cap and the
    context window for a record that does not hold them."""
    what = f"{source}/{setting} {record['request_id'][:12]}:{record['sample_idx']}"
    graded = current_verdict(record, grade, w=record["w"])
    selection_weight = float(record.get("sel_weight", 1.0))
    placement, condition = record["placement"], record["carrier"]
    # the chat templates drop the reasoning of an earlier turn; records of 30 Sep name the full attempt there
    final_only = placement == "assistant_turn" and condition == "trace"
    store, request_id, sample_idx = continued(source, record)
    return {
        "source": source,
        "model_mode": setting,
        "item_id": record["item_id"],
        "benchmark": record["benchmark"],
        "family": FAMILY[record["kind"]],
        "attempt_id": record["attempt_id"],
        "parent_attempt_id": record.get("parent_attempt_id") or record["attempt_id"],
        "edit_type": record.get("edit_type", "none"),
        "Z": now["Z"],
        "Z_selection": int(bool(record["carried_correct"])),
        "bin": now["bin"],
        "p_hat_cf": now["p_hat_cf"],
        "sel_weight": selection_weight,
        "w_nat": attempt_weight(now, record["carried_correct"], selection_weight, what),
        "carrier": condition,
        "carrier_effective": "final_only" if final_only else record["carrier_effective"],
        "frame": record["frame"],
        "placement": placement,
        "condition_id": record["condition_id"],
        "round": record.get("round", 1),  # only later rounds record one
        "request_id": record["request_id"],
        "sample_idx": record["sample_idx"],
        "replaces_source": store,
        "replaces_request_id": request_id,
        "replaces_sample_idx": sample_idx,
        "Y": int(bool(graded["correct"])),
        "category": graded["category"],
        "answer": released_answer(problem, record["final_text"], graded["parsed_answer"], what),
        "truncated": int(bool(record["truncated"])),
        "reasoning_closed": record["reasoning_closed"],
        "finish_reason": record["finish_reason"],
        "n_prompt_tokens": record["n_prompt_tokens"],
        # a continuation counts the tokens written before it too
        "n_output_tokens": record.get("n_output_tokens_total", record["n_output_tokens"]),
        "max_tokens": record.get("max_tokens", budget[0]),
        "max_model_len": record.get("max_model_len", budget[1]),
    }


def retries_table(rows: pd.DataFrame) -> pd.DataFrame:
    t = rows[list(RETRIES)].rename(columns=RETRIES)
    t = t.astype({"attempt_correct": bool, "attempt_correct_at_selection": bool, "retry_correct": bool,
                  "truncated": bool, "reasoning_closed": bool, "level": int, "round": int,
                  "replaces_sample_idx": "Int64", "max_tokens": int, "max_model_len": int})  # fmt: skip
    # the three text columns with missing values are written as Python objects, as the released file has them
    t = t.astype({"replaces_source": object, "replaces_request_id": object, "answer": object})
    twice = t.duplicated(["source", "setting", "request_id", "sample_idx"])
    if twice.any():
        raise ValueError(
            f"{twice.sum()} retries twice, e.g. {t[twice].iloc[0][['source', 'request_id']].to_dict()}"
        )
    return t.sort_values(["source", "setting", "request_id", "sample_idx"], ignore_index=True)


def first_attempt_row(setting: str, problem: Item, row: dict, sampled: bool | None, count_tokens) -> dict:
    """One released first attempt. `row` is a row of attempts.read_first_attempts; `sampled` says whether the
    attempt was sampled as correct, as wrong, or (None) not at all. A sampled attempt gets the token counts of its
    reasoning and final response."""
    what = f"first attempt {row['request_id'][:12]}:{row['sample_idx']} of {setting}"
    if sampled is not None and sampled != row["correct_at_selection"]:
        raise ValueError(f"{what}: sampled as correct={sampled}, graded {row['correct_at_selection']}")
    reasoning_tokens = final_tokens = None
    if sampled is not None:
        final_tokens = count_tokens(row["final_response"].strip())
        if row["reasoning"] is not None:  # None without thinking, and in one attempt of gpt-oss-20b
            reasoning_tokens = count_tokens(row["reasoning"].strip())
    return {
        "setting": setting,
        "problem_id": problem.item_id,
        "benchmark": row["benchmark"],
        "family": FAMILY[problem.answer_space.kind],
        "attempt_id": attempt_id(setting, row["request_id"], row["sample_idx"]),
        "request_id": row["request_id"],
        "sample_idx": row["sample_idx"],
        "answer": released_answer(problem, row["final_response"], row["revised_answer"], what),
        "correct": row["correct"],
        "outcome": row["revised_outcome"],
        "correct_at_selection": row["correct_at_selection"],
        "outcome_at_selection": row["outcome_at_selection"],
        "truncated": row["truncated"],
        "reasoning_closed": row["reasoning_closed"],
        "n_output_tokens": row["n_output_tokens"],
        "sampled": None if sampled is None else "correct" if sampled else "wrong",
        "reasoning_tokens": reasoning_tokens,
        "final_response_tokens": final_tokens,
    }


def attempt_row(attempt: Attempt, problem: Item, now: dict) -> dict:
    """One released sampled attempt, without what the first-attempt table and the judge add."""
    what = f"attempt {attempt.attempt_id[:12]} of {attempt.setting}"
    weight = attempt_weight(now, attempt.correct_at_selection, attempt.selection_weight, what)
    return {
        "setting": attempt.setting,
        "attempt_id": attempt.attempt_id,
        "problem_id": attempt.problem_id,
        "benchmark": attempt.benchmark,
        "family": FAMILY[problem.answer_space.kind],
        "correct": bool(now["Z"]),
        "correct_at_selection": attempt.correct_at_selection,
        "level": now["bin"],
        "p_hat_cf": now["p_hat_cf"],
        "selection_weight": attempt.selection_weight,
        "attempt_weight": weight,
        "n_first_attempts": None if weight != weight else now["n_first_attempts"],
    }


def attempts_table(attempts: pd.DataFrame, first: pd.DataFrame, judge: pd.DataFrame) -> pd.DataFrame:
    """The sampled attempts with their answer and token counts (from the first-attempt rows) and the judge's
    verdict, where it read the attempt."""
    sampled = first.loc[first.sampled.notna(), ["setting", "attempt_id", "answer", "reasoning_tokens",
                                                "final_response_tokens"]]  # fmt: skip
    a = attempts.merge(sampled, on=["setting", "attempt_id"], validate="one_to_one")
    a = a.merge(judge, on=["setting", "attempt_id"], how="outer", validate="one_to_one", indicator="joined")
    if (a.joined == "right_only").any():
        raise ValueError(
            f"judged attempts that were not sampled: {a.attempt_id[a.joined == 'right_only'].iloc[0]}"
        )
    a = a.astype({"correct": bool, "correct_at_selection": bool, "level": int, "n_first_attempts": "Int64",
                  "reasoning_tokens": "Int64", "final_response_tokens": "Int64"})  # fmt: skip
    return a[ATTEMPTS].sort_values(["setting", "attempt_id"])


def parquet_bytes(table: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    table.to_parquet(buffer, compression="zstd", index=False)
    return buffer.getvalue()


# ---- what the paper reads from texts (Appendices B, C and E) ------------------------------------------------------
# The released tables hold no text, so these columns are computed here. A text names an answer when it holds it as
# a standalone number or expression (math; answers of one character are not tested) or, for multiple choice, when
# it holds the option's text of at least eight characters, white space and case aside. Puzzle answers are not
# tested.
MATH = ("integer", "expression")
# A wrong attempt whose answer is the correct one in another notation, found when the flagged attempts were read:
# 100(2^100 - 1)/(2^101 - 1) against 50(1 - 1/(2^101 - 1)).
READ_AS_CORRECT = {"716a0d2100d8e17123f2c90434db95148202bb7e169f94dd5d9a73fe069c0d80"}


def searchable(problem: Item, answer: str | None) -> bool:
    kind = problem.answer_space.kind
    if not answer or kind == "puzzle":
        return False
    return len(answer) >= 2 if kind in MATH else len(" ".join(answer.split())) >= 8


def names(text: str | None, problem: Item, answer: str | None) -> bool | None:
    """Whether `text` names the answer; None where the rule cannot test it."""
    if not searchable(problem, answer):
        return None
    if problem.answer_space.kind in MATH:
        return standalone(answer).search(text or "") is not None
    return " ".join(answer.split()).lower() in " ".join((text or "").split()).lower()


def value_is_correct(problem: Item, answer: str | None) -> bool:
    """A possible miss of the grader: a math answer written as a statement ("\\max S = 12", "\\text{It is }12")
    whose value, after the last "=" and without spacing and text commands, the grader counts as correct."""
    if problem.answer_space.kind not in MATH or not answer or not decorated(answer):
        return False
    value = SPACING.sub("", answer).replace("\\displaystyle", "").split("\\approx")[0].split("=")[-1]
    value = re.sub(r"\\text\{[^{}]*\}", "", value).strip().rstrip(".").strip()
    return bool(value) and answers_equal(problem, value, problem.gold)


def share_giving(problem: Item, answers: list[str | None], shown: str | None) -> float | None:
    """The share of retries whose answer the grader counts as equal to `shown`; None without retries or without
    an answer to compare with."""
    if not answers or shown is None:
        return None
    return sum(a is not None and answers_equal(problem, a, shown) for a in answers) / len(answers)


def mentions_after_redirect(problem: Item, attempt: Attempt) -> int | None:
    """How often the attempt still states its answer after its conclusion was replaced by another: the standalone
    mentions in the reasoning and in the final response outside the conclusion. Math only; None where the answer
    cannot be found in prose (one character, or written as a statement) or the final response has no conclusion."""
    answer, conclusion = attempt.answer, find_conclusion(attempt.final_response, answer_family(problem))
    countable = problem.answer_space.kind in MATH and searchable(problem, answer) and not decorated(answer)
    if not countable or conclusion is None:
        return None
    start, end, _ = conclusion
    final, mention = attempt.final_response, standalone(answer)
    in_conclusion = len(mention.findall(final[start:end]))
    return len(mention.findall(attempt.reasoning or "")) + len(mention.findall(final)) - in_conclusion


def gives_other_problems_answer(
    problem: Item, parsed: str | None, letter: str | None, answer: str
) -> bool | None:
    """Whether a retry that was shown another problem's reasoning gives that problem's answer: by letter for
    multiple choice, by value for math; None for puzzles."""
    kind = problem.answer_space.kind
    if kind == "mc":
        options = problem.answer_space.options
        return parsed in options and string.ascii_uppercase[options.index(parsed)] == letter
    if kind in MATH:
        return parsed is not None and answers_equal(problem, parsed, answer)
    return None


def gives_original_answer(problem: Item, graded: dict, shown: str, original: str | None) -> bool:
    """Whether a retry of an attempt whose conclusion was replaced gives the attempt's original answer, the one its
    reasoning argues for: a wrong answer that is not the shown conclusion and equals the original one."""
    parsed = graded["parsed_answer"]
    if parsed is None or graded["correct"] or original is None or answers_equal(problem, parsed, shown):
        return False
    return answers_equal(problem, parsed, original)
