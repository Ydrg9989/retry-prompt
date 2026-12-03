"""What fills the parts of a condition's text: the attempt's own answer, reasoning and final response, or, where the
condition names another source, a summary, unrelated text of the same length, a different wrong answer, another
model's attempt, another problem's reasoning, half of the reasoning, encyclopedia text, the reasoning shuffled or
with an answer masked, or what a checker of the puzzle found (paper Sections 3 and 4.2, Appendices C and F).
Edited copies of attempts are made here too.

A source takes the attempt, its problem, the material loaded for the run and the experiment's seed. It returns the
parts it fills and the fields stored beside the retry, or None when it has nothing for the attempt; the retry is
then not run.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import replace

from retry_prompt.attempts import Attempt, seed_from
from retry_prompt.conditions import NOTE_SENTENCES, Condition, normalized
from retry_prompt.edits import (
    EDITS,
    Edited,
    conclusion_redirected,
    diff_regions,
    mask_answer,
    mask_control,
    remaining_mentions,
    sentence_ends,
    validate,
)
from retry_prompt.grading import answers_equal, parse_answer
from retry_prompt.problems import Item
from retry_prompt.puzzle_clues import violations

# The opening of Jane Austen's Pride and Prejudice (1813, public domain), repeated to the length needed.
PASSAGE = (
    "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. "
    "However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well "
    "fixed in the minds of the surrounding families, that he is considered the rightful property of some one or other of their daughters. "
    '"My dear Mr. Bennet," said his lady to him one day, "have you heard that Netherfield Park is let at last?" Mr. Bennet replied that he had not. '
    '"But it is," returned she; "for Mrs. Long has just been here, and she told me all about it." Mr. Bennet made no answer. '
    '"Do you not want to know who has taken it?" cried his wife impatiently. "You want to tell me, and I have no objection to hearing it." '
    "This was invitation enough. "
)
MIN_HALVED = 200  # tokens of reasoning below which it is not cut in halves
CORRECTIONS = 8  # of the length of a text that is matched to a number of tokens


def own_parts(attempt: Attempt) -> dict[str, str]:
    """The parts of an attempt by the names the condition texts use."""
    return {"answer": attempt.answer, "reasoning": attempt.reasoning or "", "final": attempt.final_response}


def passage(n_chars: int, text: str = PASSAGE) -> str:
    return (text * (n_chars // len(text) + 1))[:n_chars].rstrip()


def unrelated_text(n_tokens: int, count_tokens: Callable[[str], int], text: str = PASSAGE) -> str:
    """The passage (or another `text`), repeated if need be, cut to about `n_tokens` tokens of the setting's
    tokenizer: within 1%, or two tokens. Lengths are matched in tokens because mathematical text has fewer
    characters per token than prose. The first cut assumes 4.2 characters per token and is corrected in
    proportion. Where the text is dense in tokens (formulas) such steps can jump back and forth across the
    length asked for; after CORRECTIONS of them the number of characters is bisected instead."""

    tolerance = max(2, n_tokens // 100)
    cut = passage(int(n_tokens * 4.2), text)
    for _ in range(CORRECTIONS):
        n = count_tokens(cut)
        if abs(n - n_tokens) <= tolerance:
            return cut
        cut = passage(int(len(cut) * n_tokens / n), text)
    low, high = 1, len(cut)
    while count_tokens(passage(high, text)) < n_tokens:
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        cut = passage(middle, text)
        n = count_tokens(cut)
        if n < n_tokens - tolerance:
            low = middle
        elif n > n_tokens + tolerance:
            high = middle
        else:
            return cut
    raise ValueError(f"no cut of the text has {n_tokens} tokens")


def unrelated(attempt: Attempt, problem: Item, material: dict, seed: int) -> tuple[dict, dict]:
    """Unrelated text as long as the attempt (its reasoning and final response)."""
    reasoning, count = attempt.reasoning or "", material["count_tokens"]
    text = unrelated_text(count(f"{reasoning}\n{attempt.final_response}"), count)
    attempt_chars = len(reasoning) + len(attempt.final_response)
    return {"neutral": text}, {"neutral_chars": len(text), "attempt_chars": attempt_chars}


def unrelated_reasoning(
    attempt: Attempt, problem: Item, material: dict, seed: int
) -> tuple[dict, dict] | None:
    """Unrelated text in the place of the reasoning, and as long as it (Section 4.2)."""
    reasoning, count = (attempt.reasoning or "").strip(), material["count_tokens"]
    if not reasoning:
        return None
    text = unrelated_text(count(reasoning), count)
    return {"reasoning": text}, {"n_reasoning_tokens": count(reasoning), "n_unrelated_tokens": count(text)}


def usable_summaries(records: Iterable[dict]) -> dict[str, dict]:
    """attempt id -> the summary written of it and whether it holds the correct answer (multiple choice: not
    tested), from the stored outputs of the summary call. A summary that was cut off or is empty is left out."""
    summaries = {}
    for r in records:
        text = r["final_text"].strip()
        if r["aux_kind"] != "summary" or r["truncated"] or not r["reasoning_closed"] or not text:
            continue
        summaries[r["attempt_id"]] = {"text": text, "gold_leak": r["kind"] != "mc" and r["gold"] in text}
    return summaries


def summary(attempt: Attempt, problem: Item, material: dict, seed: int) -> tuple[dict, dict] | None:
    if attempt.attempt_id not in material["summaries"]:
        return None
    made = material["summaries"][attempt.attempt_id]
    return {"summary": made["text"]}, {"aux_gold_leak": made["gold_leak"]}


def other_answers(
    problems: dict[str, Item], first_attempts: Iterable[dict[str, list[dict]]]
) -> dict[str, list[str]]:
    """Per problem, the answers that a different wrong answer is drawn from: the options of a multiple-choice
    problem; otherwise the answers that the settings gave in their first attempts and that were graded wrong when
    the attempts were sampled (an empty answer, as in "\\boxed{}", is left out). `first_attempts` holds the rows of
    attempts.read_first_attempts, per setting."""
    pool = {problem_id: set() for problem_id in problems}
    for first in first_attempts:
        for problem_id, rows in first.items():
            pool[problem_id].update(
                r["answer"] for r in rows if r["outcome_at_selection"] == "other" and r["answer"]
            )
    for problem_id, problem in problems.items():
        if problem.answer_space.kind == "mc":
            pool[problem_id] = problem.answer_space.options
    return {problem_id: sorted(answers) for problem_id, answers in pool.items()}


def neither_correct_nor_own(problem: Item, attempt: Attempt, candidates: list, answer_of=str) -> list:
    """The candidates whose answer the grader counts as neither the correct answer nor the attempt's own."""
    taken = (problem.gold, attempt.answer)
    return [
        x for x in candidates if not any(answers_equal(problem, answer_of(x), answer) for answer in taken)
    ]


def other_wrong_answer(
    attempt: Attempt, problem: Item, material: dict, seed: int
) -> tuple[dict, dict] | None:
    others = neither_correct_nor_own(problem, attempt, material["other_answers"][problem.item_id])
    if not others:
        return None
    drawn = others[seed_from(seed, "rw", attempt.attempt_id) % len(others)]
    return {"answer": drawn}, {"random_wrong": drawn}


# ---- another model's attempt (Appendix C) ------------------------------------------------------------------------
def other_attempts(first_attempts: dict[str, dict[str, list[dict]]]) -> dict[str, list[dict]]:
    """Per problem, the wrong first attempts of other settings that can stand in for a setting's own: finished, and
    wrong with a readable answer for the revised grader. `first_attempts` holds the rows of
    attempts.read_first_attempts by setting; the candidates are ordered by setting, request and sample."""
    candidates = defaultdict(list)
    for setting, first in sorted(first_attempts.items()):
        for problem_id, rows in first.items():
            for r in sorted(rows, key=lambda r: (r["request_id"], r["sample_idx"])):
                finished = not r["truncated"] and r["reasoning_closed"] and r["final_response"]
                if finished and r["revised_outcome"] == "other" and r["revised_answer"]:
                    candidates[problem_id].append({
                        "setting": setting,
                        "reasoning": r["reasoning"] or "",
                        "final": r["final_response"],
                        "answer": r["revised_answer"],
                    })  # fmt: skip
    return candidates


def other_model(attempt: Attempt, problem: Item, material: dict, seed: int) -> tuple[dict, dict] | None:
    """Another model's wrong attempt at the problem in place of the setting's own: its reasoning and final
    response. Its answer is neither correct nor the own attempt's, and is the answer stored as shown (`w`)."""
    others = neither_correct_nor_own(
        problem, attempt, material["other_attempts"][problem.item_id], lambda x: x["answer"]
    )
    if not others:
        return None
    drawn = others[seed_from(seed, "foreign", attempt.attempt_id) % len(others)]
    about = {"foreign_model_mode": drawn["setting"], "foreign_w": drawn["answer"], "own_w": attempt.answer}
    return {"reasoning": drawn["reasoning"], "final": drawn["final"]}, {"w": drawn["answer"], **about}


def answer_family(problem: Item) -> str:
    kind = problem.answer_space.kind
    return kind if kind in ("mc", "puzzle") else "math"


def as_written(problem: Item, answer: str) -> str:
    """An answer as a final response writes it: a multiple-choice option by its letter."""
    if problem.answer_space.kind != "mc":
        return answer
    return string.ascii_uppercase[problem.answer_space.options.index(answer)]  # ValueError: not an option


def other_model_own_conclusion(
    attempt: Attempt, problem: Item, material: dict, seed: int
) -> tuple[dict, dict] | None:
    """The same attempt of another model, with the answer in its conclusion replaced by the own attempt's answer.
    None also when the conclusion cannot be replaced, or the result fails the check of the edit."""
    made = other_model(attempt, problem, material, seed)
    if made is None:
        return None
    parts, about = made
    try:
        edited = conclusion_redirected(
            parts["reasoning"] or None, parts["final"], about["foreign_w"], attempt.answer,
            answer_family(problem), as_written(problem, attempt.answer),
        )  # fmt: skip
    except ValueError:
        return None
    if not validate(problem, parts["reasoning"] or None, parts["final"], edited)[0]:
        return None
    return parts | {"final": edited.final}, about | {"w": attempt.answer}


# ---- another problem's reasoning, and half of the own (Section 4.2) ------------------------------------------------
def option_letter(problem: Item, answer: str) -> str | None:
    """The letter of a multiple-choice answer; None for another kind of problem, or an answer that is no option."""
    options = (problem.answer_space.kind == "mc" and problem.answer_space.options) or []
    return string.ascii_uppercase[options.index(answer)] if answer in options else None


def other_reasonings(
    first_attempts: dict[str, list[dict]], problems: dict[str, Item], setting: str, count_tokens: Callable
) -> list[dict]:
    """The reasonings that can stand in for an attempt's own as another problem's reasoning: of the setting's own
    first attempts that finished, with reasoning and an answer the grader could read; ordered by problem, request
    and sample. `first_attempts` holds the rows of attempts.read_first_attempts."""
    pool = []
    for problem_id, rows in sorted(first_attempts.items()):
        for r in sorted(rows, key=lambda r: (r["request_id"], r["sample_idx"])):
            reasoning = (r["reasoning"] or "").strip()
            finished = not r["truncated"] and r["reasoning_closed"] and reasoning
            if finished and r["outcome_at_selection"] in ("gold", "other") and r["answer"]:
                pool.append({
                    "key": [setting, r["request_id"], r["sample_idx"]],
                    "problem_id": problem_id,
                    "benchmark": r["benchmark"],
                    "family": answer_family(problems[problem_id]),
                    "reasoning": reasoning,
                    "tokens": count_tokens(reasoning),
                    "answer": r["answer"],
                    "letter": option_letter(problems[problem_id], r["answer"]),
                })  # fmt: skip
    return pool


def cut_to(text: str, n_tokens: int, count_tokens: Callable[[str], int]) -> str | None:
    """The longest beginning of `text` that ends with a sentence and has at most `n_tokens` tokens; all of it if it
    is short enough. None when no sentence ends that early. The sentence ends are bisected, since the number of
    tokens grows with the text."""
    if count_tokens(text) <= n_tokens:
        return text
    ends = [end for end, _ in sentence_ends(text)]
    low, high, best = 0, len(ends) - 1, None
    while low <= high:
        middle = (low + high) // 2
        if count_tokens(text[: ends[middle]]) <= n_tokens:
            best, low = ends[middle], middle + 1
        else:
            high = middle - 1
    return text[:best] if best else None


def of_another_problem(attempt: Attempt, problem: Item, pool: list[dict]) -> list[dict]:
    """The reasonings of the pool written for another problem of the same task family; for multiple choice, those
    with an answer whose letter is neither the correct answer's nor the attempt's."""
    family = answer_family(problem)
    taken = {option_letter(problem, problem.gold), option_letter(problem, attempt.answer), None}
    kept = []
    for other in pool:
        another = other["family"] == family and other["problem_id"] != problem.item_id
        if another and (family != "mc" or other["letter"] not in taken):
            kept.append(other)
    return kept


def nearest_cut(
    attempt: Attempt,
    candidates: list[dict],
    count_tokens: Callable[[str], int],
    salt: str,
    own_benchmark_first: bool,
    accept: Callable[[dict], bool],
) -> tuple[dict, str, int] | None:
    """The reasoning that stands in for the attempt's own, cut to at most its length in tokens (`cut_to`), and that
    length. Preferred, in this order: reasoning at least 90% as long, from the attempt's benchmark (if asked for),
    nearest in length; ties by a hash of `salt`, the attempt and the candidate. Only the thirty first candidates
    are tried, and of these the first that `accept` takes and that can be cut."""
    target = count_tokens((attempt.reasoning or "").strip())

    def rank(other: dict) -> tuple:
        tie = hashlib.sha256(f"{salt}:{attempt.attempt_id}:{json.dumps(other['key'])}".encode()).hexdigest()
        too_short = other["tokens"] < 0.9 * target
        elsewhere = own_benchmark_first and other["benchmark"] != attempt.benchmark
        return (too_short, elsewhere, abs(other["tokens"] - target), tie)

    for other in sorted(candidates, key=rank)[:30] if target else []:
        text = cut_to(other["reasoning"], target, count_tokens) if accept(other) else None
        if text is not None:
            return other, text, target
    return None


def other_problem(attempt: Attempt, problem: Item, material: dict, seed: int) -> tuple[dict, dict] | None:
    """Reasoning that the setting wrote for another problem of the same task family, in the place of the attempt's
    own reasoning (`nearest_cut`, the attempt's benchmark first). Its answer is neither this problem's correct
    answer nor the attempt's (multiple choice: by letter)."""
    count, mc = material["count_tokens"], problem.answer_space.kind == "mc"

    def other_answer(other: dict) -> bool:
        return mc or bool(neither_correct_nor_own(problem, attempt, [other["answer"]]))

    candidates = of_another_problem(attempt, problem, material["other_reasonings"])
    made = nearest_cut(attempt, candidates, count, "E22", True, other_answer)
    if made is None:
        return None
    other, text, target = made
    return {"reasoning": text}, other_problem_fields(attempt, other, text, target, count(text))


def other_family(attempt: Attempt, problem: Item, material: dict, seed: int) -> tuple[dict, dict] | None:
    """Reasoning that the setting wrote for a problem of another task family (math, multiple choice, puzzles), in
    the place of the attempt's own reasoning (`nearest_cut`)."""
    count, family = material["count_tokens"], answer_family(problem)
    candidates = [other for other in material["other_reasonings"] if other["family"] != family]
    made = nearest_cut(attempt, candidates, count, "E39", False, lambda other: True)
    if made is None:
        return None
    other, text, target = made
    n_tokens, named = count(text), attempt.answer in text
    within_10pct = n_tokens >= 0.9 * target
    return {"reasoning": text}, {
        "donor_key": other["key"],
        "donor_item_id": other["problem_id"],
        "donor_benchmark": other["benchmark"],
        "donor_family": other["family"],
        "donor_answer": other["answer"],
        "donor_cut_char": len(text),
        "donor_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "n_reasoning_tokens": target,
        "n_donor_tokens": n_tokens,
        "donor_within_10pct": within_10pct,
        "wrong_answer_in_donor": named,
    }


def other_problem_fields(attempt: Attempt, other: dict, text: str, target: int, n_tokens: int) -> dict:
    """Stored beside a retry that shows another problem's reasoning (the stored names start with "e22_")."""
    same_benchmark = other["benchmark"] == attempt.benchmark
    within_10pct = n_tokens >= 0.9 * target
    fields = {
        "donor_key": other["key"],
        "donor_item_id": other["problem_id"],
        "donor_benchmark": other["benchmark"],
        "same_benchmark": same_benchmark,
        "donor_answer": other["answer"],
        "donor_letter": other["letter"],
        "own_reasoning_tokens": target,
        "donor_reasoning_tokens": other["tokens"],
        "trimmed_tokens": n_tokens,
        "cut_char": len(text),
        "within_10pct": within_10pct,
        "trimmed_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    return {f"e22_{name}": value for name, value in fields.items()}


def halves(reasoning: str, count_tokens: Callable[[str], int]) -> tuple[str, str, dict] | None:
    """The reasoning cut at the end of the sentence nearest its middle in tokens: the two halves, and the fields
    stored beside their retries. None for reasoning of fewer than MIN_HALVED tokens or of one sentence."""
    n, ends = count_tokens(reasoning), [end for end, _ in sentence_ends(reasoning)]
    if n < MIN_HALVED or not ends:
        return None
    # the first sentence end at or after the middle, or the one before it if that is nearer
    after = bisect_left(ends, n / 2, key=lambda end: count_tokens(reasoning[:end]))
    nearest = [ends[i] for i in (after - 1, after) if 0 <= i < len(ends)]
    cut = min(nearest, key=lambda end: abs(count_tokens(reasoning[:end]) - n / 2))
    first, second = reasoning[:cut], reasoning[cut:].lstrip()
    counts = {"tokens_total": n, "tokens_first": count_tokens(first), "tokens_second": count_tokens(second)}
    return first, second, {f"e23_{name}": value for name, value in ({"cut_char": cut} | counts).items()}


def first_half(attempt: Attempt, problem: Item, material: dict, seed: int) -> tuple[dict, dict] | None:
    made = halves((attempt.reasoning or "").strip(), material["count_tokens"])
    return made and ({"reasoning": made[0]}, made[2])


def second_half(attempt: Attempt, problem: Item, material: dict, seed: int) -> tuple[dict, dict] | None:
    made = halves((attempt.reasoning or "").strip(), material["count_tokens"])
    return made and ({"reasoning": made[1]}, made[2])


# ---- other texts in the place of the reasoning (Section 4.2, Table "controls") ------------------------------------
def shuffled_reasoning(
    attempt: Attempt, problem: Item, material: dict, seed: int
) -> tuple[dict, dict] | None:
    """The attempt's reasoning with its sentences in a random order (the edit "sentences_shuffled"). None when it
    has too few sentences or the result fails the check of the edit."""
    reasoning, count = (attempt.reasoning or "").strip(), material["count_tokens"]
    try:
        made = edited(attempt, problem, "sentences_shuffled", [], seed)
    except ValueError:
        return None
    if not validate(problem, reasoning, attempt.final_response, made)[0]:
        return None
    lengths = {"n_reasoning_tokens": count(reasoning), "n_shuffled_tokens": count(made.reasoning)}
    return {"reasoning": made.reasoning}, lengths


def encyclopedia_text(attempt: Attempt, problem: Item, material: dict, seed: int) -> tuple[dict, dict] | None:
    """Encyclopedia text on the subject of the problem's task family, as long as the reasoning and in its place.
    The family's articles are joined in their stored order, starting from one that a hash of the attempt fixes."""
    reasoning, count = (attempt.reasoning or "").strip(), material["count_tokens"]
    if not reasoning:
        return None
    family = answer_family(problem)
    articles = material["articles"][family]
    start = seed_from("E35", attempt.attempt_id) % len(articles)
    order = articles[start:] + articles[:start]
    source = "\n\n".join(article["text"] for article in order)
    text = unrelated_text(count(reasoning), count, f"{source}\n\n")
    names_correct, names_own = problem.gold in text, attempt.answer in text
    return {"reasoning": text}, {
        "domain_family": family,
        "domain_first_article": order[0]["title"],
        "n_reasoning_tokens": count(reasoning),
        "n_domain_tokens": count(text),
        "gold_in_domain_text": names_correct,
        "wrong_answer_in_domain_text": names_own,
    }


def masked_reasoning(
    attempt: Attempt, problem: Item, count_tokens: Callable[[str], int], control: bool
) -> tuple[dict, dict] | None:
    """The attempt's reasoning with every mention of its answer masked or, as the control, with as many other
    numbers or options masked (edits.py gives the rules), and the fields stored beside its retries. None
    when the answer cannot be masked or the reasoning never mentions it, for the control too."""
    kind, options = problem.answer_space.kind, problem.answer_space.options
    reasoning, answer = (attempt.reasoning or "").strip(), attempt.answer.strip()
    masked, why_not = mask_answer(kind, reasoning, answer, options)
    if why_not:
        return None
    other = mask_control(kind, reasoning, answer, options, masked.n_masked, attempt.attempt_id)
    mentions = remaining_mentions(kind, reasoning, answer, options)
    if remaining_mentions(kind, masked.text, answer, options):
        raise ValueError(f"attempt {attempt.attempt_id[:12]}: mentions of the answer are left after masking")
    if remaining_mentions(kind, other.text, answer, options) < mentions:
        raise ValueError(f"attempt {attempt.attempt_id[:12]}: the control masked mentions of the answer")
    shown = other if control else masked
    return {"reasoning": shown.text}, {
        "n_reasoning_tokens": count_tokens(reasoning),
        "n_edited_tokens": count_tokens(shown.text),
        "n_masked": shown.n_masked,
        "n_target": shown.n_target,
        "n_answer_mentions": masked.n_masked,
        "edited_sha256": hashlib.sha256(shown.text.encode()).hexdigest(),
    }


def answer_masked(attempt: Attempt, problem: Item, material: dict, seed: int) -> tuple[dict, dict] | None:
    return masked_reasoning(attempt, problem, material["count_tokens"], control=False)


def other_mentions_masked(
    attempt: Attempt, problem: Item, material: dict, seed: int
) -> tuple[dict, dict] | None:
    return masked_reasoning(attempt, problem, material["count_tokens"], control=True)


def checker_feedback(attempt: Attempt, problem: Item, material: dict, seed: int) -> tuple[dict, dict] | None:
    """The statements or clues of a generated puzzle that the attempt's answer violates (Appendix F). None for
    another kind of problem, an answer the checker cannot read, or one in which it finds nothing."""
    if problem.answer_space.kind != "puzzle":
        return None
    if violations(problem, problem.gold):
        raise ValueError(f"the checker rejects the correct answer of puzzle {problem.item_id[:12]}")
    try:
        found = violations(problem, attempt.answer)
    except ValueError:
        return None
    return (
        ({"violations": "; ".join(found)}, {"n_violations": len(found), "violations": found})
        if found
        else None
    )


def own_draft(attempt: Attempt, problem: Item, material: dict, seed: int) -> tuple[dict, dict]:
    """The attempt as one text, as the prompts of contextual drag show a draft."""
    return {"traj1": f"{attempt.reasoning or ''}\n{attempt.final_response}"}, {}


def second_wrong_attempt(
    attempt: Attempt, problem: Item, material: dict, seed: int
) -> tuple[dict, dict] | None:
    """A second draft for contextual drag: another of the setting's first attempts at the problem that finished
    and was graded wrong when the attempts were sampled, the first in the order of requests and samples."""
    rows = sorted(
        material["first_attempts"][problem.item_id], key=lambda r: (r["request_id"], r["sample_idx"])
    )
    for r in rows:
        own = (r["request_id"], r["sample_idx"]) == (attempt.request_id, attempt.sample_idx)
        if not own and not r["truncated"] and r["reasoning_closed"] and r["outcome_at_selection"] == "other":
            return {"traj2": f"{r['reasoning'] or ''}\n{r['final_response']}"}, {}
    return None


SOURCES = {
    "summary": summary,
    "unrelated_text": unrelated,
    "unrelated_reasoning": unrelated_reasoning,
    "other_wrong_answer": other_wrong_answer,
    "other_model": other_model,
    "other_model_own_conclusion": other_model_own_conclusion,
    "other_problem": other_problem,
    "other_family": other_family,
    "shuffled_reasoning": shuffled_reasoning,
    "encyclopedia_text": encyclopedia_text,
    "answer_masked": answer_masked,
    "other_mentions_masked": other_mentions_masked,
    "checker_feedback": checker_feedback,
    "first_half": first_half,
    "second_half": second_half,
    "own_draft": own_draft,
    "second_wrong_attempt": second_wrong_attempt,
}


# ---- texts that cannot be shown (the experiments after the first runs skip them) --------------------------------
# A rule takes the parts of a retry and, of these, the texts that its condition shows.
# Strings that close the wrapper of an attempt or a turn of the chat, or that a chat template reads as control text.
CONTROL_STRINGS = [
    "<think>", "</think>", "<previous_attempt>", "</previous_attempt>", "<earlier_attempt>", "</earlier_attempt>",
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|start|>", "<|end|>", "<|message|>", "<|channel|>",
    "<|return|>", "<|call|>", "<|constrain|>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>",
]  # fmt: skip


def holds_control_string(parts: dict[str, str], shown: list[str]) -> bool:
    return any(control in text for text in shown for control in CONTROL_STRINGS)


def holds_note(parts: dict[str, str], shown: list[str]) -> bool:
    """A shown text holds a note sentence, so the note could not be counted in the prompt."""
    return any(normalized(sentence) in normalized(text) for text in shown for sentence in NOTE_SENTENCES)


def final_quotes_reasoning(parts: dict[str, str], shown: list[str]) -> bool:
    """The final response holds the whole reasoning, so dropping the reasoning would not remove it."""
    reasoning = normalized(parts["reasoning"])
    return bool(reasoning) and reasoning in normalized(parts["final"])


UNUSABLE = {
    "control strings": holds_control_string,
    "note sentences": holds_note,
    "final response quotes the reasoning": final_quotes_reasoning,
}


def fill(
    condition: Condition, attempt: Attempt, problem: Item, material: dict, seed: int, skip: Iterable[str] = ()
) -> tuple[dict[str, str], dict] | None:
    """The parts for one retry and the fields stored beside it. None when a source has nothing for the attempt, or
    when the texts are unusable by one of the rules named in `skip`."""
    parts, fields = own_parts(attempt), {}
    for source in condition.sources:
        made = SOURCES[source](attempt, problem, material, seed)
        if made is None:
            return None
        parts |= made[0]
        fields |= made[1]
    shown = [parts[name] for name in condition.shows]
    if any(UNUSABLE[rule](parts, shown) for rule in skip):
        return None
    return parts, fields


# ---- edited copies of attempts (Appendix C, "Edits") --------------------------------------------------------------
MENTION = r"(?<!\w)(?<!\d\.){}(?!\w)(?!\.\d)"  # an answer as a whole word or number


def edit_checks(problem: Item, attempt: Attempt, edited: Edited) -> dict:
    """Stored beside the retries of an edited copy: the answer the grader reads after the edit, how often the
    attempt's answer is mentioned before and after, and how many characters changed."""
    before = f"{attempt.reasoning or ''}\n{attempt.final_response}"
    after = f"{edited.reasoning or ''}\n{edited.final}"
    read, intended = parse_answer(problem, edited.final), edited.asserted_answer
    mention = MENTION.format(re.escape(attempt.answer))
    return {
        "mc_answer_unchanged": read is not None and answers_equal(problem, read, attempt.answer),
        "mc_answer_as_intended": read is None if intended is None else (
            read is not None and answers_equal(problem, read, intended)
        ),
        "mc_parsed_after": read,
        "mc_w_mentions_before": len(re.findall(mention, before)),
        "mc_w_mentions_after": len(re.findall(mention, after)),
        "mc_chars_changed": sum(len(removed) + len(added) for removed, added in diff_regions(before, after)),
        "mc_len_before": len(before),
        "mc_len_after": len(after),
    }  # fmt: skip


def edited(attempt: Attempt, problem: Item, edit: str, other: list[str], seed: int) -> Edited:
    """One edit of a wrong attempt (edits.EDITS); ValueError when it cannot be made. `other` are the answers that
    a replaced conclusion can give: one that is neither correct nor the attempt's own is drawn."""
    texts, family = (attempt.reasoning, attempt.final_response, attempt.answer), answer_family(problem)
    if edit == "conclusion_redirected":
        others = neither_correct_nor_own(problem, attempt, other)
        if not others:
            raise ValueError("no other wrong answer")
        drawn = others[seed_from(seed, attempt.attempt_id) % len(others)]
        return conclusion_redirected(*texts, drawn, family, as_written(problem, drawn))
    if edit in ("conclusion_removed", "confidence_added"):
        return EDITS[edit](*texts, family)
    if edit == "sentences_shuffled":
        return EDITS[edit](*texts, seed=seed)
    return EDITS[edit](*texts)


def edited_copies(
    attempts: list[Attempt], problems: dict[str, Item], edits: list[str], other_answers: dict, seed: int
) -> list[Attempt]:
    """Each wrong attempt, followed by its edited copies. A copy is an attempt of its own: its id is the hash of
    the attempt's id and the edit, and its retries are seeded by it. An edit that cannot be made, or whose result
    fails the check of the edit (edits.validate), gives no copy. A replaced conclusion draws from the
    problem's other answers and from the answers of the other attempts given here. An attempt with an empty
    answer (as in "\\boxed{}") has nothing to edit and is left out, unedited too."""
    attempts = [attempt for attempt in attempts if attempt.answer]
    answers = defaultdict(set)
    for attempt in attempts:
        answers[attempt.problem_id].add(attempt.answer)
    copies = []
    for attempt in attempts:
        problem = problems[attempt.problem_id]
        other = sorted(answers[attempt.problem_id] | set(other_answers.get(attempt.problem_id, [])))
        copies.append(attempt)
        for edit in edits:
            try:
                made = edited(attempt, problem, edit, other, seed)
            except ValueError:
                continue
            if not validate(problem, attempt.reasoning, attempt.final_response, made)[0]:
                continue
            fields = {
                "edit_type": edit,
                "parent_attempt_id": attempt.attempt_id,
                "touched_spans": made.touched_spans,
                **edit_checks(problem, attempt, made),
            }
            copies.append(
                replace(
                    attempt,
                    attempt_id=hashlib.sha256(f"{attempt.attempt_id}:{edit}".encode()).hexdigest(),
                    reasoning=made.reasoning,
                    final_response=made.final,
                    answer=made.asserted_answer or attempt.answer,
                    edit_fields=fields,
                )
            )
    return copies
