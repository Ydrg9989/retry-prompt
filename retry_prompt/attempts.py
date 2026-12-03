"""First attempts and the attempts sampled from them for retries (paper Section 3, Appendix A.5).

Each setting answers each problem eight times. From a problem's first attempts one wrong and one correct attempt are
drawn, and a study set is sampled from these over five difficulty levels. The random draws, their order and the hashed
strings below decide which attempts were retried, so they are frozen: a change here changes every later seed.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from pathlib import Path

from retry_prompt.grading import current_verdict
from retry_prompt.store import iter_records

MAX_TRUNCATED = 0.25  # a problem is left out for a setting when more of its first attempts were cut off
LEVEL_EDGES = [0.125, 0.375, 0.625, 0.875]
LEVEL_SHARES = {1: 0.10, 2: 0.25, 3: 0.30, 4: 0.25, 5: 0.10}  # of the sampled attempts, per correctness


@dataclass(frozen=True)
class Attempt:
    attempt_id: str
    problem_id: str
    benchmark: str
    setting: str
    request_id: str  # of the first-attempt request it is a sample of
    sample_idx: int
    reasoning: str | None  # None without thinking
    final_response: str
    answer: str
    correct_at_selection: bool  # the grade by which it was sampled
    correct: bool  # the revised grader's; an attempt whose grade changed gets no retries
    p_hat_cf: float  # share of the problem's other first attempts that are correct
    level: int  # difficulty level, 1 (hardest) to 5
    selection_weight: float = 1.0  # attempts of its level and correctness available per attempt sampled
    # for an edited copy of a sampled attempt: the fields stored beside its retries (shown_text.edited_copies)
    edit_fields: dict = field(default_factory=dict)


def attempt_id(setting: str, request_id: str, sample_idx: int) -> str:
    return hashlib.sha256(f"{setting}:{request_id}:{sample_idx}".encode()).hexdigest()


def seed_from(*parts) -> int:
    """A number from the hash of the parts, joined by colons: the seed of a request, or a draw among candidates."""
    return int(hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def level_of(p_hat: float) -> int:
    return sum(p_hat > edge for edge in LEVEL_EDGES) + 1


def read_first_attempts(directory: Path, setting_hash: str, problem_ids: set[str]) -> dict[str, list[dict]]:
    """Per problem, the stored first attempts of one setting with their grades. A directory can also hold first
    attempts under an earlier specification of the setting; only those of `setting_hash` are read."""
    grades = {(g["request_id"], g["sample_idx"]): g for g in iter_records(directory / "verdicts")}
    first = defaultdict(list)
    for record in iter_records(directory):
        if record["item_id"] not in problem_ids or record["modespec_hash"] != setting_hash:
            continue
        key = (record["request_id"], record["sample_idx"])
        if key not in grades:
            raise ValueError(f"first attempt {key} in {directory} has no grade")
        grade, revised = grades[key], current_verdict(record, grades[key])
        first[record["item_id"]].append({
            "request_id": record["request_id"],
            "sample_idx": record["sample_idx"],
            "benchmark": record["benchmark"],
            "truncated": bool(record["truncated"]),
            "reasoning_closed": record["reasoning_closed"],
            "reasoning": record["reasoning_text"],
            "final_response": record["final_text"],
            "answer": grade["parsed_answer"],
            "outcome_at_selection": grade["category"],
            "correct_at_selection": bool(grade["correct"]),
            "correct": bool(revised["correct"]),
            "revised_answer": revised["parsed_answer"],
            "revised_outcome": revised["category"],
            "n_output_tokens": record["n_output_tokens"],
        })  # fmt: skip
    if not first:
        raise ValueError(f"no first attempts of specification {setting_hash[:12]} in {directory}")
    return first


def sample(first: dict[str, list[dict]], setting: str, seed: int) -> list[Attempt]:
    """One wrong and one correct attempt per problem, drawn among its eligible first attempts: finished, and with an
    answer the grader can read."""
    sampled = []
    for problem_id, rows in sorted(first.items()):
        rows = sorted(rows, key=lambda r: (r["request_id"], r["sample_idx"]))
        if sum(r["truncated"] for r in rows) / len(rows) > MAX_TRUNCATED:
            continue
        eligible = [
            r
            for r in rows
            if not r["truncated"] and r["reasoning_closed"] and r["outcome_at_selection"] in ("gold", "other")
        ]
        # one generator per problem; the wrong attempt is drawn first
        rng = random.Random(f"{seed}:{setting}:{problem_id}")
        for correct in (False, True):
            pool = [r for r in eligible if r["correct_at_selection"] == correct]
            if not pool:
                continue
            drawn = rng.choice(pool)
            others = [r for r in rows if r is not drawn]
            p_hat = sum(r["correct_at_selection"] for r in others) / len(others)
            sampled.append(
                Attempt(
                    attempt_id=attempt_id(setting, drawn["request_id"], drawn["sample_idx"]),
                    problem_id=problem_id,
                    benchmark=drawn["benchmark"],
                    setting=setting,
                    request_id=drawn["request_id"],
                    sample_idx=drawn["sample_idx"],
                    reasoning=drawn["reasoning"],
                    final_response=drawn["final_response"],
                    answer=drawn["answer"],
                    correct_at_selection=correct,
                    correct=drawn["correct"],
                    p_hat_cf=p_hat,
                    level=level_of(p_hat),
                )
            )
    return sampled


def quotas(available: dict[int, int], total: int) -> dict[int, int]:
    """How many attempts each level gives to a sample of `total`: its share (LEVEL_SHARES); a level with fewer
    attempts gives all it has, and the rest is shared among the other levels in proportion to their shares."""
    quota = dict.fromkeys(available, 0)
    left, open_levels = min(total, sum(available.values())), {b for b, n in available.items() if n > 0}
    while left > 0 and open_levels:
        share = sum(LEVEL_SHARES[b] for b in open_levels)
        grant = {b: max(1, int(left * LEVEL_SHARES[b] / share)) for b in open_levels}
        for b in sorted(open_levels, key=lambda b: -LEVEL_SHARES[b]):
            given = min(grant[b], available[b] - quota[b], left)
            quota[b] += given
            left -= given
        open_levels = {b for b in open_levels if quota[b] < available[b]}
    return quota


def interleave(groups: list[list]) -> list:
    """One of each group in turn, so that every prefix of the result is balanced across the groups."""
    missing = object()
    return [x for turn in zip_longest(*groups, fillvalue=missing) for x in turn if x is not missing]


def stratify(attempts: list[Attempt], wrong: int, correct: int, seed: int) -> list[Attempt]:
    """The study set: at most `wrong` wrong and `correct` correct attempts, spread over the five levels by `quotas`
    and over the benchmarks within a level, in selection order (levels in turn, wrong and correct in turn). Each
    attempt gets its selection weight: the attempts of its level and correctness, per attempt taken."""

    def order(x: Attempt) -> str:
        return hashlib.sha256(f"{seed}:stratify:{x.attempt_id}".encode()).hexdigest()

    by_correctness = []
    for is_correct, total in ((False, wrong), (True, correct)):
        by_level = defaultdict(list)
        for x in attempts:
            if x.correct_at_selection == is_correct:
                by_level[x.level].append(x)
        quota = quotas({level: len(by_level[level]) for level in LEVEL_SHARES}, total)
        taken_by_level = []
        for level in sorted(LEVEL_SHARES):
            by_benchmark = defaultdict(list)
            for x in sorted(by_level[level], key=order):
                by_benchmark[x.benchmark].append(x)
            taken = interleave([by_benchmark[b] for b in sorted(by_benchmark)])[: quota[level]]
            taken_by_level.append(
                [replace(x, selection_weight=len(by_level[level]) / len(taken)) for x in taken]
            )
        by_correctness.append(interleave(taken_by_level))
    return interleave(by_correctness)


def chosen(attempts: list[Attempt], which: str, first: int | None) -> list[Attempt]:
    """The sampled attempts that an experiment retries: all, the wrong or the correct ones; of these the first so
    many in selection order, if a number is given; without the attempts whose grade the revised grader changed."""
    kept = {"all": (False, True), "wrong": (False,), "correct": (True,)}[which]
    listed = [a for a in attempts if a.correct_at_selection in kept][:first]
    return [a for a in listed if a.correct == a.correct_at_selection]
