"""What a retry prompt leaves correct when some attempts judged incorrect are in fact correct (paper Eq. 2,
Section 4.4, Appendix E), and the two-retry rules of Appendix E.

A retry prompt X fixes a share fix_X of the wrong attempts (with a true note) and breaks a share break_X of the
correct ones (with a false note). If a share q of the attempts judged incorrect is correct, one retry leaves
A_X(q) = (1 - q) fix_X + q (1 - break_X) of them correct. The functions take numbers or arrays of bootstrap values
alike, so differences and break-even shares get intervals from rates drawn over one universe (rates.draws).
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

KEYS = ["setting", "problem_id", "attempt_id"]


def accuracy(fix, brk, q):
    """Eq. 2: the share of attempts judged incorrect that is correct after one retry."""
    return (1 - q) * fix + q * (1 - brk)


def break_even(fix_x, brk_x, fix_y, brk_y):
    """The share q at which X and Y leave as many attempts correct; the one that fixes more leads below it."""
    gain = fix_x - fix_y
    return gain / (gain + brk_x - brk_y)


def two_retries(retries: pd.DataFrame, condition: str) -> pd.DataFrame:
    """Per wrong attempt with two retries of `condition`, the fixes and output tokens of three rules: one retry; a
    second retry only when the first gives the attempt's wrong answer again (no verifier needed); a second retry
    only when the first is wrong (a verifier that knows the answer). Each is averaged over both orders of the two
    stored retries."""
    wrong = ~retries.attempt_correct & (retries.attempt_correct == retries.attempt_correct_at_selection)
    shown = retries[wrong & (retries.condition_shown == condition)].sort_values("sample_idx")
    counts = shown.groupby(KEYS).size()
    if (counts != 2).any():
        raise ValueError(f"attempt {counts.index[counts != 2][0]} has {counts[counts != 2].iloc[0]} retries")
    first = shown.groupby(KEYS).nth(0).set_index(KEYS)
    second = shown.groupby(KEYS).nth(1).set_index(KEYS)
    y0, y1 = first.retry_correct.astype(float), second.retry_correct.astype(float)
    t0, t1 = first.n_output_tokens.astype(float), second.n_output_tokens.astype(float)
    rep0, rep1 = first.outcome.eq("w"), second.outcome.eq("w")
    return pd.DataFrame({
        "one": (y0 + y1) / 2,
        "one_tokens": (t0 + t1) / 2,
        "after_repeat": (y1.where(rep0, y0) + y0.where(rep1, y1)) / 2,
        "after_repeat_tokens": (t0 + t1 * rep0 + t1 + t0 * rep1) / 2,
        "after_wrong": np.maximum(y0, y1),
        "after_wrong_tokens": (t0 + t1 * (1 - y0) + t1 + t0 * (1 - y1)) / 2,
        "weight": first.attempt_weight,
    })  # fmt: skip


def vote_rejects(first: pd.DataFrame, across_settings: bool) -> pd.Series:
    """A vote verifier (Appendix F) on eligible first attempts: an attempt is rejected unless its answer is the single
    most frequent answer among the votes (a tie, or no vote for it, rejects). The votes are the setting's other first
    attempts at the problem, or all first attempts of the other settings there. `first` has setting, problem_id,
    attempt_id and key (one key for every correct answer); the result is indexed by attempt id."""
    rejected = {}
    for _, problem in first.groupby("problem_id"):
        total = Counter(problem.key)
        for _, mine in problem.groupby("setting"):
            own = Counter(mine.key)
            for attempt in mine.itertuples():
                votes = total - own if across_settings else own - Counter([attempt.key])
                rivals = max((n for k, n in votes.items() if k != attempt.key), default=0)
                rejected[attempt.attempt_id] = votes[attempt.key] <= rivals
    return pd.Series(rejected)


def fixed_by_round(chains: pd.DataFrame, rounds: int) -> pd.DataFrame:
    """Per chain of retries that stops at the first fix (columns y1, y2, ...: the retry of that round is correct,
    NaN where none ran): whether one of its first k retries fixed the attempt. A chain whose next retry is missing
    while it is still unsolved is undefined (NaN) from that round on."""
    solved = pd.Series(0.0, index=chains.index)
    fixed = {}
    for k in range(1, rounds + 1):
        solved = solved.where(solved.ne(0), chains[f"y{k}"])
        fixed[f"fixed_{k}"] = solved
    return pd.DataFrame(fixed)
