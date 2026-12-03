"""Fix, repeat and break rates and the differences between conditions (paper Section 3, Eq. 1).

A rate averages each attempt's retries under a condition, then the attempts, with one of three weightings: attempt
weights, every attempt once, or every setting once (the mean of the settings' attempt-weighted estimates, Appendix
B). A difference between two conditions is taken attempt by attempt, on the attempts that have both. Every interval
comes from one bootstrap that resamples problems, so that all attempts at a problem, across settings, stay together:
2,000 resamples with seed 0, percentile intervals, and a two-sided p-value of twice the smaller tail.

Attempts whose correctness the revised grader changed after they were sampled leave every rate (Appendix, Table
"study set")."""

from __future__ import annotations

import numpy as np
import pandas as pd

RATES = {  # rate -> (defined on correct attempts, the value of one retry)
    "fix": (False, lambda r: r.retry_correct),
    "repeat": (False, lambda r: r.outcome == "w"),  # the retry gives the attempt's wrong answer again
    "break": (True, lambda r: ~r.retry_correct),
    # the two ways a correct attempt breaks (Section 4.3)
    "no answer": (True, lambda r: r.outcome == "none"),
    "another answer": (True, lambda r: r.outcome == "other"),
}
# what a stored retry's continuation or rerun changes (with_replacements)
OUTCOME = [
    "retry_correct",
    "outcome",
    "answer",
    "truncated",
    "reasoning_closed",
    "finish_reason",
    "n_output_tokens",
]
MARGINS = {"fix": 0.05, "break": 0.02}  # Section 3: equivalence within ±5 points for fixes, ±2 for breaks
RESAMPLES, SEED = 2000, 0
WEIGHTINGS = ("attempt weights", "every attempt once", "every setting once")


def per_attempt(retries: pd.DataFrame, rate: str, condition: str) -> pd.DataFrame:
    """One row per attempt shown `condition`: the mean value of its retries, and its attempt weight."""
    on_correct, value = RATES[rate]
    shown = retries.condition_shown == condition
    attempts = retries.attempt_correct == on_correct
    kept = retries.attempt_correct == retries.attempt_correct_at_selection
    r = retries[shown & attempts & kept]
    return (
        r.assign(value=value(r).astype(float))
        .groupby(["setting", "problem_id", "attempt_id"])
        .agg(value=("value", "mean"), weight=("attempt_weight", "first"))
    )


def estimate(
    retries: pd.DataFrame,
    rate: str,
    condition: str,
    minus: str | None = None,
    weighting: str = "attempt weights",
) -> dict:
    """The rate under `condition`, or, with `minus`, its difference from the rate under `minus` on the same attempts."""
    if weighting not in WEIGHTINGS:
        raise ValueError(f"unknown weighting {weighting!r}")
    per = compared(retries, rate, condition, minus)
    weights = np.ones(len(per)) if weighting == "every attempt once" else per.weight.to_numpy()
    settings = per.index.get_level_values("setting") if weighting == "every setting once" else None
    return bootstrap(per.value.to_numpy(), per.index.get_level_values("problem_id"), weights, settings)


def compared(retries: pd.DataFrame, rate: str, condition: str, minus: str | None = None) -> pd.DataFrame:
    """One row per attempt: the rate under `condition`, or with `minus` its difference from the rate under `minus`
    on the attempts that have both, and the attempt weight."""
    per = per_attempt(retries, rate, condition)
    if minus is None:
        return per
    per = per.join(per_attempt(retries, rate, minus).value.rename("minus"), how="inner")
    return per.assign(value=per.value - per.minus)


def bootstrap(values: np.ndarray, problems, weights: np.ndarray, groups=None) -> dict:
    """The weighted mean of `values`, or with `groups` the mean of the groups' weighted means, with the problem
    bootstrap of the module docstring."""
    point, boots = resample(values, problems, weights, groups)
    return {**interval(point, boots), "attempts": len(values), "problems": len(set(problems))}


def resample(values: np.ndarray, problems, weights: np.ndarray, groups=None, universe=None):
    """The (grouped) weighted mean of `bootstrap` and its value in every resample. Problems are drawn from
    `universe`, by default the problems in `problems`: quantities drawn over one universe share their draws, so
    their differences and ratios get joint intervals (Section 4.4). Every group is averaged within each resample,
    so a setting counts once in every resample too."""
    universe = pd.Index(sorted(set(problems))) if universe is None else universe
    codes = universe.get_indexer(problems)
    if (codes < 0).any():
        raise ValueError(f"problem {np.asarray(problems)[codes < 0][0]!r} is not in the universe")
    draws = np.random.default_rng(SEED).integers(0, len(universe), size=(RESAMPLES, len(universe)))
    groups = np.zeros(len(values)) if groups is None else np.asarray(groups)
    points, boots = [], []
    for group in pd.unique(groups):
        part = groups == group
        sums = np.bincount(codes[part], weights=weights[part] * values[part], minlength=len(universe))
        totals = np.bincount(codes[part], weights=weights[part], minlength=len(universe))
        points.append(sums.sum() / totals.sum())
        boots.append(sums[draws].sum(axis=1) / totals[draws].sum(axis=1))
    return np.mean(points), np.mean(boots, axis=0)


def interval(point: float, boots: np.ndarray) -> dict:
    """Percentile intervals from the bootstrap values, and the two-sided p-value of the module docstring."""
    lo95, hi95, lo90, hi90 = np.percentile(boots, [2.5, 97.5, 5, 95])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"estimate": point, "lo95": lo95, "hi95": hi95, "lo90": lo90, "hi90": hi90,
            "p": max(min(p, 1.0), 1 / RESAMPLES)}  # fmt: skip


def draws(retries: pd.DataFrame, rate: str, condition: str, universe: pd.Index, minus: str | None = None,
          weights: pd.Series | None = None):  # fmt: skip
    """The rate under `condition`, or its difference from `minus`, and its value in every resample over `universe`;
    with attempt weights, or with `weights` (attempt id -> weight), which must cover every attempt."""
    per = compared(retries, rate, condition, minus)
    w = per.weight if weights is None else weights.reindex(per.index.get_level_values("attempt_id"))
    if w.isna().any():
        raise ValueError(f"no weight for attempt {per.index[np.isnan(w.to_numpy())][0]}")
    problems = per.index.get_level_values("problem_id")
    return resample(per.value.to_numpy(), problems, w.to_numpy(), universe=universe)


def capped(retries: pd.DataFrame, budget) -> pd.DataFrame:
    """The retries scored as if their output budget had been `budget` tokens, one number or one per retry (NaN
    leaves a retry as it is): a retry that wrote more tokens gives no answer (Section 4.1, Appendix E)."""
    cut = retries.n_output_tokens > budget
    correct = retries.retry_correct & ~cut
    return retries.assign(retry_correct=correct, outcome=retries.outcome.mask(cut, "none"))


def budget_of_full(retries: pd.DataFrame, condition: str, full: str) -> pd.Series:
    """Per retry of `condition`, the output budget of the same attempt's `full` request (NaN for the other retries).
    Prompt and output share the context window, so a request's budget is the smaller of its cap and the room its
    prompt leaves."""
    budget = (retries.max_model_len - retries.n_prompt_tokens).clip(upper=retries.max_tokens)
    full_budget = budget[retries.condition_shown == full].groupby(retries.attempt_id).min()
    return retries.attempt_id.map(full_budget).where(retries.condition_shown == condition)


def equal_budgets(retries: pd.DataFrame, condition: str, full: str) -> pd.DataFrame:
    """The retries, with those of `condition` scored as if their output budget had been that of the same attempt's
    `full` request (Section 4.1, "equal output budgets")."""
    return capped(retries, budget_of_full(retries, condition, full))


def with_replacements(retries: pd.DataFrame, source: str) -> pd.DataFrame:
    """The retries without those of the stored run `source`, each retry that one of them continues or runs again
    scored as that one (the forced close, Section 4.1; a larger context, Appendix B)."""
    key = ["source", "request_id", "sample_idx"]
    new = retries[retries.source == source]
    rest = retries[retries.source != source]
    targets = new[["replaces_source", "replaces_request_id", "replaces_sample_idx"]]
    targets = targets.astype({"replaces_sample_idx": int}).set_axis(key, axis="columns")
    at = pd.MultiIndex.from_frame(rest[key]).get_indexer(pd.MultiIndex.from_frame(targets))
    if (at < 0).any():
        raise ValueError(f"{source} replaces a retry that is not there: {tuple(targets[at < 0].iloc[0])}")
    out = rest.copy()
    for column in [c for c in OUTCOME if c in retries]:
        values = out[column].to_numpy(copy=True)
        values[at] = new[column].to_numpy()
        out[column] = values
    return out


def reweighted_to(retries: pd.DataFrame, population: pd.DataFrame) -> pd.DataFrame:
    """The retries, their attempts' weights scaled within each setting and difficulty level so that together they
    weigh as much as the attempts of `population` there (Appendix D, the false-note sample)."""
    cells = ["setting", "level"]

    def total(r: pd.DataFrame) -> pd.Series:
        return r.drop_duplicates("attempt_id").groupby(cells).attempt_weight.sum()

    factor = (total(population) / total(retries)).reindex(pd.MultiIndex.from_frame(retries[cells]))
    return retries.assign(attempt_weight=retries.attempt_weight * factor.to_numpy())


def holm(p: pd.Series) -> pd.Series:
    """Holm's step-down adjusted p-values."""
    ordered = p.sort_values(kind="stable")
    adjusted = (ordered * np.arange(len(p), 0, -1)).cummax().clip(upper=1.0)
    return adjusted.reindex(p.index)


def equivalent(result: dict, rate: str) -> bool:
    """Equivalent to no difference: the 90% interval lies within the margin (two one-sided tests at 5%)."""
    return -MARGINS[rate] < result["lo90"] and result["hi90"] < MARGINS[rate]
