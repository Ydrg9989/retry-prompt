"""The paper's numbers, figures and generated tables from the released tables in data/release, on CPU in seconds.

    python scripts/paper.py [--out results]

writes numbers.csv (one row per number: estimate, 95% and 90% intervals, p-value, attempts) and

    Figure 2   figures/fig_central.pdf          Table 4    tables/false_note.tex
    Figure 3   figures/fig_restatement.pdf      Table 5    tables/policy.tex
    Figure 4   figures/fig_note.pdf             Table 12   tables/registered_by_setting.tex
    Figure 5   figures/fig_what_pulls.pdf       Table 15   tables/adoption.tex
    Figure 8   figures/fig_frontier.pdf         Table 16   tables/false_note_by_setting.tex
                                                Table 18   tables/retry_rules.tex

The other tables with results are rows of numbers.csv, named by part: benchmarks.* (Tables 1 and 10), margins.* (2),
controls.* (3), experiments.* (6 and 7), study_set.* (11), weightings.* (13), checks.* (14), counting.* (17),
verifier.* (19), strata.* (20). s41.* and s42.* are numbers in the text of Sections 4.1 and 4.2.
tests/test_paper.py checks the numbers against the paper's (tests/paper_numbers.csv).

Rates and differences are in percent or percentage points, from retry_prompt.rates and retry_prompt.policy. The
stored names of runs (`source`) and conditions are explained in data/release/README.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.transforms
import numpy as np
import pandas as pd

from retry_prompt.policy import accuracy, break_even, fixed_by_round, two_retries, vote_rejects
from retry_prompt.rates import (
    bootstrap,
    budget_of_full,
    capped,
    compared,
    draws,
    equal_budgets,
    estimate,
    holm,
    interval,
    resample,
    reweighted_to,
    with_replacements,
)

DATA = Path(__file__).resolve().parents[1] / "data" / "release"
THINKING = ["qwen35_9b.think", "gemma4_26b.think", "gptoss_20b.high", "olmo3_7b_think.think"]
NONTHINKING = ["qwen35_9b.nothink", "gemma4_26b.nothink", "olmo3_7b_instruct.nothink"]
LARGER = ["qwen35_27b.think", "qwen35_27b.nothink", "gptoss_120b.high"]  # the scale check
WITH_REASONING = set(THINKING) | {"qwen35_27b.think", "gptoss_120b.high"}
SHORT = {
    "qwen35_9b.think": "qwen9",
    "gemma4_26b.think": "gemma",
    "gptoss_20b.high": "gptoss20",
    "olmo3_7b_think.think": "olmo",
}
FAMILIES = {"math": "math", "MC": "multiple choice", "puzzle": "puzzle"}
MAIN = {  # the five main comparisons (Section 3, Appendix A.7): rate, condition, minus
    "P1a": ("fix", "trace", "fresh"),
    "P1b": ("break", "trace", "fresh"),
    "P2": ("fix", "trace_verdict", "final_verdict"),
    "P3": ("break", "trace", "final"),
    "P4": ("fix", "trace_verdict", "verdict"),
}
WITH_FINAL = ("P2", "P3")  # need a final response apart from the reasoning
WITHOUT_NOTE = {
    "thinking": ["fresh", "answer", "final", "summary", "trace"],
    "nonthinking": ["fresh", "answer", "summary", "trace"],
}
# the attempt as an earlier assistant turn: reasoning kept minus dropped (Gemma-4 ran only with it dropped)
CHAT = ("fix", "pt_trace_note", "pt_final_note")
CHAT_SETTINGS = ["qwen35_9b.think", "gptoss_20b.high", "olmo3_7b_think.think"]


def part(retries: pd.DataFrame, sources, settings=THINKING, family: str | None = None) -> pd.DataFrame:
    """The retries of some stored runs, for some settings and, optionally, one task family."""
    sources = [sources] if isinstance(sources, str) else sources
    keep = retries.source.isin(sources) & retries.setting.isin(settings)
    if family is not None:
        keep &= retries.family == FAMILIES[family]
    return retries[keep]


def number(name: str, retries: pd.DataFrame, rate: str, condition: str, minus: str | None = None,
           weighting: str = "attempt weights") -> dict:  # fmt: skip
    """A rate, or with `minus` a difference of rates, in percent, with its intervals and p-value."""
    r = estimate(retries, rate, condition, minus, weighting)
    percent = {k: 100 * r[k] for k in ("estimate", "lo95", "hi95", "lo90", "hi90")}
    return {"name": name, **percent, "p": r["p"], "attempts": r["attempts"]}


def kept(name: str, retries: pd.DataFrame, condition: str) -> dict:
    """The share of retries of correct attempts that keep the correct answer: 100 minus the break rate."""
    b = number(name, retries, "break", condition)
    flipped = {"estimate": 100 - b["estimate"], "lo95": 100 - b["hi95"], "hi95": 100 - b["lo95"],
               "lo90": 100 - b["hi90"], "hi90": 100 - b["lo90"]}  # fmt: skip
    return {**b, **flipped}


def central(retries: pd.DataFrame) -> list[dict]:
    """Figure "central": the central comparison (P2) pasted, by setting, larger model and task family, and with
    the attempt kept in the chat history (Section 4.1)."""
    rows = [number("central.pooled", part(retries, "carry_core"), *MAIN["P2"])]
    rows += [number(f"central.{SHORT[s]}", part(retries, "carry_core", [s]), *MAIN["P2"]) for s in THINKING]
    six = part(retries, ["carry_core", "stageC/E25"], ["qwen35_27b.think"])  # four more retries per attempt
    rows.append(number("central.qwen27_six", six, *MAIN["P2"]))
    rows.append(number("central.gptoss120", part(retries, "carry_core", ["gptoss_120b.high"]), *MAIN["P2"]))
    rows += [number(f"central.{f}", part(retries, "carry_core", family=f), *MAIN["P2"]) for f in FAMILIES]
    rows.append(number("central.chat_pooled", part(retries, "stageC/E20", CHAT_SETTINGS), *CHAT))
    for s in CHAT_SETTINGS:
        rows.append(number(f"central.chat_{SHORT[s]}", part(retries, "stageC/E20", [s]), *CHAT))
    return rows


def restatement(retries: pd.DataFrame) -> list[dict]:
    """Figure "restatement": without the note, the share of correct attempts kept and of wrong attempts whose
    wrong answer is given again, by what the retry sees."""
    rows = []
    for pool, settings in (("thinking", THINKING), ("nonthinking", NONTHINKING)):
        core = part(retries, "carry_core", settings)
        for condition in WITHOUT_NOTE[pool]:
            rows.append(kept(f"restatement.kept.{pool}.{condition}", core, condition))
            rows.append(number(f"restatement.repeat.{pool}.{condition}", core, "repeat", condition))
    return rows


def note(retries: pd.DataFrame) -> list[dict]:
    """Figure "note": fix rates without and with the note for each content, and the note's effect (thinking)."""
    core = part(retries, "carry_core")
    rows = [number("note.fresh", core, "fix", "fresh")]
    for content in ("answer", "final", "trace"):
        rows.append(number(f"note.{content}", core, "fix", content))
        rows.append(number(f"note.{content}_verdict", core, "fix", f"{content}_verdict"))
        rows.append(number(f"note.effect.{content}", core, "fix", f"{content}_verdict", content))
    # the summary + note ran later, on the attempts that have a summary
    summary = part(retries, ["carry_core", "stageD/E33"])
    rows.append(number("note.summary", summary, "fix", "summary"))
    rows.append(number("note.summary_verdict", summary, "fix", "summary_verdict"))
    rows.append(number("note.effect.summary", summary, "fix", "summary_verdict", "summary"))
    return rows


def what_pulls(retries: pd.DataFrame) -> list[dict]:
    """Figure "what pulls": fix rates with the note when another passage takes the reasoning's place."""
    passages = {
        "none": ("carry_core", "final_verdict"),
        "unrelated": ("stageD/E32", "unrelated_trace_verdict"),
        "first_half": ("stageC/E23", "trace_first_half_note"),
        "second_half": ("stageC/E23", "trace_second_half_note"),
        "other_problem": ("stageC/E22", "other_item_trace_note"),
        "own_full": ("carry_core", "trace_verdict"),
        "fresh": ("carry_core", "fresh"),
    }
    return [number(f"what_pulls.{k}", part(retries, source), "fix", c) for k, (source, c) in passages.items()]


def by_setting(retries: pd.DataFrame) -> list[dict]:
    """Table "by setting": the five main comparisons pooled and by setting, task family and larger model. The
    tests use the pooled rows, Holm-corrected within each pool."""
    pools = {"thinking": THINKING, "nonthinking": NONTHINKING}
    scopes = [(f"pooled:{pool}", settings, None) for pool, settings in pools.items()]
    scopes += [(s, [s], None) for s in THINKING + NONTHINKING + LARGER]
    scopes += [(f"family.{pool}.{f}", settings, f) for pool, settings in pools.items() for f in FAMILIES]
    rows = []
    for scope, settings, family in scopes:
        core = part(retries, "carry_core", settings, family)
        labels = [k for k in MAIN if set(settings) <= WITH_REASONING or k not in WITH_FINAL]
        rows += [number(f"by_setting.{scope}.{k}", core, *MAIN[k]) for k in labels]
    for pool in pools:
        prefix = f"by_setting.pooled:{pool}."
        tested = pd.Series({r["name"]: r["p"] for r in rows if r["name"].startswith(prefix)})
        rows.append({"name": f"by_setting.pooled:{pool}.holm", "estimate": holm(tested).max()})
    return rows


def section_4_1(retries: pd.DataFrame) -> list[dict]:
    """The numbers of Section 4.1 that the figures and the table above do not hold."""
    core = part(retries, "carry_core")
    rows = [number(f"s41.repeat.{c}", core, "repeat", c) for c in ("answer_verdict", "final_verdict")]
    rows.append(number("s41.repeat.trace_verdict", core, "repeat", "trace_verdict"))
    for c in ("final_verdict", "trace_verdict"):
        for s in THINKING:
            rows.append(number(f"s41.fix.{c}.{SHORT[s]}", part(retries, "carry_core", [s]), "fix", c))
    budgets = equal_budgets(core, "final_verdict", full="trace_verdict")
    rows += [
        number("s41.final_minus_answer_note", core, "fix", "final_verdict", "answer_verdict"),
        number("s41.final_note_minus_fresh", core, "fix", "final_verdict", "fresh"),
        number("s41.p2_every_setting_once", core, *MAIN["P2"], weighting="every setting once"),
        number("s41.p2_equal_budgets", budgets, *MAIN["P2"]),
        number("s41.p4_nonthinking", part(retries, "carry_core", NONTHINKING), *MAIN["P4"]),
    ]
    # Appendix B: the retries that leave the shown answer, and how often they are right
    for condition in ("fresh", "final_verdict", "trace_verdict", "trace"):
        fix, repeat = (estimate(core, rate, condition)["estimate"] for rate in ("fix", "repeat"))
        rows.append({"name": f"s41.fix_given_leave.{condition}", "estimate": 100 * fix / (1 - repeat)})
    wrong = core[~core.attempt_correct & (core.attempt_correct == core.attempt_correct_at_selection)]
    weight = wrong.drop_duplicates("attempt_id").groupby("setting").attempt_weight.sum()
    olmo = 100 * weight["olmo3_7b_think.think"] / weight.sum()
    rows.append({"name": "s41.olmo_weight_share", "estimate": olmo})
    chat = part(retries, "stageC/E20")
    same = core[core.attempt_id.isin(chat[chat.condition_shown == "pt_trace_note"].attempt_id)]
    rows.append(number("s41.chat_pasted_same_attempts", same, *MAIN["P2"]))
    return rows + gemma_kept_no_answer(retries)


def gemma_kept_no_answer(retries: pd.DataFrame) -> list[dict]:
    """Gemma-4 with its reasoning kept in the chat history: the share of retries without an answer and of those
    that ran to the output cap, by condition and attempt (per retry, as in the text)."""
    e30 = part(retries, "stageD/E30", ["gemma4_26b.think"])
    by = [e30.condition_shown, e30.attempt_correct.map({True: "correct", False: "wrong"})]
    shares = {"no_answer": e30.outcome.eq("none").groupby(by).mean(), "cap": e30.truncated.groupby(by).mean()}
    return [{"name": f"s41.gemma_kept_{what}.{c}.{attempt}", "estimate": 100 * v}
            for what, share in shares.items() for (c, attempt), v in share.items()]  # fmt: skip


def section_4_2(retries: pd.DataFrame) -> list[dict]:
    """The numbers of Section 4.2 that come from rates (those that need the text of the attempts come later)."""
    e22 = part(retries, ["carry_core", "stageC/E22"])
    e23 = part(retries, ["carry_core", "stageC/E23"])
    e32 = part(retries, ["carry_core", "stageD/E32"])
    other, unrelated = ("fix", "other_item_trace_note"), ("fix", "unrelated_trace_verdict")
    rows = [number("s42.other_minus_own", e22, *other, "trace_verdict")]
    for w in ("every attempt once", "every setting once"):
        rows.append(number(f"s42.other_minus_own.{w}", e22, *other, "trace_verdict", w))
    budgets = equal_budgets(e32, "final_verdict", full="unrelated_trace_verdict")
    rows += [
        number("s42.first_half_minus_final", e23, "fix", "trace_first_half_note", "final_verdict"),
        number("s42.unrelated_minus_final", e32, *unrelated, "final_verdict"),
        number("s42.unrelated_minus_final.equal_budgets", budgets, *unrelated, "final_verdict"),
        number("s42.unrelated_minus_own", e32, *unrelated, "trace_verdict"),
    ]
    for s in THINKING:
        one = e32[e32.setting == s]
        rows.append(number(f"s42.unrelated_minus_own.{SHORT[s]}", one, *unrelated, "trace_verdict"))
    floor = part(retries, ["carry_core", "carry_floor"])  # unrelated text in place of the whole attempt
    rows.append(number("s42.unrelated_answer_minus_answer", floor, "fix", "floor_neutral_answer_verdict",
                       "answer_verdict"))  # fmt: skip
    return rows


def derived(table: pd.DataFrame) -> list[dict]:
    """Numbers the text derives from those above: ranges over settings, ratios and shares."""
    e = table.estimate
    rows = []
    for c in ("final_verdict", "trace_verdict"):  # "19-38%" and "2-26%"
        per = e[[f"s41.fix.{c}.{SHORT[s]}" for s in THINKING]]
        rows.append({"name": f"s41.fix_range.{c}.min", "estimate": per.min()})
        rows.append({"name": f"s41.fix_range.{c}.max", "estimate": per.max()})
    ratios = {
        "s41.repeat_ratio": ("s41.repeat.trace_verdict", "s41.repeat.final_verdict"),  # "doubles"
        "s41.note_effect_ratio": ("note.effect.trace", "note.effect.answer"),  # "half its effect"
        "s42.unrelated_share_of_drop": ("s42.unrelated_minus_final", "central.pooled"),  # "two fifths"
    }
    rows += [{"name": name, "estimate": e[a] / e[b]} for name, (a, b) in ratios.items()]
    share = 100 * e["s41.p2_equal_budgets"] / e["central.pooled"]  # "keeps 92% of its size"
    # "in each of the four settings": the lowest lower bound
    lowest = table.lo95[[f"s42.unrelated_minus_own.{SHORT[s]}" for s in THINKING]].min()
    rows += [
        {"name": "s41.p2_equal_budgets_share", "estimate": share},
        {"name": "s42.other_minus_own.max_abs", "estimate": e.filter(like="other_minus_own").abs().max()},
        {"name": "s42.unrelated_minus_own.min_lo95", "estimate": lowest},
    ]
    # Section 4.4: "no other condition exceeds 37.7%" at q = 1/4
    others = [f"policy.thinking.{name}.q=1/4" for name in POLICIES if name != "final_note"]
    rows.append({"name": "policy.thinking.runner_up.q=1/4", "estimate": e[others].max()})
    # Table "retry rules": one retry with the final response + note costs this share of a fresh retry's tokens when
    # a fresh retry is repeated after a wrong one
    tokens = 100 * e["retry_rules.final_note.one.tokens"] / e["retry_rules.fresh.after_wrong.tokens"]
    rows.append({"name": "retry_rules.final_note_tokens_share", "estimate": tokens})
    # Appendix B: the final response as an earlier assistant turn changes fixes and breaks "within 2 points" outside
    # Olmo-3-7B-Instruct
    turn = e.filter(regex=r"^placement\.(?!olmo3_7b_instruct)")
    rows.append({"name": "placement.largest_other", "estimate": turn.abs().max()})
    return rows + split(table) + margins(table)


def split(table: pd.DataFrame) -> list[dict]:
    """Appendix B, "where the 18.6 points go": a fix rate is (1 - repeat rate) x the share of the retries leaving the
    shown answer that are correct, so the points the full attempt + note loses against the final response + note
    split into more repeats and less accurate retries. The split depends on whose accuracy weighs the repeats: the
    final response + note's, the full attempt + note's, or the average of the two splits."""
    e = table.estimate
    rx, ry = e["s41.repeat.trace_verdict"] / 100, e["s41.repeat.final_verdict"] / 100
    px, py = e["s41.fix_given_leave.trace_verdict"], e["s41.fix_given_leave.final_verdict"]
    parts = {"final_note": ((rx - ry) * py, (1 - rx) * (py - px)),
             "full_note": ((rx - ry) * px, (1 - ry) * (py - px))}  # fmt: skip
    parts["average"] = tuple(np.add(parts["final_note"], parts["full_note"]) / 2)
    return [{"name": f"split.{weigh}.{part}", "estimate": v}
            for weigh, values in parts.items() for part, v in zip(("repeats", "accuracy"), values, strict=True)]  # fmt: skip


CLAIMS = {  # Table "margins": each claim of no difference and the difference it rests on
    "final_vs_answer": "s41.final_minus_answer_note",
    "full_vs_final_breaks": "by_setting.pooled:thinking.P3",
    "other_vs_own": "s42.other_minus_own",
    "note_only_breaks": "false_note.thinking.all.note_only.break",
}


def margins(table: pd.DataFrame) -> list[dict]:
    """Section 3, Table "margins": the smallest margin within which each claim's 90% interval lies, rounded up to a
    tenth of a point, and the paper's margins (±5 points for fixes, ±2 for breaks) as a share of the fresh retry's
    rates."""
    rows = []
    for claim, name in CLAIMS.items():
        widest = table.loc[name, ["lo90", "hi90"]].abs().max()
        rows.append({"name": f"margins.{claim}.smallest", "estimate": np.ceil(10 * widest) / 10})
    fresh_break = 100 - table.estimate["restatement.kept.thinking.fresh"]
    rows += [{"name": "margins.fix_share_of_fresh", "estimate": 5 / table.estimate["note.fresh"]},
             {"name": "margins.break_share_of_fresh", "estimate": 2 / fresh_break}]  # fmt: skip
    return rows


POLICIES = {  # Table "policy": the retry prompts that Section 4.4 compares
    "fresh": "fresh",
    "note_only": "verdict",
    "answer_note": "answer_verdict",
    "final_note": "final_verdict",
    "full_note": "trace_verdict",
    "summary_note": "summary_verdict",
}
NO_FINAL = ["fresh", "note_only", "answer_note", "full_note"]  # prompts without a separate final response
POOL_POLICIES = {"thinking": list(POLICIES), "nonthinking": NO_FINAL}
# q: the share of the rejected attempts that are in fact correct
SHARES = {"fixed": 0.0, "kept": 1.0, "q=1/4": 0.25, "q=1/2": 0.5}
BREAK_EVEN = {
    "thinking": [("final_note", "full_note"), ("final_note", "answer_note"), ("final_note", "fresh"),
                 ("final_note", "note_only"), ("answer_note", "fresh"), ("full_note", "fresh"),
                 ("final_note_same", "summary_note")],
    "nonthinking": [("answer_note", "fresh"), ("full_note", "fresh")],
}  # fmt: skip


def percent(name: str, result: dict) -> dict:
    return {"name": name, **{k: 100 * result[k] for k in ("estimate", "lo95", "hi95")}}


def policy_rates(retries: pd.DataFrame, settings: list[str], names: list[str]) -> dict:
    """Per retry prompt, (its fix rate on the wrong attempts, its break rate on the correct attempts of the
    false-note sample), each with its resamples over one universe of problems, so that accuracies, their
    differences and break-even shares get joint intervals. The fresh retry's breaks are counted on the same correct
    attempts; the summary + note ran on the attempts that have a summary, and final_note_same is the final
    response + note on those attempts."""
    core = part(retries, "carry_core", settings)
    in_rates = core[core.attempt_correct == core.attempt_correct_at_selection]
    universe = pd.Index(sorted(set(in_rates.problem_id)))
    false_note = part(retries, "carry_falsefb", settings)
    summary = part(retries, "stageD/E33", settings)
    wrong = {"summary_note": summary}
    correct = {"fresh": core[core.attempt_id.isin(false_note.attempt_id)], "summary_note": summary}
    cells = {}
    for name in names:
        fix = draws(wrong.get(name, core), "fix", POLICIES[name], universe)
        cells[name] = fix, draws(correct.get(name, false_note), "break", POLICIES[name], universe)
    if "summary_note" in names:
        on = summary.attempt_id
        fix = draws(core[core.attempt_id.isin(on)], "fix", "final_verdict", universe)
        cells["final_note_same"] = fix, draws(false_note[false_note.attempt_id.isin(on)], "break", "final_verdict",
                                              universe)  # fmt: skip
    return cells


def policy(retries: pd.DataFrame) -> list[dict]:
    """Table "policy" (Eq. 2 at four shares q), the differences of Section 4.4 and the break-even shares of
    Appendix E, for both pools."""
    rows = []
    for pool, settings in (("thinking", THINKING), ("nonthinking", NONTHINKING)):
        cells = policy_rates(retries, settings, POOL_POLICIES[pool])
        for name, ((fix, fixes), (brk, brks)) in cells.items():
            for label, q in SHARES.items():
                result = interval(accuracy(fix, brk, q), accuracy(fixes, brks, q))
                rows.append(percent(f"policy.{pool}.{name}.{label}", result))
        for x, y in BREAK_EVEN[pool]:
            (fx, fxs), (bx, bxs) = cells[x]
            (fy, fys), (by, bys) = cells[y]
            result = interval(break_even(fx, bx, fy, by), break_even(fxs, bxs, fys, bys))
            rows.append({"name": f"break_even.{pool}.{x}.{y}", **result})
    rows += policy_differences(policy_rates(retries, THINKING, POOL_POLICIES["thinking"]))
    return rows


def policy_differences(cells: dict) -> list[dict]:
    """A_X(q) - A_Y(q) of the final response + note against the other prompts, at q = 1/4 and 1/2 (thinking)."""
    rows = []
    others = [("final_note", y) for y in ("fresh", "note_only", "answer_note", "full_note", "summary_note")]
    for x, y in others + [("final_note_same", "summary_note")]:
        (fx, fxs), (bx, bxs) = cells[x]
        (fy, fys), (by, bys) = cells[y]
        for label, q in (("q=1/4", 0.25), ("q=1/2", 0.5)):
            point = accuracy(fx, bx, q) - accuracy(fy, by, q)
            result = interval(point, accuracy(fxs, bxs, q) - accuracy(fys, bys, q))
            rows.append(percent(f"policy.difference.{x}.{y}.{label}", result))
    return rows


def retry_rules(retries: pd.DataFrame) -> list[dict]:
    """Table "retry rules": fixes and output tokens (thousands) of one or two retries (thinking, Appendix E)."""
    rows = []
    for name, condition in (("fresh", "fresh"), ("final_note", "final_verdict")):
        rules = two_retries(part(retries, "carry_core"), condition)
        problems, weights = rules.index.get_level_values("problem_id"), rules.weight.to_numpy()
        for rule in ("one", "after_repeat", "after_wrong"):
            result = bootstrap(rules[rule].to_numpy(), problems, weights)
            rows.append({**percent(f"retry_rules.{name}.{rule}", result), "attempts": result["attempts"]})
            tokens = np.average(rules[f"{rule}_tokens"], weights=weights) / 1000
            rows.append({"name": f"retry_rules.{name}.{rule}.tokens", "estimate": tokens})
    return rows


def appendix_e(retries: pd.DataFrame) -> list[dict]:
    """Appendix E beyond the policy table: smaller output caps, the summary + note, and the breaks of the answer
    only + note against the final response + note under a false note."""
    core = part(retries, "carry_core")
    rows = [number(f"caps.{c}.{cap}", capped(core, cap), "break", c)
            for c in ("fresh", "trace") for cap in (4096, 8192, 16384)]  # fmt: skip
    false_note = part(retries, "carry_falsefb")
    breaks = number("appE.answer_minus_final_breaks", false_note, "break", "answer_verdict", "final_verdict")
    rows.append(breaks)
    e33 = part(retries, "stageD/E33")
    both = pd.concat([core, false_note, e33])
    for other in ("final_verdict", "trace_verdict", "answer_verdict"):
        rows.append(number(f"appE.summary_note_minus.{other}.fix", both, "fix", "summary_verdict", other))
        rows.append(number(f"appE.summary_note_minus.{other}.break", both, "break", "summary_verdict", other))
    on = both[both.attempt_id.isin(e33.attempt_id)]  # the attempts with a summary: 930 wrong, 778 correct
    rows += [number("appE.summary_note.fix", e33, "fix", "summary_verdict"),
             number("appE.summary_note.break", e33, "break", "summary_verdict"),
             number("appE.on_summary_attempts.final_note.fix", on, "fix", "final_verdict"),
             number("appE.on_summary_attempts.final_note.break", on, "break", "final_verdict"),
             number("appE.on_summary_attempts.final.fix", on, "fix", "final"),
             number("appE.on_summary_attempts.full.fix", on, "fix", "trace"),
             number("appE.summary_minus_full.thinking", core, "fix", "summary", "trace"),
             number("appE.summary_minus_full.nonthinking", part(retries, "carry_core", NONTHINKING), "fix",
                    "summary", "trace")]  # fmt: skip
    return rows


def frontier(retries: pd.DataFrame) -> list[dict]:
    """Figure "frontier": per setting, each retry prompt's fixes on wrong attempts and kept correct attempts of the
    false-note sample (the pooled points are the policy table's "fixed" and "kept")."""
    rows = []
    for s in THINKING:
        core, false_note = part(retries, "carry_core", [s]), part(retries, "carry_falsefb", [s])
        correct = {"fresh": core[core.attempt_id.isin(false_note.attempt_id)]}
        for name in NO_FINAL + ["final_note"]:
            condition, prefix = POLICIES[name], f"frontier.{SHORT[s]}.{name}"
            rows.append(number(f"{prefix}.fix", core, "fix", condition))
            rows.append(kept(f"{prefix}.kept", correct.get(name, false_note), condition))
    return rows


SEVEN = THINKING + NONTHINKING  # the settings of both pools, without the scale check
# the three stronger thinking settings, with fewer wrong attempts than the 400 aimed for
STRONGER = ["qwen35_9b.think", "gemma4_26b.think", "gptoss_20b.high"]
POOLS = {"thinking": THINKING, "nonthinking": NONTHINKING, "larger": LARGER, "both": SEVEN}


def wrong_attempts(retries: pd.DataFrame) -> pd.DataFrame:
    """The retries of wrong attempts that stay in every rate (the revised grader agrees with the selection)."""
    stays = retries.attempt_correct == retries.attempt_correct_at_selection
    return retries[~retries.attempt_correct & stays]


def excluded(first: pd.DataFrame) -> pd.Series:
    """Per setting and problem: whether the problem is left out, because more than a quarter of the setting's first
    attempts at it were cut off (Appendix A.5)."""
    return first.groupby(["setting", "problem_id"]).truncated.mean() > 0.25


def study_set(first: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Table "study set": per setting, the study problems left out, the accuracy of the first attempts, the
    eligible, selected and retried attempts, and those the revised grader reclassified. The planning column comes
    from the planning stage, which the release leaves out."""
    out = excluded(first)
    rows = []
    for s in SEVEN:
        study, a = first[first.setting == s], attempts[attempts.setting == s]
        kept = study[~study.problem_id.map(out[s])]
        # an attempt is eligible when it finished, closed its reasoning and gave a readable answer
        eligible = kept[~kept.truncated & kept.reasoning_closed & (kept.outcome_at_selection != "none")]
        family = study[study.sampled == "wrong"].family.value_counts()
        counts = {
            "excluded.study": out[s].sum(),
            "accuracy": study.correct.mean(),
            "eligible.wrong": eligible[~eligible.correct_at_selection].problem_id.nunique(),
            "eligible.correct": eligible[eligible.correct_at_selection].problem_id.nunique(),
            "selected.wrong": (study.sampled == "wrong").sum(),
            "selected.correct": (study.sampled == "correct").sum(),
            "retried.wrong": (~a.correct & ~a.correct_at_selection).sum(),
            "retried.correct": (a.correct & a.correct_at_selection).sum(),
            "reclassified": (a.correct & ~a.correct_at_selection).sum(),
        }
        counts |= {f"selected.wrong.{k}": family.get(v, 0) for k, v in FAMILIES.items()}
        rows += [{"name": f"study_set.{s}.{k}", "estimate": v} for k, v in counts.items()]
    total = sum(r["estimate"] for r in rows if r["name"].endswith(".reclassified"))
    return rows + [{"name": "study_set.reclassified", "estimate": total}]


def benchmarks(first: pd.DataFrame) -> list[dict]:
    """Table "benchmarks": the study problems per benchmark (the puzzle generators counted by family) and per task
    family. The planning column comes from the split itself (problems.py), not from the released tables."""
    one = first[first.setting == "qwen35_9b.think"].drop_duplicates("problem_id")
    source = one.benchmark.str.replace(r"^(kk|zebra).*", r"\1", regex=True)
    rows = [{"name": f"benchmarks.{b}.study", "estimate": n} for b, n in source.value_counts().items()]
    rows.append({"name": "benchmarks.total.study", "estimate": len(one)})
    families = one.family.value_counts()
    return rows + [{"name": f"benchmarks.study.{k}", "estimate": families[v]} for k, v in FAMILIES.items()]


def attempt_mean(retries: pd.DataFrame, condition: str, column: str) -> float:
    """The attempt-weighted mean over wrong attempts of each attempt's mean of `column` over its retries of
    `condition`."""
    shown = wrong_attempts(retries)
    shown = shown[shown.condition_shown == condition]
    per = shown.groupby("attempt_id").agg(value=(column, "mean"), weight=("attempt_weight", "first"))
    return np.average(per.value, weights=per.weight)


def mean_tokens(retries: pd.DataFrame, condition: str) -> float:
    """The attempt-weighted mean output tokens of the retries of `condition` on wrong attempts."""
    return attempt_mean(retries, condition, "n_output_tokens")


def counts(retries: pd.DataFrame, first: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """The counts and shares the text gives about the attempts, the retries and their grading."""
    core = part(retries, "carry_core", SEVEN)
    graded = core[core.attempt_correct == core.attempt_correct_at_selection]  # the retries of Section 4
    no_answer = graded.outcome.eq("none")
    analysed = attempts[attempts.correct == attempts.correct_at_selection]
    thinking = analysed[analysed.setting.isin(THINKING)]
    # "about a fifth of a fresh retry's output": the full attempt without the note, thinking
    with_reasoning = part(retries, "carry_core")
    short = mean_tokens(with_reasoning, "trace") / mean_tokens(with_reasoning, "fresh")
    rows = [
        {"name": "counts.retries", "estimate": len(graded)},
        {"name": "counts.no_answer", "estimate": 100 * no_answer.mean()},
        {"name": "counts.cut_off", "estimate": 100 * graded.truncated.mean()},
        {"name": "counts.no_answer_not_cut_off", "estimate": 100 * (no_answer & ~graded.truncated).mean()},
        {"name": "counts.median_reasoning_tokens", "estimate": thinking.reasoning_tokens.median()},
        {"name": "counts.median_final_response_tokens", "estimate": thinking.final_response_tokens.median()},
        {"name": "counts.full_over_fresh_tokens", "estimate": short},
    ]
    for pool, settings in POOLS.items():
        a = analysed[analysed.setting.isin(settings)]
        rows.append({"name": f"counts.attempts.{pool}.wrong", "estimate": (~a.correct).sum()})
        rows.append({"name": f"counts.attempts.{pool}.correct", "estimate": a.correct.sum()})
    wrong = analysed[~analysed.correct]
    for pool in ("thinking", "nonthinking"):
        weight = wrong[wrong.setting.isin(POOLS[pool])].groupby("setting").attempt_weight.sum()
        share = 100 * weight.max() / weight.sum()
        rows.append({"name": f"counts.largest_weight_share.{pool}", "estimate": share})
    strong = wrong[wrong.setting.isin(STRONGER)]
    mc = 100 * strong.family.eq("multiple choice").groupby(strong.setting).mean()
    larger = first[first.setting.isin(LARGER)].groupby("setting").problem_id.nunique().max()
    rows += [
        {"name": "counts.stronger.mc_share.min", "estimate": mc.min()},
        {"name": "counts.stronger.mc_share.max", "estimate": mc.max()},
        {"name": "counts.problems.larger", "estimate": larger},
    ]
    return rows + no_summary(core, analysed) + budget_below_cap(core)


def no_summary(core: pd.DataFrame, analysed: pd.DataFrame) -> list[dict]:
    """The attempts of both pools for which the summary call gave no summary (Appendix E)."""
    seven = analysed[analysed.setting.isin(SEVEN)]
    missing = seven[~seven.attempt_id.isin(core[core.condition_shown == "summary"].attempt_id)]
    return [
        {"name": "counts.no_summary", "estimate": len(missing)},
        {"name": "counts.no_summary.olmo", "estimate": (missing.setting == "olmo3_7b_think.think").sum()},
        {"name": "counts.attempts.seven", "estimate": len(seven)},
    ]


def budget_below_cap(core: pd.DataFrame) -> list[dict]:
    """With thinking: the share of retries whose prompt leaves less room in the context window than the output
    cap, by setting and condition (Section 4.1)."""
    thinking = core[core.setting.isin(THINKING)]
    below = (thinking.max_model_len - thinking.n_prompt_tokens) < thinking.max_tokens
    share = 100 * below.groupby([thinking.setting, thinking.condition_shown]).mean()
    return [
        {"name": "counts.budget_below_cap.min", "estimate": share[share > 0].min()},
        {"name": "counts.budget_below_cap.max", "estimate": share.max()},
    ]


def weightings(retries: pd.DataFrame) -> list[dict]:
    """Table "weightings": the central comparison and the full attempt without the note under the other two
    weightings (Appendix B)."""
    rows = []
    for pool, labels in (("thinking", ("P1a", "P2")), ("nonthinking", ("P1a",))):
        core = part(retries, "carry_core", POOLS[pool])
        for label in labels:
            for w in ("every attempt once", "every setting once"):
                rows.append(number(f"weightings.{pool}.{label}.{w}", core, *MAIN[label], weighting=w))
    return rows


COMPARISONS = {  # Table "experiments": stored run and condition of each comparison counted
    "rewordings": ("stageC/E21", "final_note_w2"),
    "six_retries": ("stageC/E25", "trace_verdict"),
    "unrelated": ("stageD/E32", "unrelated_trace_verdict"),
    "other_problem": ("stageC/E22", "other_item_trace_note"),
    "halves": ("stageC/E23", "trace_first_half_note"),
    "drag": ("drag_confirm", "cheng_1f"),
    "drag_two": ("drag_confirm", "cheng_2f"),
    "different_wrong": ("carry_floor", "floor_random_wrong"),
    "other_model": ("carry_foreign", "foreign_trace"),
}


def experiments(retries: pd.DataFrame) -> list[dict]:
    """Table "experiments": how many wrong attempts each comparison retried (and correct ones, for the chat history
    without the note)."""
    wrong = wrong_attempts(retries)
    rows = []
    for name, (source, condition) in COMPARISONS.items():
        shown = wrong[(wrong.source == source) & (wrong.condition_shown == condition)]
        rows.append({"name": f"experiments.{name}", "estimate": shown.attempt_id.nunique()})
    edits = wrong[wrong.source == "carry_edits"]  # each edited copy is an attempt of its own
    rows.append({"name": "experiments.edits", "estimate": edits.parent_attempt_id.nunique()})
    copies = edits[edits.edit_type != "none"].attempt_id.nunique()
    rows.append({"name": "experiments.edited_copies", "estimate": copies})
    review = wrong[wrong.source == "carry_frame"].groupby("setting").attempt_id.nunique()
    rows.append({"name": "experiments.review.min", "estimate": review.min()})
    rows.append({"name": "experiments.review.max", "estimate": review.max()})
    stays = retries.attempt_correct == retries.attempt_correct_at_selection
    chat = retries[(retries.source == "carry_place") & (retries.condition_shown == "final_only") & stays]
    for label, shown in (("wrong", chat[~chat.attempt_correct]), ("correct", chat[chat.attempt_correct])):
        count = shown.groupby("setting").attempt_id.nunique()
        rows += [{"name": f"experiments.chat_history.{label}.min", "estimate": count.min()},
                 {"name": f"experiments.chat_history.{label}.max", "estimate": count.max()}]  # fmt: skip
    return rows


# the conditions with the note that ran on correct attempts under a false note (Section 4.3)
FALSE_NOTE = {"note_only": "verdict", "answer_note": "answer_verdict", "final_note": "final_verdict",
              "full_note": "trace_verdict"}  # fmt: skip
SETTING_NAMES = {"qwen35_9b.think": "Qwen-T", "gemma4_26b.think": "Gemma-T", "gptoss_20b.high": "gpt-oss",
                 "olmo3_7b_think.think": "Olmo-T", "qwen35_9b.nothink": "Qwen-N", "gemma4_26b.nothink": "Gemma-N",
                 "olmo3_7b_instruct.nothink": "Olmo-I"}  # fmt: skip
REGISTERED = [
    s for s in SEVEN if not s.startswith("gemma")
]  # the false-note test was registered without Gemma-4


def false_note_sample(retries: pd.DataFrame, settings: list[str]) -> pd.DataFrame:
    """The 200 correct attempts per setting that ran under a false note (carry_falsefb), with their other retries
    (the fresh retry and the conditions without the note) from the core."""
    false_note = part(retries, "carry_falsefb", settings)
    core = part(retries, "carry_core", settings)
    return pd.concat([false_note, core[core.attempt_id.isin(false_note.attempt_id)]])


def false_note(retries: pd.DataFrame) -> list[dict]:
    """Table "false note" and Section 4.3: under a false note, the breaks of a fresh retry of the same correct
    attempts and each condition's extra breaks over it, pooled and by task family, with their two parts (no
    answer, another answer)."""
    rows = []
    for pool, settings in (("thinking", THINKING), ("nonthinking", NONTHINKING)):
        sample = false_note_sample(retries, settings)
        names = [n for n in FALSE_NOTE if pool == "thinking" or n != "final_note"]
        for family in (None, *FAMILIES):
            data = sample if family is None else sample[sample.family == FAMILIES[family]]
            scope = f"false_note.{pool}.{family or 'all'}"
            rows.append(number(f"{scope}.fresh", data, "break", "fresh"))
            for name in names:
                for rate in ("break", "no answer", "another answer"):
                    rows.append(number(f"{scope}.{name}.{rate}", data, rate, FALSE_NOTE[name], "fresh"))
    thinking = false_note_sample(retries, THINKING)
    once = number("false_note.thinking.all.full_note.every attempt once", thinking, "break", "trace_verdict", "fresh",
                  weighting="every attempt once")  # fmt: skip
    registered = false_note_sample(retries, REGISTERED)
    rows += [once] + [number(f"false_note.registered.{name}", registered, "break", FALSE_NOTE[name], "fresh")
                      for name in ("answer_note", "final_note")]  # fmt: skip
    return rows + false_note_by_setting(retries) + counting(thinking, false_note_sample(retries, NONTHINKING))


def false_note_by_setting(retries: pd.DataFrame) -> list[dict]:
    """Table "false note by setting": each condition's extra breaks over a fresh retry, per setting."""
    rows = []
    for s in SEVEN:
        sample = false_note_sample(retries, [s])
        names = [n for n in FALSE_NOTE if s in THINKING or n != "final_note"]
        for name in names:
            rows.append(
                number(f"false_note.{SETTING_NAMES[s]}.{name}", sample, "break", FALSE_NOTE[name], "fresh")
            )
    return rows


def counting(thinking: pd.DataFrame, nonthinking: pd.DataFrame) -> list[dict]:
    """Table "counting": the extra breaks of the answer only + note and the final response + note, and the gap
    between them, when a retry without an answer counts as a break (as registered), is left out, or counts as no
    break (only moves to another answer count)."""
    rows = []
    for pool, sample in (("thinking", thinking), ("nonthinking", nonthinking)):
        answered = sample[sample.outcome != "none"]
        pairs = [("answer_note", "fresh"), ("final_note", "fresh"), ("answer_note", "final_note")]
        for x, y in pairs if pool == "thinking" else pairs[:1]:
            cx, cy = FALSE_NOTE[x], FALSE_NOTE.get(y, y)
            rows += [number(f"counting.{pool}.{x}.{y}.registered", sample, "break", cx, cy),
                     number(f"counting.{pool}.{x}.{y}.left_out", answered, "break", cx, cy),
                     number(f"counting.{pool}.{x}.{y}.moves", sample, "another answer", cx, cy)]  # fmt: skip
    return rows


def true_and_false_note(retries: pd.DataFrame) -> list[dict]:
    """Appendix D: how much more often the note moves a retry off a correct answer (false note, the false-note
    sample) than off a wrong one (true note), for the answer and the final response, as a ratio with joint
    intervals."""
    rows = []
    for pool, settings in (("thinking", THINKING), ("nonthinking", NONTHINKING)):
        core = part(retries, "carry_core", settings)
        in_rates = core[core.attempt_correct == core.attempt_correct_at_selection]
        universe = pd.Index(sorted(set(in_rates.problem_id)))
        sample = false_note_sample(retries, settings)
        for content in ("answer", "final") if pool == "thinking" else ("answer",):
            # leaving the shown answer: on wrong attempts fewer repeats, on correct attempts more breaks
            wrong, wrongs = draws(core, "repeat", content, universe, minus=f"{content}_verdict")
            right, rights = draws(sample, "break", f"{content}_verdict", universe, minus=content)
            name = f"true_false.{pool}.{content}"
            rows += [{"name": f"{name}.wrong", "estimate": 100 * wrong},
                     {"name": f"{name}.correct", "estimate": 100 * right},
                     {"name": f"{name}.ratio", **interval(right / wrong, rights / wrongs)}]  # fmt: skip
    return rows


def wording(retries: pd.DataFrame) -> list[dict]:
    """Appendix D, the wording swap (E27): the two notes differ in content shown and in one word ("That answer",
    "That attempt"); swapping the words, the content still makes the difference."""
    data = pd.concat([false_note_sample(retries, THINKING), part(retries, "stageD/E27")])
    pairs = {"content.answer_wording": ("answer_verdict", "final_answer_note"),
             "content.attempt_wording": ("answer_attempt_note", "final_verdict"),
             "wording.answer": ("answer_verdict", "answer_attempt_note"),
             "wording.final": ("final_answer_note", "final_verdict")}  # fmt: skip
    return [number(f"wording.{k}", data, "break", x, y) for k, (x, y) in pairs.items()]


def chat_breaks(retries: pd.DataFrame) -> list[dict]:
    """Section 4.3, chat history: under a false note, the breaks with the reasoning kept minus dropped, as
    registered and with the retries that stopped inside their reasoning continued after the close marker."""
    stored = part(retries, "stageC/E20", CHAT_SETTINGS)
    close = part(retries, "stageC/close", CHAT_SETTINGS)
    continued = with_replacements(
        pd.concat([stored, close[close.replaces_source == "stageC/E20"]]), "stageC/close"
    )
    rows = []
    for version, data in (("registered", stored), ("continued", continued)):
        rows.append(number(f"chat_breaks.{version}", data, "break", "pt_trace_note", "pt_final_note"))
        for s in CHAT_SETTINGS:
            one = data[data.setting == s]
            rows.append(
                number(f"chat_breaks.{version}.{SHORT[s]}", one, "break", "pt_trace_note", "pt_final_note")
            )
    return rows


def reweighted(retries: pd.DataFrame) -> list[dict]:
    """Appendix D: the false-note sample reweighted, within each setting and difficulty level, to the weights of
    all correct attempts; the crossover of the final response + note with a fresh retry holds its fix gain."""
    core = part(retries, "carry_core")
    correct = core[core.attempt_correct & core.attempt_correct_at_selection]
    sample = reweighted_to(false_note_sample(retries, THINKING), correct)
    rows = [number("reweighted.fresh", sample, "break", "fresh")]
    rows += [number(f"reweighted.{name}", sample, "break", c, "fresh") for name, c in FALSE_NOTE.items()]
    in_rates = core[core.attempt_correct == core.attempt_correct_at_selection]
    universe = pd.Index(sorted(set(in_rates.problem_id)))
    gain = estimate(core, "fix", "final_verdict", "fresh")["estimate"]
    extra, extras = draws(sample, "break", "final_verdict", universe, minus="fresh")
    rows.append({"name": "reweighted.crossover", **interval(gain / (gain + extra), gain / (gain + extras))})
    return rows


# ---- the revision promised in the author response -------------------------------------------------------------
LARGER_CHAT = {"qwen35_27b.think": "qwen27", "gptoss_120b.high": "gptoss120"}
CONTROLS = {  # Section 4.2, Table "controls": passages in the reasoning's place, run after the other results
    "encyclopedia": ("stageD/E35", "domain_trace_verdict"),
    "shuffled": ("stageD/E34", "shuffled_trace_verdict"),
    "masked": ("stageD/E40", "masked_trace_verdict"),
    "mask_control": ("stageD/E40", "maskctrl_trace_verdict"),
    "other_family": ("stageD/E39", "crossfamily_trace_verdict"),
}
ROUND_ONE = {  # Appendix F, more retries: each arm's first retry is the stored one of this condition
    "fresh_again": "fresh",
    "latest_final_verdict": "final_verdict",
    "latest_trace_verdict": "trace_verdict",
    "all_trace_verdict": "trace_verdict",
    "all_final_verdict": "final_verdict",
}
KEYS = ["setting", "problem_id", "attempt_id"]


def chat_larger(retries: pd.DataFrame) -> list[dict]:
    """Section 4.1: the chat-history comparison at the larger size of two families (six retries per attempt at
    Qwen3.5-27B)."""
    data = part(retries, "stageD/E20scale/E20", list(LARGER_CHAT))
    return [
        number(f"chat_larger.{short}", data[data.setting == s], *CHAT) for s, short in LARGER_CHAT.items()
    ]


def controls(retries: pd.DataFrame) -> list[dict]:
    """Section 4.2 and Table "controls": each new passage's fix rate, the attempt's own reasoning on the same
    attempts, and their difference; the encyclopedia text against the unrelated text of the same length."""
    core = part(retries, "carry_core")
    rows = []
    for name, (source, condition) in CONTROLS.items():
        run = part(retries, source)
        both = pd.concat([core[core.attempt_id.isin(run.attempt_id)], run])
        rows += [number(f"controls.{name}", run, "fix", condition),
                 number(f"controls.{name}.own", both, "fix", "trace_verdict"),
                 number(f"controls.{name}.minus_own", both, "fix", condition, "trace_verdict")]  # fmt: skip
    texts = part(retries, ["stageD/E35", "stageD/E32"])
    rows.append(number("controls.encyclopedia.minus_unrelated", texts, "fix", "domain_trace_verdict",
                       "unrelated_trace_verdict"))  # fmt: skip
    return rows


def feedback(retries: pd.DataFrame) -> list[dict]:
    """Appendix F: on wrong puzzle attempts, the note followed by the clues the answer violates (E36)."""
    run = part(retries, "stageD/E36")
    core = part(retries, "carry_core")
    both = pd.concat([core[core.attempt_id.isin(run.attempt_id)], run])
    final, full = "final_verdict_violations", "trace_verdict_violations"
    return [
        number("feedback.final", run, "fix", final),
        number("feedback.full", run, "fix", full),
        number("feedback.full_minus_final", run, "fix", full, final),
        number("feedback.note_alone.full_minus_final", both, "fix", "trace_verdict", "final_verdict"),
        number("feedback.added.final", both, "fix", final, "final_verdict"),
        number("feedback.added.full", both, "fix", full, "trace_verdict"),
    ]


def chain_table(retries: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Appendix F, more retries: per arm, one chain per wrong attempt that stops at its first correct retry. Round
    one is the attempt's first stored retry; round two the new one (for the fresh arm, the second stored retry);
    round three the new one."""
    stored = wrong_attempts(part(retries, "carry_core")).sort_values(["request_id", "sample_idx"])
    position = stored.groupby(["attempt_id", "condition_shown"]).cumcount()
    later = wrong_attempts(part(retries, "stageD/E37"))
    chains = {}
    for arm, condition in ROUND_ONE.items():
        mine = stored.condition_shown == condition
        second = (
            stored[mine & (position == 1)]
            if arm == "fresh_again"
            else later[later.condition_shown == f"{arm}_r2"]
        )
        rounds = [stored[mine & (position == 0)], second, later[later.condition_shown == f"{arm}_r3"]]
        table = rounds[0].set_index(KEYS)[["attempt_weight"]]
        for k, r in enumerate(rounds, start=1):
            table[f"y{k}"] = r.set_index(KEYS).retry_correct.astype(float).reindex(table.index)
        chains[arm] = table.join(fixed_by_round(table, 3))
    return chains


def more_retries(retries: pd.DataFrame) -> list[dict]:
    """Appendix F: the share of wrong attempts fixed after three retries per arm, and the reasoning's cost, on the
    attempts whose chain is defined in every arm compared (the fifth arm was added later, so it has its own set)."""
    chains = chain_table(retries)
    designs = {
        "four": (["fresh_again", "latest_final_verdict", "latest_trace_verdict", "all_trace_verdict"],
                 ("latest_final_verdict", "latest_trace_verdict")),
        "five": (list(ROUND_ONE), ("all_final_verdict", "all_trace_verdict")),
    }  # fmt: skip
    rows = []
    for design, (arms, (x, y)) in designs.items():
        common = pd.concat([chains[a].fixed_3 for a in arms], axis=1).dropna().index
        problems = common.get_level_values("problem_id")
        weight = chains[arms[0]].attempt_weight.reindex(common).to_numpy()
        for arm in arms:
            fixed = bootstrap(chains[arm].fixed_3.reindex(common).to_numpy(), problems, weight)
            rows.append({**percent(f"rounds.{design}.{arm}", fixed), "attempts": len(common)})
        gap = chains[x].fixed_3.reindex(common) - chains[y].fixed_3.reindex(common)
        rows.append(percent(f"rounds.{design}.{x}.{y}", bootstrap(gap.to_numpy(), problems, weight)))
    return rows


def window_cuts(retries: pd.DataFrame) -> list[dict]:
    """Appendix B: chat-history retries with the reasoning kept that stop at the context window, which prompt and
    output share; and the reasoning's effect (kept minus dropped) if each such retry counted as a fix (the bound)
    or as the share correct among the model's finished retries of the same runs that ran at least as long."""
    chat = pd.concat(
        [part(retries, "stageC/E20", CHAT_SETTINGS), part(retries, "stageD/E20scale/E20", list(LARGER_CHAT))]
    )
    window = chat.max_model_len - 8  # within a few tokens of the window
    cut = (
        chat.truncated
        & (chat.n_prompt_tokens + chat.n_output_tokens >= window)
        & (chat.condition_shown == CHAT[1])
    )
    wrong = ~chat.attempt_correct & (chat.attempt_correct == chat.attempt_correct_at_selection)
    rows, share = [], {}
    for s, g in chat[wrong].groupby("setting"):
        kept, finished = g[g.condition_shown == CHAT[1]], g[~cut[g.index]]
        rows.append({"name": f"window.{s}.cut", "estimate": 100 * cut[kept.index].mean()})
        rows.append({"name": f"window.{s}.retries", "estimate": len(kept)})
        lengths = g.n_output_tokens[cut[g.index]]
        share[s] = np.mean([finished.retry_correct[finished.n_output_tokens >= n].mean() for n in lengths])
    for version, value in (("bound", chat.setting.map(lambda s: 1.0)), ("expected", chat.setting.map(share))):
        rescored = chat.assign(retry_correct=chat.retry_correct.astype(float).mask(cut, value))
        for s in rescored.setting.unique():
            rows.append(number(f"window.{s}.{version}", rescored[rescored.setting == s], *CHAT))
    return rows


def eligible_votes(first: pd.DataFrame) -> pd.DataFrame:
    """The first attempts of the thinking settings that a vote counts: on problems kept in the study, finished,
    with the reasoning closed and a readable answer; every correct answer counts as one answer."""
    f = first[first.setting.isin(THINKING)]
    kept = ~excluded(first).reindex(pd.MultiIndex.from_frame(f[["setting", "problem_id"]])).to_numpy()
    f = f[kept & ~f.truncated & f.reasoning_closed & f.outcome.isin(["gold", "other"])]
    return f.assign(key=f.answer.where(~f.correct, "gold"))


def on_rejected(
    retries: pd.DataFrame, weights: pd.Series, q: tuple, universe: pd.Index, name: str
) -> list[dict]:
    """Each retry prompt's accuracy on a verifier's rejected set: (1 - q) x its fixes on the rejected wrong attempts
    + q x the correct attempts it keeps, with `weights` (attempt id -> how many rejected first attempts it stands
    for), the final response + note against the others (Appendix F, Table "verifiers"), and the shares q at which
    the full attempt + note would catch up with the final response + note and with a fresh retry on these rates
    (Appendix F, Rates on the rejected set)."""
    retries = retries[retries.attempt_id.isin(weights.index)]  # the attempts the verifier read
    core = part(retries, "carry_core")
    false_note = part(retries, "carry_falsefb")
    correct = {"fresh": core[core.attempt_id.isin(false_note.attempt_id)]}
    rows, acc, cells = [{"name": f"{name}.q", **interval(*q)}], {}, {}
    for prompt in ("fresh", "note_only", "final_note", "full_note"):
        c = POLICIES[prompt]
        fix, fixes = draws(core, "fix", c, universe, weights=weights)
        brk, brks = draws(correct.get(prompt, false_note), "break", c, universe, weights=weights)
        cells[prompt] = (fix, fixes), (brk, brks)
        acc[prompt] = accuracy(fix, brk, q[0]), accuracy(fixes, brks, q[1])
        rows += [percent(f"{name}.{prompt}", interval(*acc[prompt])),
                 {"name": f"{name}.{prompt}.fixed", "estimate": 100 * fix},
                 {"name": f"{name}.{prompt}.kept", "estimate": 100 * (1 - brk)}]  # fmt: skip
    for other in ("fresh", "full_note", "note_only"):
        point, boots = acc["final_note"][0] - acc[other][0], acc["final_note"][1] - acc[other][1]
        rows.append(percent(f"{name}.final_note.{other}", interval(point, boots)))
    # where the full attempt + note catches up, as break_even.thinking.* of Appendix E
    for x, y in (("final_note", "full_note"), ("full_note", "fresh")):
        (fx, fxs), (bx, bxs) = cells[x]
        (fy, fys), (by, bys) = cells[y]
        rows.append({"name": f"{name}.break_even.{x}.{y}",
                     **interval(break_even(fx, bx, fy, by), break_even(fxs, bxs, fys, bys))})  # fmt: skip
    return rows


def verifiers(retries: pd.DataFrame, first: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Appendix F: the two vote verifiers and the reference-free judge, their q and each prompt's accuracy on the
    attempts they reject (thinking settings)."""
    votes = eligible_votes(first)
    data = pd.concat([part(retries, "carry_core"), part(retries, "carry_falsefb")])
    in_rates = data[data.attempt_correct == data.attempt_correct_at_selection]
    analysed = attempts[attempts.setting.isin(THINKING) & (attempts.correct == attempts.correct_at_selection)]
    rows = []
    for name, across in (("verifier.vote_own", False), ("verifier.vote_others", True)):
        rejected = votes.attempt_id.map(vote_rejects(votes, across))
        universe = pd.Index(sorted(set(votes.problem_id) | set(in_rates.problem_id)))
        q = resample(
            votes.correct.to_numpy(float), votes.problem_id, rejected.to_numpy(float), universe=universe
        )
        # an analysed attempt stands for the rejected first attempts of its problem and correctness
        counts = votes[rejected.to_numpy()].groupby(["setting", "problem_id", "correct"]).size()
        cells = pd.MultiIndex.from_frame(analysed[["setting", "problem_id", "correct"]])
        stands = counts.reindex(cells).fillna(0).to_numpy() * analysed.selection_weight.to_numpy()
        rows += on_rejected(
            retries, pd.Series(stands, index=analysed.attempt_id.to_numpy()), q, universe, name
        )
    for name, judged in (
        ("verifier.judge", analysed),
        ("verifier.judge.verdicts_only", analysed[analysed.judge != "none"]),
    ):
        rejected = (judged.judge != "accept").to_numpy(float)  # a reply without a verdict rejects
        universe = pd.Index(sorted(set(judged.problem_id)))
        w = judged.selection_weight.to_numpy() * rejected
        q = resample(judged.correct.to_numpy(float), judged.problem_id, w, universe=universe)
        rows += on_rejected(retries, pd.Series(w, index=judged.attempt_id.to_numpy()), q, universe, name)
    rows.append({"name": "verifier.judge.no_verdict", "estimate": 100 * (analysed.judge == "none").mean()})
    return rows


def strata(retries: pd.DataFrame) -> list[dict]:
    """Appendix F, Table "strata": the accuracy after one retry when one rejected attempt in four is correct, within
    each difficulty level and task family, without the reasoning (final response + note) and with it."""
    core = part(retries, "carry_core")
    sample = false_note_sample(retries, THINKING)
    rows = []
    for by in ("level", "family"):
        for value in sorted(core[by].unique()):
            wrong, correct = core[core[by] == value], sample[sample[by] == value]
            for prompt in ("final_note", "full_note"):
                fix = estimate(wrong, "fix", POLICIES[prompt])["estimate"]
                brk = estimate(correct, "break", POLICIES[prompt])["estimate"]
                rows.append(
                    {"name": f"strata.{by}.{value}.{prompt}", "estimate": 100 * accuracy(fix, brk, 0.25)}
                )
    return rows


# ---- Appendix B: robustness of the central comparison ----------------------------------------------------------
# the scale check: each smaller setting and the larger model of its family
SCALE_PAIRS = {"gptoss_20b.high": "gptoss_120b.high", "qwen35_9b.think": "qwen35_27b.think"}
# the settings whose cut-off retries ran again with a larger context or were continued (E19b)
LARGER_CONTEXT = ["qwen35_9b.think", "gemma4_26b.think", "gptoss_20b.high"]


def checks(retries: pd.DataFrame, first: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Table "checks": the central comparison with equal or larger output budgets, other wordings, by whether the
    reasoning names the correct answer, with no answer counted as missing, after continued retries, and on the
    problems of the scale check (the weightings are in `weightings`, the equal-budget estimate in Section 4.1)."""
    core = part(retries, "carry_core")
    shown = wrong_attempts(core)
    shown = shown[shown.condition_shown == "final_verdict"]
    longer = shown.n_output_tokens > budget_of_full(core, "final_verdict", "trace_verdict")[shown.index]
    longer_correct = (longer & shown.retry_correct).sum()
    rows = [{"name": "checks.equal_budgets.retries", "estimate": len(shown)},
            {"name": "checks.equal_budgets.longer", "estimate": longer.sum()},
            {"name": "checks.equal_budgets.longer_correct", "estimate": longer_correct}]  # fmt: skip
    three = part(retries, "carry_core", LARGER_CONTEXT)
    rerun = part(retries, "stageC/E19b", LARGER_CONTEXT)
    larger = with_replacements(pd.concat([three, rerun]), "stageC/E19b")
    changed = larger.retry_correct.ne(three.retry_correct).sum()
    rows += [number("checks.larger_context", larger, *MAIN["P2"]),
             number("checks.larger_context.original", three, *MAIN["P2"]),
             {"name": "checks.larger_context.replaced", "estimate": len(rerun)},
             {"name": "checks.larger_context.changed", "estimate": changed}]  # fmt: skip
    reworded = part(retries, "stageC/E21")
    for w in ("w2", "w3"):
        rows.append(number(f"checks.wording.{w}", reworded, "fix", f"trace_note_{w}", f"final_note_{w}"))
    same = core[core.attempt_id.isin(reworded.attempt_id)]
    rows.append(number("checks.wording.original", same, *MAIN["P2"]))
    rows += names_correct(core, attempts) + no_answer_missing(retries)
    close = part(retries, "stageC/close", list(retries.setting.unique()))
    rows += [{"name": "checks.continued.retries", "estimate": len(close)},
             {"name": "checks.continued.core", "estimate": close.replaces_source.eq("carry_core").sum()},
             {"name": "checks.continued.answered", "estimate": close.outcome.ne("none").sum()}]  # fmt: skip
    for small, large in SCALE_PAIRS.items():
        one, name = part(retries, "carry_core", [small]), f"checks.scale.{SHORT[small]}"
        ran = first.problem_id[first.setting == large]
        shared = wrong_attempts(part(retries, "carry_core", [large])).problem_id
        on_shared = one[one.problem_id.isin(shared)]
        rows += [number(f"{name}.scale_problems", one[one.problem_id.isin(ran)], *MAIN["P2"]),
                 number(f"{name}.shared", on_shared, *MAIN["P2"]),
                 number(f"{name}.shared.note_effect", on_shared, "fix", "trace_verdict", "trace")]  # fmt: skip
    larger_model = part(retries, "carry_core", ["gptoss_120b.high"])
    rows.append(number("checks.scale.gptoss120.note_effect", larger_model, "fix", "trace_verdict", "trace"))
    return rows


def names_correct(core: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Table "checks": the central comparison on the attempts whose reasoning names the correct answer and on the
    others, where the matching rule can tell, and the difference between the two (drawn over the problems of the
    wrong attempts)."""
    told = wrong_thinking(attempts).dropna(subset=["reasoning_names_correct"])
    names = told.reasoning_names_correct.astype(bool)
    universe = pd.Index(sorted(set(wrong_attempts(core).problem_id)))
    rows = [{"name": "checks.names_correct.share",
             "estimate": 100 * np.average(names, weights=told.attempt_weight)}]  # fmt: skip
    rate, condition, minus = MAIN["P2"]
    (yes, yeses), (no, nos) = (
        draws(core[core.attempt_id.isin(told.attempt_id[group])], rate, condition, universe, minus=minus)
        for group in (names, ~names)
    )
    rows += [percent("checks.names_correct.names", interval(yes, yeses)),
             percent("checks.names_correct.not", interval(no, nos)),
             percent("checks.names_correct.difference", interval(yes - no, yeses - nos))]  # fmt: skip
    return rows


def no_answer_missing(retries: pd.DataFrame) -> list[dict]:
    """Table "checks": the central comparison with retries that give no answer left out instead of counted as not
    fixed or broken, and the largest change this makes to a main comparison of either pool."""
    shifts, rows = [], []
    for pool in ("thinking", "nonthinking"):
        core = part(retries, "carry_core", POOLS[pool])
        answered = core[core.outcome.ne("none")]
        for label in [k for k in MAIN if pool == "thinking" or k not in WITH_FINAL]:
            moved = number(f"checks.no_answer_missing.{pool}.{label}", answered, *MAIN[label])
            shifts.append(abs(moved["estimate"] - number("", core, *MAIN[label])["estimate"]))
            rows.append(moved)
    return rows + [{"name": "checks.no_answer_missing.largest_shift", "estimate": max(shifts)}]


def chat_lengths(retries: pd.DataFrame) -> list[dict]:
    """Appendix B, chat history with the note: mean output tokens with the attempt kept as an earlier assistant turn
    and pasted (the same attempts), and the share of retries that write at least half the median fresh retry of the
    setting."""
    core = wrong_attempts(part(retries, "carry_core"))
    rows = []
    for s in CHAT_SETTINGS:
        chat = wrong_attempts(part(retries, "stageC/E20", [s]))
        data = pd.concat([chat, core[core.attempt_id.isin(chat.attempt_id)]])
        half = core.n_output_tokens[(core.setting == s) & (core.condition_shown == "fresh")].median() / 2
        data = data.assign(long=data.n_output_tokens >= half)
        for format_, condition in (("chat", CHAT[1]), ("pasted", "trace_verdict")):
            name = f"chat_lengths.{SHORT[s]}.{format_}"
            tokens = attempt_mean(data, condition, "n_output_tokens")
            rows += [{"name": f"{name}.tokens", "estimate": tokens / 1000},
                     {"name": f"{name}.long", "estimate": 100 * attempt_mean(data, condition, "long")}]  # fmt: skip
    return rows


def placement(retries: pd.DataFrame) -> list[dict]:
    """Appendix B, chat history without the note: the final response kept as an earlier assistant turn against the
    same text pasted (for non-thinking settings the full attempt is the final response); breaks with thinking."""
    kept = part(retries, "carry_place", SEVEN)
    kept = kept[kept.condition_shown == "final_only"]
    rows = []
    for s in sorted(set(kept.setting)):
        data = pd.concat([part(retries, "carry_core", [s]), kept[kept.setting == s]])
        pasted = "final" if s in THINKING else "trace"
        rows.append(number(f"placement.{s}.fix", data, "fix", "final_only", pasted))
        if s in THINKING:
            rows.append(number(f"placement.{s}.break", data, "break", "final_only", pasted))
    return rows


def grading_misses(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Appendix B: the wrong attempts whose answer is in fact correct, and the main comparisons without them."""
    wrong = wrong_thinking(attempts)
    missed = wrong[wrong.grading_miss.fillna(False).astype(bool)]
    gptoss_math = wrong[(wrong.setting == "gptoss_20b.high") & (wrong.family == "math")]
    rows = [{"name": "grading_miss.attempts", "estimate": len(missed)},
            {"name": "grading_miss.gptoss20_math", "estimate": gptoss_math.grading_miss.fillna(False).sum()},
            {"name": "grading_miss.gptoss20_math.wrong", "estimate": len(gptoss_math)}]  # fmt: skip
    core = part(retries, "carry_core")
    left = core[~core.attempt_id.isin(missed.attempt_id)]
    rows += [number(f"grading_miss.left_out.{label}", left, *MAIN[label]) for label in MAIN]
    return rows


# ---- Appendix C: what in the reasoning hinders correction --------------------------------------------------------
ANCHORS = [s for s in SEVEN if not s.startswith("gemma")]  # the settings of the edits and the registered test


def wrong_thinking(attempts: pd.DataFrame) -> pd.DataFrame:
    stays = attempts.correct == attempts.correct_at_selection
    return attempts[attempts.setting.isin(THINKING) & ~attempts.correct & stays]


def adoption(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Table "adoption": how often a retry without the note gives an answer it was shown, how often a fresh retry
    of the same attempt gives it anyway, and the difference (thinking). The own answer is the attempt's wrong answer
    (the repeat rate); another model's answers come from the text flags of the export."""
    core = part(retries, "carry_core")
    rows = [number("adoption.own_answer", core, "repeat", "answer"),
            number("adoption.own_answer.fresh", core, "repeat", "fresh"),
            number("adoption.own_answer.lift", core, "repeat", "answer", "fresh"),
            number("adoption.own_full", core, "repeat", "trace"),
            number("adoption.own_full.lift", core, "repeat", "trace", "fresh")]  # fmt: skip
    a = wrong_thinking(attempts)
    for name, column in (
        ("other_model", "other_model_answer_given"),
        ("different_wrong", "different_wrong_answer_given"),
    ):
        h = a.dropna(subset=[column, f"{column}_fresh"])
        given, fresh = h[column].to_numpy(float), h[f"{column}_fresh"].to_numpy(float)
        for label, values in (("", given), (".fresh", fresh), (".lift", given - fresh)):
            rows.append(
                percent(
                    f"adoption.{name}{label}", bootstrap(values, h.problem_id, h.attempt_weight.to_numpy())
                )
            )
    # whose derivation: the own full attempt's lift minus another model's, on the attempts that have both
    own = compared(core, "repeat", "trace", "fresh").value.droplevel(["setting", "problem_id"])
    h = a.dropna(subset=["other_model_answer_given", "other_model_answer_given_fresh"])
    other = (h.other_model_answer_given - h.other_model_answer_given_fresh).to_numpy(float)
    gap = own.reindex(h.attempt_id).to_numpy() - other
    for w, weights in (
        ("attempt weights", h.attempt_weight.to_numpy()),
        ("every attempt once", np.ones(len(h))),
    ):
        rows.append(percent(f"adoption.ownership.{w}", bootstrap(gap, h.problem_id, weights)))
    return rows


def other_problem_checks(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Appendix C, another problem's reasoning (E22): how often it names this problem's answers, and the comparison
    with the attempt's own reasoning without those attempts, or without the retries that give the other problem's
    answer."""
    e22 = pd.concat([part(retries, "carry_core"), part(retries, "stageC/E22")])
    ran = wrong_thinking(attempts)
    ran = ran[ran.attempt_id.isin(part(retries, "stageC/E22").attempt_id)]
    named = ran.other_problem_names_answer.fillna(False)
    rows = [{"name": "e22.names_answer.share", "estimate": 100 * named.mean()},
            {"name": "e22.names_answer.attempts", "estimate": named.sum()}]  # fmt: skip
    clean = e22[~e22.attempt_id.isin(ran.attempt_id[named])]
    rows.append(number("e22.names_answer_left_out", clean, "fix", "other_item_trace_note", "trace_verdict"))
    donor = e22[e22.source == "stageC/E22"]
    defined = donor[donor.gives_other_problem_answer.notna()]
    per = defined.groupby("attempt_id").agg(share=("gives_other_problem_answer", "mean"),
                                            w=("attempt_weight", "first"))  # fmt: skip
    rows.append({"name": "e22.gives_other_answer", "estimate": 100 * np.average(per.share, weights=per.w)})
    without = e22[e22.gives_other_problem_answer.fillna(False) == False]  # noqa: E712 - a nullable column
    for w in ("attempt weights", "every attempt once"):
        rows.append(number(f"e22.other_answer_left_out.{w}", without, "fix", "other_item_trace_note", "trace_verdict",
                           weighting=w))  # fmt: skip
    return rows


def half_checks(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Appendix C, halves (E23): the first half against the final response + note on the math and multiple-choice
    attempts whose first half never states the wrong answer."""
    clean = wrong_thinking(attempts)
    clean = clean[clean.first_half_names_answer == False]  # noqa: E712 - untestable attempts are NA
    data = pd.concat([part(retries, "carry_core"), part(retries, "stageC/E23")])
    data = data[data.attempt_id.isin(clean.attempt_id)]
    return [{"name": "e23.first_half_silent.attempts", "estimate": len(clean)},
            number("e23.first_half_silent", data, "fix", "trace_first_half_note", "final_verdict")]  # fmt: skip


def summary_checks(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Appendix E: summaries that contain the correct answer, and the summary against the full attempt without the
    note when they are left out."""
    rows = []
    for pool, settings in (("thinking", THINKING), ("nonthinking", NONTHINKING)):
        sampled = attempts[
            attempts.setting.isin(settings) & ~attempts.correct_at_selection
        ]  # sampled as wrong
        flagged = sampled[sampled.summary_has_correct.fillna(False)]
        core = part(retries, "carry_core", settings)
        rows += [{"name": f"summary.{pool}.has_correct", "estimate": 100 * sampled.summary_has_correct.dropna().mean()},
                 number(f"summary.{pool}.minus_full", core, "fix", "summary", "trace"),
                 number(f"summary.{pool}.minus_full.left_out", core[~core.attempt_id.isin(flagged.attempt_id)], "fix",
                        "summary", "trace")]  # fmt: skip
    return rows


EDITS = ["conclusion_redirected", "sentences_shuffled", "confidence_stripped", "confidence_added",
         "conclusion_removed", "w_mentions_reduced"]  # fmt: skip


def edits(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Appendix C, edits: each edit's change in the fix rate of the full attempt without the note (edited minus the
    unedited copy of the same attempt), the highest fix rate of the unedited copies in a setting (the room the edits
    have), where retries of a redirected conclusion go, and how often the edited text still states the original
    answer."""
    copies = wrong_attempts(part(retries, "carry_edits", ANCHORS))
    per = (
        copies.groupby(["setting", "problem_id", "parent_attempt_id", "edit_type"])
        .retry_correct.mean()
        .unstack()
    )
    weight = attempts.set_index("attempt_id").attempt_weight
    rows = []
    for scope, settings in (("anchors", ANCHORS), ("thinking", [s for s in ANCHORS if s in THINKING])):
        part_ = per[per.index.get_level_values("setting").isin(settings)]
        for edit in EDITS:
            pair = (part_[edit] - part_["none"]).dropna()
            w = weight.reindex(pair.index.get_level_values("parent_attempt_id")).to_numpy()
            result = bootstrap(pair.to_numpy(), pair.index.get_level_values("problem_id"), w)
            rows.append(percent(f"edits.{scope}.{edit}", result))
    unedited = per["none"].dropna()
    w = pd.Series(
        weight.reindex(unedited.index.get_level_values("parent_attempt_id")).to_numpy(), index=unedited.index
    )
    by_setting = (unedited * w).groupby(level="setting").sum() / w.groupby(level="setting").sum()
    rows.append({"name": "edits.unedited_fix.max", "estimate": 100 * by_setting.max()})
    redirected = copies[copies.edit_type == "conclusion_redirected"]
    rows += [{"name": "edits.redirect.original", "estimate": 100 * redirected.gives_original_answer.astype(float).mean()},
             {"name": "edits.redirect.new", "estimate": 100 * (redirected.outcome == "w").mean()}]  # fmt: skip
    math = attempts[(attempts.family == "math") & attempts.answer_mentions_after_redirect.notna()]
    rows.append(
        {"name": "edits.mentions_left.math_median", "estimate": math.answer_mentions_after_redirect.median()}
    )
    return rows


def drag(retries: pd.DataFrame) -> list[dict]:
    """Appendix C, contextual drag: gpt-oss-20b with the prompts of Cheng et al. (2026), with no draft, one or two
    wrong full attempts as drafts."""
    run = part(retries, "drag_confirm", ["gptoss_20b.high"])
    rows = [number(f"drag.{c}", run, "fix", c) for c in ("cheng_direct", "cheng_1f", "cheng_2f")]
    rows += [
        number(f"drag.{c}.minus_direct", run, "fix", c, "cheng_direct") for c in ("cheng_1f", "cheng_2f")
    ]
    none = run.outcome.eq("none").groupby(run.condition_shown).mean()
    return rows + [{"name": "drag.no_answer.min", "estimate": 100 * none.min()},
                   {"name": "drag.no_answer.max", "estimate": 100 * none.max()}]  # fmt: skip


def review_instruction(retries: pd.DataFrame) -> list[dict]:
    """Appendix C: the full attempt without the note with an instruction to review it, against the same text
    without it, per setting."""
    core, review = part(retries, "carry_core", ANCHORS), part(retries, "carry_frame", ANCHORS)
    data = pd.concat([core[core.condition_shown == "trace"], review.assign(condition_shown="trace_review")])
    return [number(f"review.{s}", data[data.setting == s], "fix", "trace_review", "trace") for s in ANCHORS]


def unrelated_details(retries: pd.DataFrame) -> list[dict]:
    """Appendix C: the two unrelated-text controls (the passage in place of the whole attempt, E15; in the
    reasoning's place, E32): their prompt lengths against the full attempt + note, and their other comparisons."""
    core = part(retries, "carry_core")
    floor, e32, e22 = part(retries, "carry_floor"), part(retries, "stageD/E32"), part(retries, "stageC/E22")
    rows = []
    for name, run, condition in (
        ("floor", floor, "floor_neutral_answer_verdict"),
        ("e32", e32, "unrelated_trace_verdict"),
    ):
        wrong = wrong_attempts(pd.concat([core, run]))
        prompts = wrong.groupby(["attempt_id", "condition_shown"]).n_prompt_tokens.first().unstack()
        diff = (prompts[condition] - prompts["trace_verdict"]).dropna()
        rows += [{"name": f"{name}.prompt_diff.median", "estimate": diff.median()},
                 {"name": f"{name}.full_note_prompt.median", "estimate": prompts["trace_verdict"].dropna().median()},
                 {"name": f"{name}.prompt_diff.q1", "estimate": diff.quantile(0.25)},
                 {"name": f"{name}.prompt_diff.q3", "estimate": diff.quantile(0.75)},
                 {"name": f"{name}.prompt.median", "estimate": prompts[condition].dropna().median()}]  # fmt: skip
    both = pd.concat([core, floor])
    rows += [number("floor.fix", floor, "fix", "floor_neutral_answer_verdict"),
             number("floor.minus_answer_note.every setting once", both, "fix", "floor_neutral_answer_verdict",
                    "answer_verdict", weighting="every setting once")]  # fmt: skip
    data = pd.concat([core, e32])
    on = data[data.attempt_id.isin(e32.attempt_id)]
    rows += [number("e32.final_note", on, "fix", "final_verdict"),
             number("e32.minus_final.every attempt once", data, "fix", "unrelated_trace_verdict", "final_verdict",
                    weighting="every attempt once"),
             number("e32.minus_floor", pd.concat([e32, floor]), "fix", "unrelated_trace_verdict",
                    "floor_neutral_answer_verdict"),
             number("e32.minus_other_problem", pd.concat([e32, e22]), "fix", "unrelated_trace_verdict",
                    "other_item_trace_note"),
             number("e32.repeat", e32, "repeat", "unrelated_trace_verdict"),
             number("e22.repeat", e22, "repeat", "other_item_trace_note"),
             {"name": "e32.tokens", "estimate": mean_tokens(e32, "unrelated_trace_verdict") / 1000},
             {"name": "e32.final_note.tokens", "estimate": mean_tokens(on, "final_verdict") / 1000},
             {"name": "e22.tokens", "estimate": mean_tokens(e22, "other_item_trace_note") / 1000}]  # fmt: skip
    budgets = equal_budgets(data, "final_verdict", full="unrelated_trace_verdict")
    for s in THINKING:
        rows.append(number(f"e32.minus_final.{SHORT[s]}", data[data.setting == s], "fix", "unrelated_trace_verdict",
                           "final_verdict"))  # fmt: skip
        rows.append(number(f"e32.minus_final.equal_budgets.{SHORT[s]}", budgets[budgets.setting == s], "fix",
                           "unrelated_trace_verdict", "final_verdict"))  # fmt: skip
    return rows


# ---- the figures and the generated tables, drawn from the numbers ----------------------------------------------
# Blue is the correct answer, orange the earlier wrong answer (slots 1-2 of a palette that passes colour-vision
# checks); marker shape repeats the pool, so the figures read in greyscale. All text is black and 9 pt (the main
# text is 11 pt, captions 10 pt); Figure "restatement" has room for caption-size text.
CORRECT, EARLIER_WRONG = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID = "#000000", "#52514e", "#9a9994", "#e4e3df"
SUMMARY_DOT = "#7E6BB0"  # the summary's lilac (Figure 1), darker
FS, FS2 = 9.0, 10.0
COL_W = 3.03  # ACL column width, inches
STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "legend.frameon": False,
}  # fmt: skip


def ci(n: pd.DataFrame, name: str) -> tuple[float, float, float]:
    """A number with its 95% interval."""
    return tuple(n.loc[name, ["estimate", "lo95", "hi95"]])


def minus(text: str) -> str:
    return text.replace("-", "−")


def dot(ax, y, est, lo, hi, color, size=4.2):
    ax.plot([lo, hi], [y, y], color=color, linewidth=1.1, solid_capstyle="round", zorder=2)
    ax.plot([est], [y], marker="o", markersize=size, color=color, markeredgecolor="white", markeredgewidth=0.6,
            zorder=3)  # fmt: skip


def fig_restatement(n: pd.DataFrame, plt):
    """Figure "restatement": correct attempts kept and wrong attempts repeated as the retry sees more of the attempt
    (no note). Lines with 95% bands for thinking; dashed segments and open markers for non-thinking, which has no
    separate final response (no line across that position)."""
    conditions = [("fresh", "Fresh\nretry"), ("answer", "Answer\nonly"), ("final", "Final\nresponse"),
                  ("summary", "Summary"), ("trace", "Full\nattempt")]  # fmt: skip
    fig, ax = plt.subplots(figsize=(2.85, 2.55))  # the tight box (legend, y label) is then one column wide
    fig.subplots_adjust(left=0.165, right=0.985, top=0.875, bottom=0.16)
    ax.spines["left"].set_visible(True)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for pool in ("nonthinking", "thinking"):
        xs = [i for i, (c, _) in enumerate(conditions) if pool == "thinking" or c != "final"]
        keep = [ci(n, f"restatement.kept.{pool}.{conditions[i][0]}") for i in xs]
        repeat = [ci(n, f"restatement.repeat.{pool}.{conditions[i][0]}") for i in xs]
        for series, color in ((keep, CORRECT), (repeat, EARLIER_WRONG)):
            est = [s[0] for s in series]
            if pool == "thinking":
                ax.fill_between(xs, [s[1] for s in series], [s[2] for s in series], color=color, alpha=0.16,
                                linewidth=0, zorder=1)  # fmt: skip
                ax.plot(xs, est, color=color, linewidth=1.6, marker="o", markersize=4.0, markeredgecolor="white",
                        markeredgewidth=0.5, zorder=3)  # fmt: skip
            else:  # only between neighbouring measured conditions, so no value is implied where none exists
                for k in range(len(xs) - 1):
                    if xs[k + 1] - xs[k] == 1:
                        ax.plot(xs[k : k + 2], est[k : k + 2], color=color, linewidth=0.9,
                                linestyle=(0, (2.5, 1.6)), alpha=0.8, zorder=2)  # fmt: skip
                ax.plot(xs, est, "o", markersize=3.0, markerfacecolor="white", markeredgecolor=color,
                        markeredgewidth=0.8, alpha=0.9, zorder=2.5)  # fmt: skip
        if pool == "thinking":  # the thinking values as two rows of numbers along the bottom
            for x, k, r in zip(xs, keep, repeat, strict=True):
                ax.text(x, 37.0, f"{k[0]:.0f}", ha="center", va="center", fontsize=FS2, color=CORRECT,
                        fontweight="bold")  # fmt: skip
                ax.text(x, 30.3, f"{r[0]:.0f}", ha="center", va="center", fontsize=FS2, color=EARLIER_WRONG,
                        fontweight="bold")  # fmt: skip
    ax.text(1.55, 89.5, "Correct attempts", fontsize=FS2, color=CORRECT, va="center", ha="center",
            fontweight="bold")  # fmt: skip
    ax.text(2.6, 62.5, "Wrong attempts", fontsize=FS2, color=EARLIER_WRONG, va="center", ha="center",
            fontweight="bold")  # fmt: skip
    handles = [plt.Line2D([], [], color=INK2, linewidth=1.5, marker="o", markersize=3.4,
                          label="thinking (95% band)"),
               plt.Line2D([], [], color=INK2, linewidth=0.9, linestyle=(0, (2.5, 1.6)), marker="o", markersize=3.0,
                          markerfacecolor="white", label="non-thinking")]  # fmt: skip
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.555, 1.0), ncol=2, fontsize=FS2,
               handlelength=1.5, handletextpad=0.35, columnspacing=1.0, borderaxespad=0.1)  # fmt: skip
    ax.set_xticks(range(len(conditions)), [label for _, label in conditions], fontsize=FS2, linespacing=0.95)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.4, len(conditions) - 0.6)
    ax.set_ylim(27, 104)
    ax.axhspan(27, 40.2, color="white", zorder=1.5)  # keeps the number rows clear of the grid
    ax.set_yticks([40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=FS2)
    ax.set_ylabel("Retries giving the earlier\nanswer again (%)", fontsize=FS2, linespacing=0.95)
    return fig


def dumbbell(ax, x, before, after, change):
    """One condition without (open dot) and with the note (filled dot), joined by a grey bar; the change in bold
    beyond the filled dot."""
    ax.plot([x, x], [before, after], color="#cfcec9", linewidth=5.2, solid_capstyle="butt", zorder=1)
    ax.plot([x], [before], "o", markersize=5.0, markerfacecolor="white", markeredgecolor=CORRECT,
            markeredgewidth=1.1, zorder=3)  # fmt: skip
    ax.plot(
        [x],
        [after],
        "o",
        markersize=5.0,
        color=CORRECT,
        markeredgecolor="white",
        markeredgewidth=0.5,
        zorder=3,
    )
    up = after > before
    ax.text(x, after + (2.1 if up else -2.1), minus(f"{change:+.1f}"), ha="center", va="bottom" if up else "top",
            fontsize=FS, fontweight="bold", color=INK)  # fmt: skip


def fig_note(n: pd.DataFrame, plt):
    """Figure "note": fix rates without and with the note (thinking); the printed change is the paired note effect,
    the bracket the central comparison."""
    contents = [("answer", "Answer\nonly"), ("final", "Final\nresponse"), ("summary", "Summary"),
                ("trace", "Full\nattempt")]  # fmt: skip
    fix = n.estimate
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    fig.subplots_adjust(left=0.10, right=0.985, top=0.79, bottom=0.2)
    ax.spines["left"].set_visible(True)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.axhline(fix["note.fresh"], color=INK2, linewidth=0.7, linestyle=(0, (1.2, 1.4)), zorder=0.5)
    ax.text(0.5, fix["note.fresh"] + 0.8, "fresh retry", fontsize=FS, color=INK, va="bottom", ha="center")
    for i, (c, _) in enumerate(contents):
        dumbbell(ax, i, fix[f"note.{c}"], fix[f"note.{c}_verdict"], fix[f"note.effect.{c}"])
    ax.set_xticks(range(len(contents)), [label for _, label in contents], fontsize=FS, linespacing=0.95)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.45, 3.6)
    ax.set_ylim(0, 33)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_title("Fix rate on wrong attempts (%)", fontsize=FS, loc="left", pad=4, color=INK)
    # the central comparison: a bracket between the final response + note and the full attempt + note
    p2, lo, hi = ci(n, "central.pooled")
    top, bottom, xb = fix["note.final_verdict"], fix["note.trace_verdict"], 3.45
    for xs, y in (
        ([1.12, 1.66], top),
        ([2.34, xb], top),
        ([3.12, xb], bottom),
    ):  # a gap at the summary's label
        ax.plot(xs, [y, y], color=INK2, linewidth=0.5, linestyle=(0, (1, 1.3)), zorder=0.8)
    ax.plot([xb - 0.05, xb, xb, xb - 0.05], [top, top, bottom, bottom], color=INK2, linewidth=0.7, zorder=2,
            solid_capstyle="butt")  # fmt: skip
    ax.text(
        xb - 0.07,
        24.6,
        minus(f"{p2:.1f}"),
        fontsize=FS,
        fontweight="bold",
        color=INK,
        ha="right",
        va="center",
    )
    ax.text(xb - 0.07, 21.4, minus(f"[{lo:.1f}, {hi:.1f}]"), fontsize=FS, color=INK, ha="right", va="center")
    handles = [plt.Line2D([], [], marker="o", linewidth=0, markersize=4.6, markerfacecolor="white",
                          markeredgecolor=INK2, markeredgewidth=1.0, label="without the note"),
               plt.Line2D([], [], marker="o", linewidth=0, markersize=4.6, color=INK2, label="with the note")]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.875), ncol=2, fontsize=FS,
               handletextpad=0.2, columnspacing=1.2)  # fmt: skip
    return fig


def fig_central(n: pd.DataFrame, plt):
    """Figure "central": the central comparison with the attempt pasted (pooled, by model, the larger models, by
    task family) and kept in the chat history (pooled, by model, the larger models); the band is the pooled pasted
    95% interval."""
    by_model = [("Qwen3.5-9B", "qwen9"), ("Gemma-4-26B-A4B", "gemma"), ("gpt-oss-20b", "gptoss20"),
                ("Olmo-3-7B-Think", "olmo")]  # fmt: skip
    parts = [
        ("Attempt pasted into the prompt", [
            [("All four models pooled", "central.pooled")],
            [(label, f"central.{short}") for label, short in by_model],
            [("Qwen3.5-27B (larger)", "central.qwen27_six"), ("gpt-oss-120b (larger)", "central.gptoss120")],
            [("Math", "central.math"), ("Multiple choice", "central.MC"), ("Puzzles", "central.puzzle")],
        ]),
        ("Attempt kept in the chat history", [
            [("Three models pooled", "central.chat_pooled")],
            [(label, f"central.chat_{short}") for label, short in by_model if short != "gemma"],
            [("Qwen3.5-27B (larger)", "chat_larger.qwen27"), ("gpt-oss-120b (larger)", "chat_larger.gptoss120")],
        ]),
    ]  # fmt: skip
    labels, values, ys, heads, y = [], [], [], [], 0.0
    for head, groups in parts:
        heads.append((y, head))
        y += 1.0
        for gi, items in enumerate(groups):
            y += 0.35 if gi else 0.0  # a gap between groups instead of a heading
            for label, key in items:
                labels.append(label)
                values.append(ci(n, key))
                ys.append(y)
                y += 1.0
        y += 0.45
    height = 0.150 * y + 0.55
    fig, ax = plt.subplots(figsize=(COL_W, height))
    fig.subplots_adjust(left=0.47, right=0.975, top=0.995, bottom=0.52 / height)
    ax.set_xlim(-37, 8)
    ax.set_xticks([-30, -20, -10, 0])
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Change in fix rate from adding\nthe reasoning (percentage points)")
    sep = heads[1][0] - 0.75  # the line between the pasted and the chat-history panels
    # the band covers the pasted panel only, so it is not read as the chat-history reference
    ax.fill_betweenx(
        [-0.6, sep], values[0][1], values[0][2], color=CORRECT, alpha=0.10, linewidth=0, zorder=0.5
    )
    ax.axvline(0, color=INK2, linewidth=0.7, zorder=1)
    for yy, v in zip(ys, values, strict=True):
        dot(ax, yy, *v, CORRECT)
    ax.set_yticks(ys, labels, fontsize=FS)
    tr = matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData)
    for yy, head in heads:
        ax.text(
            0.005, yy, head, transform=tr, ha="left", va="center", fontweight="bold", color=INK, fontsize=FS
        )
    ax.plot([0.0, 1.0], [sep, sep], transform=tr, color=GRID, linewidth=0.8, clip_on=False)
    ax.set_ylim(y - 0.6, -0.6)
    return fig


def fig_what_pulls(n: pd.DataFrame, plt):
    """Figure "what pulls": fix rate with the note by the text shown before the final response (thinking)."""
    groups = [
        ("No reasoning text", [("none", "none"), ("unrelated text", "unrelated")]),
        ("With reasoning text", [("own, first half", "first_half"), ("own, second half", "second_half"),
                                 ("another problem's", "other_problem"), ("own, in full", "own_full")]),
    ]  # fmt: skip
    heads, bars, y = [], [], 0.0  # one row per header and per bar, counted from the top
    for head, members in groups:
        heads.append((y, head))
        y += 1
        for label, key in members:
            bars.append((y, label, ci(n, f"what_pulls.{key}")))
            y += 1
        y += 0.25  # a little air between the groups
    fig, ax = plt.subplots(figsize=(COL_W, 1.93))
    fig.subplots_adjust(left=0.32, right=0.985, top=0.99, bottom=0.17)
    ax.spines["left"].set_visible(True)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for yy, _, (est, lo, hi) in bars:
        ax.barh(yy, est, height=0.62, color=CORRECT, zorder=2)
        ax.plot([lo, hi], [yy, yy], color=INK, linewidth=0.7, zorder=3)
        ax.text(0.6, yy, f"{est:.1f}", ha="left", va="center", fontsize=FS, color="white", fontweight="bold",
                zorder=4)  # fmt: skip
    for yy, head in heads:
        ax.text(0.3, yy, head, ha="left", va="center", fontsize=FS, fontweight="bold", color=INK)
    fresh = n.loc["what_pulls.fresh", "estimate"]
    ax.axvline(fresh, color=INK2, linewidth=0.7, linestyle=(0, (1.2, 1.4)), zorder=2.5)
    ax.text(fresh + 0.5, heads[0][0], "fresh retry", fontsize=FS, color=INK, ha="left", va="center")
    ax.set_yticks([yy for yy, _, _ in bars], [label for _, label, _ in bars])
    ax.set_ylim(y - 0.25 - 0.55, -0.6)  # top row first
    ax.set_xlim(0, 33)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("Fix rate with the note (%)", labelpad=2)
    return fig


def fig_frontier(n: pd.DataFrame, plt):
    """Figure "frontier": wrong attempts fixed under a true note against correct attempts kept under a false note,
    per retry prompt (thinking; grey: each setting), with lines of equal accuracy for three shares q."""
    prompts = ["fresh", "note_only", "answer_note", "final_note", "full_note"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.55))
    ax.spines["left"].set_visible(True)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in THINKING:
        for name in prompts:
            x, y = (n.loc[f"frontier.{SHORT[s]}.{name}.{k}", "estimate"] for k in ("fix", "kept"))
            ax.plot(x, y, "o", ms=2.4, color=MUTED, alpha=0.55, zorder=2, markeredgewidth=0)
    color = {"final_note": CORRECT, "full_note": EARLIER_WRONG}
    points = {}
    for name in prompts + ["summary_note"]:
        (x, xlo, xhi), (y, ylo, yhi) = (ci(n, f"policy.thinking.{name}.{k}") for k in ("fixed", "kept"))
        points[name] = (x, y)
        marker, c = ("D", SUMMARY_DOT) if name == "summary_note" else ("o", color.get(name, INK2))
        ax.errorbar(x, y, xerr=[[x - xlo], [xhi - x]], yerr=[[y - ylo], [yhi - y]], fmt=marker,
                    ms=4.2 if name == "summary_note" else 4.6, color=c, elinewidth=0.8, capsize=0, zorder=4)  # fmt: skip
    # labels placed in empty regions, so that no label sits on a point, an interval or a line of equal accuracy
    labels = {"full_note": ("Full attempt\n+ note", (8.3, 83.2), "center", False),
              "final_note": ("Final response\n+ note", (28.6, 89.2), "left", False),
              "answer_note": ("Answer only + note", (22.6, 65.3), "right", False),
              "note_only": ("Fresh retry,\nnote only", (14.5, 74.0), "center", True)}  # fmt: skip
    for name, (text, (lx, ly), ha, leader) in labels.items():
        px, py = points[name]
        if leader:
            ax.plot([lx + 1.5, px - 0.4], [ly + 2.6, py - 1.2], color=INK2, linewidth=0.5, zorder=3)
        ax.text(lx, ly, text, fontsize=FS, color=INK, va="center", ha=ha, linespacing=0.95)
    sx, sy = points["summary_note"]
    ax.text(sx + 0.9, sy - 3.8, "Summary\n+ note", fontsize=FS, color=INK, va="top", ha="left", linespacing=0.95,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4), zorder=3.6)  # fmt: skip
    fx, fy = points["final_note"]
    for q, style in ((0.25, ":"), (0.5, "--"), (0.75, "-.")):
        level = (1 - q) * fx + q * fy  # Eq. 2: the accuracy of the final response + note at this q
        ax.plot(
            [0, 45], [(level - (1 - q) * x) / q for x in (0, 45)], style, color=MUTED, linewidth=0.8, zorder=1
        )
        x_floor = (level - q * 52) / (1 - q)
        xl, yl = (x_floor, 52) if x_floor < 44 else (44, (level - (1 - q) * 44) / q)
        ax.text(xl - 0.5, yl + 3.6, f"$q$ = {int(100 * q)}%", fontsize=FS, color=INK, ha="right",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=3.5)  # fmt: skip
    ax.set_xlim(0, 45)
    ax.set_ylim(50, 101)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Wrong attempts fixed, true note (%)")
    ax.set_ylabel("Correct attempts kept, false note (%)")
    return fig


def shaded(n: pd.DataFrame, name: str) -> str:
    """A cell of extra breaks: bold where the 95% interval excludes zero, shaded by size."""
    est, lo, hi = ci(n, name)
    number_ = f"\\mathbf{{{est:+.1f}}}" if lo > 0 or hi < 0 else f"{est:+.1f}"
    shade = f"\\cellcolor{{harm!{min(70, round(1.5 * est))}}}" if est > 2 else ""
    return f"{shade}${number_}$"


NOTE_COLUMNS = ["note_only", "answer_note", "final_note", "full_note"]


def table_false_note(n: pd.DataFrame) -> list[str]:
    """Table "false note": breaks of a fresh retry on the false-note attempts, and each condition's extra breaks
    with the false note, by task family; bold where the 95% interval excludes zero."""
    groups = [("Thinking", "thinking", [("all", "All tasks"), ("MC", "Multiple choice"), ("math", "Math"),
                                        ("puzzle", "Puzzles")]),
              ("Non-thinking", "nonthinking", [("all", "All tasks")])]  # fmt: skip
    lines = []
    for head, pool, families in groups:
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{head}}}}} \\\\")
        for family, label in families:
            cells = [shaded(n, f"false_note.{pool}.{family}.{c}.break") if pool == "thinking" or c != "final_note"
                     else "--" for c in NOTE_COLUMNS]  # fmt: skip
            fresh = n.loc[f"false_note.{pool}.{family}.fresh", "estimate"]
            lines.append(f"\\hspace{{0.6em}}{label} & {fresh:.1f} & " + " & ".join(cells) + " \\\\")
    return ["\\setlength{\\tabcolsep}{2pt}",
            "\\begin{tabular*}{\\columnwidth}{@{}l@{\\extracolsep{\\fill}}rrrrr@{}}",
            "\\toprule",
            " & Fresh & Note & Answer & Final & Full \\\\",
            " & retry & only & only & response & attempt \\\\",
            " & & & + note & + note & + note \\\\",
            "\\cmidrule(r){2-2}\\cmidrule(l){3-6}",
            " & \\scriptsize breaks (\\%) & \\multicolumn{4}{c}{\\scriptsize extra breaks (points)} \\\\",
            "\\midrule", *lines, "\\bottomrule", "\\end{tabular*}"]  # fmt: skip


MODEL_NAMES = {"qwen35_9b": "Qwen3.5-9B", "gemma4_26b": "Gemma-4-26B-A4B", "gptoss_20b": "gpt-oss-20b",
               "olmo3_7b_think": "Olmo-3-7B-Think", "olmo3_7b_instruct": "Olmo-3-7B-Instruct"}  # fmt: skip


def table_false_note_by_setting(n: pd.DataFrame) -> list[str]:
    """Table "false note by setting": each condition's extra breaks with the false note, per setting."""
    lines = []
    for head, settings in (("Thinking", THINKING), ("Non-thinking", NONTHINKING)):
        lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{head}}}}} \\\\")
        for s in settings:
            cells = [shaded(n, f"false_note.{SETTING_NAMES[s]}.{c}") if s in THINKING or c != "final_note" else "--"
                     for c in NOTE_COLUMNS]  # fmt: skip
            lines.append(f"\\hspace{{0.6em}}{MODEL_NAMES[s.split('.')[0]]} & " + " & ".join(cells) + " \\\\")
    return ["\\setlength{\\tabcolsep}{2pt}",
            "\\begin{tabular*}{\\columnwidth}{@{}l@{\\extracolsep{\\fill}}rrrr@{}}",
            "\\toprule",
            " & Note & Answer & Final & Full \\\\",
            " & only & only & response & attempt \\\\",
            " & & + note & + note & + note \\\\",
            "\\midrule", *lines, "\\bottomrule", "\\end{tabular*}"]  # fmt: skip


def table_adoption(n: pd.DataFrame) -> list[str]:
    """Table "adoption": how often a retry without the note gives an answer it was shown, how often a fresh retry
    gives it anyway, and the lift (thinking). The own full attempt's answer is the own answer."""
    rows_ = [("Its own answer", "own_answer", "own_answer"), ("Its own full attempt", "own_full", "own_answer"),
             ("A different wrong answer", "different_wrong", "different_wrong"),
             ("Another model's full attempt", "other_model", "other_model")]  # fmt: skip
    lines = []
    for label, shown, fresh in rows_:
        est, lo, hi = ci(n, f"adoption.{shown}.lift")
        gives, anyway = n.loc[f"adoption.{shown}", "estimate"], n.loc[f"adoption.{fresh}.fresh", "estimate"]
        lines.append(f"{label} & {gives:.1f} & {anyway:.1f} & ${est:+.1f}$ & "
                     f"{{\\scriptsize[${lo:.1f}$, ${hi:.1f}$]}} \\\\")  # fmt: skip
    return ["\\setlength{\\tabcolsep}{1.5pt}",
            "\\begin{tabular*}{\\columnwidth}{@{}l@{\\extracolsep{\\fill}}rrrl@{}}", "\\toprule",
            " & Gives & Fresh & & 95\\% \\\\",
            "The retry sees & answer & retry & Lift & interval \\\\", "\\midrule", *lines,
            "\\bottomrule", "\\end{tabular*}"]  # fmt: skip


def table_policy(n: pd.DataFrame) -> list[str]:
    """Table "policy": wrong attempts fixed (q = 0), correct attempts kept (q = 1), and retries correct when one in
    four or one in two of the attempts judged incorrect is correct (Eq. 2; thinking)."""
    names = [("Fresh retry", "fresh"), ("Note only", "note_only"), ("Answer only + note", "answer_note"),
             ("Final response + note", "final_note"), ("Summary + note", "summary_note"),
             ("Full attempt + note", "full_note")]  # fmt: skip
    lines = [f"{label} & " + " & ".join(f"{n.loc[f'policy.thinking.{name}.{column}', 'estimate']:.1f}"
                                         for column in SHARES) + " \\\\"
             for label, name in names]  # fmt: skip
    return ["\\setlength{\\tabcolsep}{1.5pt}",
            "\\begin{tabular*}{\\columnwidth}{@{}l@{\\extracolsep{\\fill}}rr"
            ">{\\raggedleft\\arraybackslash}p{34pt}>{\\raggedleft\\arraybackslash}p{34pt}@{}}", "\\toprule",
            " & Wrong & Correct & \\multicolumn{2}{c}{Rejected but correct} \\\\", "\\cmidrule(l){4-5}",
            "The retry sees & fixed & kept & 1 in 4 & 1 in 2 \\\\", "\\midrule", *lines,
            "\\bottomrule", "\\end{tabular*}"]  # fmt: skip


def table_retry_rules(n: pd.DataFrame) -> list[str]:
    """Table "retry rules": one or two retries per wrong attempt (thinking); a second retry after one that repeats
    needs no verifier, after a wrong one a verifier that knows the answer."""
    rules = [("one retry", "one"), ("a second if the first repeats", "after_repeat"),
             ("a second if the first is wrong$^\\ast$", "after_wrong")]  # fmt: skip
    lines = []
    for head, prompt in (("Fresh retry", "fresh"), ("Final response + note", "final_note")):
        lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{head}}}}} \\\\")
        for label, rule in rules:
            if prompt == "final_note" and rule == "after_repeat":
                continue  # not part of the comparison in the text
            est, lo, hi = ci(n, f"retry_rules.{prompt}.{rule}")
            tokens = n.loc[f"retry_rules.{prompt}.{rule}.tokens", "estimate"]  # thousands
            lines.append(f"\\hspace{{0.6em}}{label} & {est:.1f} & {{\\scriptsize[{lo:.1f}, {hi:.1f}]}} & "
                         f"{tokens:.1f}K \\\\")  # fmt: skip
    return ["\\setlength{\\tabcolsep}{1.5pt}",
            "\\begin{tabular*}{\\columnwidth}{@{}l@{\\extracolsep{\\fill}}rlr@{}}", "\\toprule",
            " & Fixed & 95\\% & Output \\\\",
            "Retry rule & (\\%) & interval & tokens \\\\", "\\midrule", *lines, "\\bottomrule", "\\end{tabular*}"]  # fmt: skip


def table_by_setting(n: pd.DataFrame) -> list[str]:
    """Table "by setting": the five main comparisons pooled (with 95% intervals) and per setting, task family and
    scale-check setting; a dagger where the 95% interval covers zero."""

    def cells(scope: str) -> list[str]:
        out = []
        for label in MAIN:
            name = f"by_setting.{scope}.{label}"
            if name not in n.index:
                out.append("---")
                continue
            est, lo, hi = ci(n, name)
            out.append(f"${est:+.1f}$" + ("$^\\dagger$" if lo <= 0 <= hi else ""))
        return out

    families = [("Math", "math"), ("Multiple choice", "MC"), ("Puzzles", "puzzle")]
    blocks = [
        ("Thinking settings", [(MODEL_NAMES[s.split(".")[0]], s) for s in THINKING]),
        ("Non-thinking settings", [(MODEL_NAMES[s.split(".")[0]], s) for s in NONTHINKING]),
        ("Task families, thinking", [(label, f"family.thinking.{f}") for label, f in families]),
        ("Task families, non-thinking", [(label, f"family.nonthinking.{f}") for label, f in families]),
        ("Scale check", [("Qwen3.5-27B, thinking", "qwen35_27b.think"),
                         ("Qwen3.5-27B, non-thinking", "qwen35_27b.nothink"), ("gpt-oss-120b", "gptoss_120b.high")]),
    ]  # fmt: skip
    lines = ["\\multicolumn{6}{@{}l}{\\textit{Pooled}} \\\\"]
    for label, pool in (("Thinking (4 settings)", "thinking"), ("Non-thinking (3 settings)", "nonthinking")):
        lines.append(f"\\quad {label} & " + " & ".join(cells(f"pooled:{pool}")) + " \\\\")
        intervals = []
        for k in MAIN:
            name = f"by_setting.pooled:{pool}.{k}"
            intervals.append(f"\\scriptsize[${n.loc[name, 'lo95']:+.1f}$, ${n.loc[name, 'hi95']:+.1f}$]"
                             if name in n.index else "")  # fmt: skip
        lines.append(" & " + " & ".join(intervals) + " \\\\")
    for head, items in blocks:
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{head}}}}} \\\\")
        lines += [f"\\quad {label} & " + " & ".join(cells(scope)) + " \\\\" for label, scope in items]
    return ["\\setlength{\\tabcolsep}{5pt}", "\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
            " & Fix: full attempt & Break: full attempt & Fix: full att.\\ + note & Break: full attempt"
            " & Fix: full att.\\ + note \\\\",
            " & $-$ fresh retry & $-$ fresh retry & $-$ final resp.\\ + note & $-$ final response"
            " & $-$ note only \\\\", "\\midrule", *lines, "\\bottomrule", "\\end{tabular}"]  # fmt: skip


FIGURES = {"fig_restatement": fig_restatement, "fig_note": fig_note, "fig_central": fig_central,
           "fig_what_pulls": fig_what_pulls, "fig_frontier": fig_frontier}  # fmt: skip
TABLES = {"false_note": table_false_note, "false_note_by_setting": table_false_note_by_setting,
          "adoption": table_adoption, "policy": table_policy, "retry_rules": table_retry_rules,
          "registered_by_setting": table_by_setting}  # fmt: skip


def render(n: pd.DataFrame, out: Path) -> None:
    """Writes the figures (PDF) and the generated tables (LaTeX; colortbl and the colour harm for the false-note
    tables) under `out`."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, draw in FIGURES.items():
            fig = draw(n, plt)
            fig.savefig(out / "figures" / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)
    for name, lines in TABLES.items():
        (out / "tables" / f"{name}.tex").write_text("\n".join(lines(n)) + "\n")


def numbers(retries: pd.DataFrame, first: pd.DataFrame, attempts: pd.DataFrame) -> pd.DataFrame:
    parts = (central, restatement, note, what_pulls, by_setting, section_4_1, section_4_2)
    parts += (policy, retry_rules, appendix_e, frontier, weightings, experiments)
    parts += (false_note, true_and_false_note, wording, chat_breaks, reweighted)
    parts += (chat_larger, controls, feedback, more_retries, strata, window_cuts, chat_lengths, placement)
    rows = [row for compute in parts for row in compute(retries)]
    rows += verifiers(retries, first, attempts) + checks(retries, first, attempts)
    parts = (adoption, other_problem_checks, half_checks, summary_checks, edits, grading_misses)
    rows += [row for compute in parts for row in compute(retries, attempts)]
    rows += drag(retries) + review_instruction(retries) + unrelated_details(retries)
    rows += study_set(first, attempts) + benchmarks(first) + counts(retries, first, attempts)
    table = pd.DataFrame(rows).set_index("name")
    return pd.concat([table, pd.DataFrame(derived(table)).set_index("name")])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    tables = (pd.read_parquet(DATA / f"{name}.parquet") for name in ("retries", "first_attempts", "attempts"))
    table = numbers(*tables)
    table.to_csv(args.out / "numbers.csv")
    render(table, args.out)
    print(f"{len(table)} numbers, {len(FIGURES)} figures and {len(TABLES)} tables -> {args.out}")


if __name__ == "__main__":
    main()
