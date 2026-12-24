"""The numbers of the paper's appendix and its Figure 8, from the released tables in data/release.

    python scripts/appendix.py [--out results]

runs on a CPU in about 15 seconds and writes figures/fig_frontier.pdf (Figure 8) and appendix_numbers.csv, with the
columns of scripts/paper.py's numbers.csv. The first part of a number's name says where it belongs:

    Appendix A    study_set (Table 8), counts, grading_miss, weightings (also Table 10)
    Appendix B    checks (Table 10), split, chat_lengths, placement, window (Table 9 comes from scripts/paper.py)
    Appendix C    floor and e32 (unrelated text), e22 (another problem's reasoning), masking, edits,
                  adoption (Table 11), drag, review
    Appendix D    false_note.<setting> (Table 12), wording, true_false, counting (Table 13), reweighted
    Appendix E    frontier (Figure 8), retry_rules (Table 14), caps, appE, summary
    Appendix F    verifier (Table 15), strata (Table 16), rounds, feedback

experiments counts the attempts behind the comparisons of Appendices B and C. A name that ends in "every attempt once"
holds a result under that weighting instead of the attempt weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper import (
    CHAT,
    CHAT_SETTINGS,
    COL_W,
    CORRECT,
    EARLIER_WRONG,
    FALSE_NOTE,
    FAMILIES,
    FS,
    GRID,
    INK,
    INK2,
    LARGER_CHAT,
    MAIN,
    MUTED,
    NO_FINAL,
    NONTHINKING,
    POLICIES,
    POOLS,
    SEVEN,
    SHORT,
    THINKING,
    WITH_FINAL,
    WITHOUT_GEMMA,
    attempt_mean,
    by_setting,
    central,
    chat_breaks,
    ci,
    controls,
    crossover,
    draw,
    false_note,
    false_note_sample,
    kept,
    mean_tokens,
    number,
    part,
    percent,
    policy,
    policy_rates,
    released,
    right_after_leaving,
    wrong_attempts,
    wrong_thinking,
)
from retry_prompt.policy import accuracy, fixed_by_round, two_retries, vote_rejects
from retry_prompt.rates import (
    bootstrap,
    budget_of_full,
    capped,
    compared,
    draws,
    equal_budgets,
    estimate,
    interval,
    resample,
    reweighted_to,
    with_replacements,
)

# ---- Appendix A: what was run, sampled and measured -------------------------------------------------------------
COMPARISONS = {  # stored run and condition of each comparison counted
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
    """How many wrong attempts each comparison retried (and correct ones, for the chat history without the note)."""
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


def excluded(first: pd.DataFrame) -> pd.Series:
    """Per setting and problem: whether the problem is left out, because more than a quarter of the setting's first
    attempts at it were cut off (Appendix A.5)."""
    return first.groupby(["setting", "problem_id"]).truncated.mean() > 0.25


def study_set(first: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Table 8: per setting, the study problems left out, the accuracy of the first attempts, the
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


def budget_below_cap(retries: pd.DataFrame) -> list[dict]:
    """Appendix A.5: with thinking, the share of retries whose prompt leaves less room in the context window than
    the output cap, the smallest and largest over settings and conditions with any."""
    thinking = part(retries, "carry_core")
    below = (thinking.max_model_len - thinking.n_prompt_tokens) < thinking.max_tokens
    share = 100 * below.groupby([thinking.setting, thinking.condition_shown]).mean()
    return [{"name": "counts.budget_below_cap.min", "estimate": share[share > 0].min()},
            {"name": "counts.budget_below_cap.max", "estimate": share.max()}]  # fmt: skip


def no_summary(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Appendices A.5 and E: the attempts of both pools for which the summary call gave no summary."""
    core = part(retries, "carry_core", SEVEN)
    seven = attempts[attempts.setting.isin(SEVEN) & (attempts.correct == attempts.correct_at_selection)]
    missing = seven[~seven.attempt_id.isin(core[core.condition_shown == "summary"].attempt_id)]
    return [{"name": "counts.no_summary", "estimate": len(missing)},
            {"name": "counts.no_summary.olmo", "estimate": (missing.setting == "olmo3_7b_think.think").sum()},
            {"name": "counts.attempts.seven", "estimate": len(seven)}]  # fmt: skip


def grading_misses(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Appendix A.6: the wrong attempts whose answer is in fact correct, and the main comparisons without them."""
    wrong = wrong_thinking(attempts)
    missed = wrong[wrong.grading_miss.fillna(False).astype(bool)]
    gptoss_math = wrong[(wrong.setting == "gptoss_20b.high") & (wrong.family == "math")]
    rows = [{"name": "grading_miss.attempts", "estimate": len(missed)},
            {"name": "grading_miss.gptoss20_math", "estimate": gptoss_math.grading_miss.fillna(False).sum()},
            {"name": "grading_miss.gptoss20_math.wrong", "estimate": len(gptoss_math)}]  # fmt: skip
    core = part(retries, "carry_core")
    left = core[~core.attempt_id.isin(missed.attempt_id)]
    return rows + [number(f"grading_miss.left_out.{label}", left, *MAIN[label]) for label in MAIN]


READ_DIFFERENTLY = [  # when every attempt counts once (Appendix A.7; also Sections 4.1, 4.3 and Appendices B, D)
    "central.chat_gptoss20", "controls.other_family.minus_own", "false_note.thinking.MC.full_note.break",
    "false_note.registered.final_note", "chat_breaks.registered", "chat_breaks.continued",
    "by_setting.qwen35_9b.think.P4", "by_setting.qwen35_27b.think.P4", "window.gptoss_20b.high.expected",
]  # fmt: skip


def weightings(retries: pd.DataFrame) -> list[dict]:
    """Appendix A.7 and Table 10: the central comparison and the full attempt without the note under the other
    two weightings, and the results that read differently when every attempt counts once."""
    rows = []
    for pool, labels in (("thinking", ("P1a", "P2")), ("nonthinking", ("P1a",))):
        core = part(retries, "carry_core", POOLS[pool])
        for label in labels:
            for w in ("every attempt once", "every setting once"):
                rows.append(number(f"weightings.{pool}.{label}.{w}", core, *MAIN[label], weighting=w))
    once = retries.assign(attempt_weight=1.0)
    parts = (central, controls, false_note, chat_breaks, by_setting, window_cuts)
    results = [r for compute in parts for r in compute(once) if r["name"] in READ_DIFFERENTLY]
    return rows + [{**r, "name": f"{r['name']}.every attempt once"} for r in results]


# ---- Appendix B: robustness of the central comparison -----------------------------------------------------------
# the scale check: each smaller setting and the larger model of its family
SCALE_PAIRS = {"gptoss_20b.high": "gptoss_120b.high", "qwen35_9b.think": "qwen35_27b.think"}
# the settings whose cut-off retries ran again with a larger context or were continued (E19b)
LARGER_CONTEXT = ["qwen35_9b.think", "gemma4_26b.think", "gptoss_20b.high"]


def checks(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Table 10: the central comparison with equal or larger output budgets, other wordings, by whether the
    reasoning names the correct answer, with no answer counted as missing, and after continued retries (the
    weightings are in `weightings`, the equal-budget estimate in Section 4.1)."""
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
    return rows + [{"name": "checks.continued.retries", "estimate": len(close)},
                   {"name": "checks.continued.core", "estimate": close.replaces_source.eq("carry_core").sum()},
                   {"name": "checks.continued.answered", "estimate": close.outcome.ne("none").sum()}]  # fmt: skip


def scale_checks(retries: pd.DataFrame, first: pd.DataFrame) -> list[dict]:
    """Table 10 and Appendix B, the two sizes of a model: the central comparison of the smaller setting on the
    scale check's problems; at both sizes on the problems that both got wrong, pasted and in the chat history (six
    retries per attempt at Qwen3.5-27B); and the note's effect with the reasoning shown."""
    rows = []
    for small, large in SCALE_PAIRS.items():
        one, name = part(retries, "carry_core", [small]), f"checks.scale.{SHORT[small]}"
        larger = part(retries, ["carry_core", "stageC/E25"], [large])
        chat = part(retries, "stageC/E20", [small]), part(retries, "stageD/E20scale/E20", [large])
        ran = first.problem_id[first.setting == large]
        on_shared = one[one.problem_id.isin(wrong_attempts(larger).problem_id)]
        rows += [number(f"{name}.scale_problems", one[one.problem_id.isin(ran)], *MAIN["P2"]),
                 number(f"{name}.shared.note_effect", on_shared, "fix", "trace_verdict", "trace")]  # fmt: skip
        rows += both_sizes(f"{name}.shared", one, larger, MAIN["P2"])
        rows += both_sizes(f"{name}.chat", *chat, CHAT)
    larger_model = part(retries, "carry_core", ["gptoss_120b.high"])
    return rows + [
        number("checks.scale.gptoss120.note_effect", larger_model, "fix", "trace_verdict", "trace")
    ]


def both_sizes(name: str, smaller: pd.DataFrame, larger: pd.DataFrame, comparison: tuple) -> list[dict]:
    """A comparison at the smaller and at the larger size of a model, and the larger minus the smaller, on the
    problems that both got wrong and drawn over them."""
    rate, condition, minus = comparison
    shared = set(wrong_attempts(smaller).problem_id) & set(wrong_attempts(larger).problem_id)
    universe = pd.Index(sorted(shared))
    (x, xs), (y, ys) = (
        draws(r[r.problem_id.isin(shared)], rate, condition, universe, minus=minus) for r in (smaller, larger)
    )
    return [percent(name, interval(x, xs)), percent(f"{name}.larger", interval(y, ys)),
            percent(f"{name}.larger_minus_smaller", interval(y - x, ys - xs))]  # fmt: skip


def names_correct(core: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Table 10: the central comparison on the attempts whose reasoning names the correct answer and on the
    others, where the matching rule can tell, and the difference between the two (drawn over the problems of the
    wrong attempts)."""
    told = wrong_thinking(attempts).dropna(subset=["reasoning_names_correct"])
    names = told.reasoning_names_correct.astype(bool)
    universe = pd.Index(sorted(set(wrong_attempts(core).problem_id)))
    share = 100 * np.average(names, weights=told.attempt_weight)
    rate, condition, minus = MAIN["P2"]
    (yes, yeses), (no, nos) = (
        draws(core[core.attempt_id.isin(told.attempt_id[group])], rate, condition, universe, minus=minus)
        for group in (names, ~names)
    )
    return [{"name": "checks.names_correct.share", "estimate": share},
            percent("checks.names_correct.names", interval(yes, yeses)),
            percent("checks.names_correct.not", interval(no, nos)),
            percent("checks.names_correct.difference", interval(yes - no, yeses - nos))]  # fmt: skip


def no_answer_missing(retries: pd.DataFrame) -> list[dict]:
    """Table 10: the central comparison with retries that give no answer left out instead of counted as not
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


def split(retries: pd.DataFrame) -> list[dict]:
    """Appendix B, "Two parts of the cost": a fix rate is (1 - repeat rate) x the share of the retries leaving the
    shown answer that are correct, so the points the full attempt + note loses against the final response + note
    split into more repeats and less accurate retries. The split depends on whose accuracy weighs the repeats: the
    final response + note's, the full attempt + note's, or the average of the two splits."""
    core = part(retries, "carry_core")
    (rx, px), (ry, py) = (right_after_leaving(core, c) for c in ("trace_verdict", "final_verdict"))
    parts = {"final_note": ((rx - ry) * py, (1 - rx) * (py - px)),
             "full_note": ((rx - ry) * px, (1 - ry) * (py - px))}  # fmt: skip
    parts["average"] = tuple(np.add(parts["final_note"], parts["full_note"]) / 2)
    return [{"name": f"split.{weigh}.{what}", "estimate": v}
            for weigh, values in parts.items() for what, v in zip(("repeats", "accuracy"), values, strict=True)]  # fmt: skip


def chat_lengths(retries: pd.DataFrame) -> list[dict]:
    """Appendix B, chat history with the note: mean output tokens (thousands) with the reasoning kept ("chat"), with it
    dropped, and with the attempt pasted (the same attempts), and the share of retries that write at least half the
    median fresh retry of the setting; for the larger models the tokens with the reasoning kept and dropped."""
    core = wrong_attempts(part(retries, "carry_core"))
    rows = []
    for s in CHAT_SETTINGS:
        chat = wrong_attempts(part(retries, "stageC/E20", [s]))
        data = pd.concat([chat, core[core.attempt_id.isin(chat.attempt_id)]])
        half = core.n_output_tokens[(core.setting == s) & (core.condition_shown == "fresh")].median() / 2
        data = data.assign(long=data.n_output_tokens >= half)
        for format_, condition in (("chat", CHAT[1]), ("dropped", CHAT[2]), ("pasted", "trace_verdict")):
            name = f"chat_lengths.{SHORT[s]}.{format_}"
            tokens = attempt_mean(data, condition, "n_output_tokens")
            rows += [{"name": f"{name}.tokens", "estimate": tokens / 1000},
                     {"name": f"{name}.long", "estimate": 100 * attempt_mean(data, condition, "long")}]  # fmt: skip
    larger = part(retries, "stageD/E20scale/E20", list(LARGER_CHAT))
    for s, name in LARGER_CHAT.items():
        for format_, condition in (("chat", CHAT[1]), ("dropped", CHAT[2])):
            tokens = mean_tokens(larger[larger.setting == s], condition)
            rows.append({"name": f"chat_lengths.{name}.{format_}.tokens", "estimate": tokens / 1000})
    return rows


def placement(retries: pd.DataFrame) -> list[dict]:
    """Appendix B, chat history without the note: the final response kept as an earlier assistant turn against the
    same text pasted (for non-thinking settings the full attempt is the final response); breaks with thinking.
    The text gives the largest change outside Olmo-3-7B-Instruct."""
    kept = part(retries, "carry_place", SEVEN)
    kept = kept[kept.condition_shown == "final_only"]
    rows = []
    for s in sorted(set(kept.setting)):
        data = pd.concat([part(retries, "carry_core", [s]), kept[kept.setting == s]])
        pasted = "final" if s in THINKING else "trace"
        rows.append(number(f"placement.{s}.fix", data, "fix", "final_only", pasted))
        if s in THINKING:
            rows.append(number(f"placement.{s}.break", data, "break", "final_only", pasted))
    largest = max(abs(r["estimate"]) for r in rows if "olmo3_7b_instruct" not in r["name"])
    return rows + [{"name": "placement.largest_other", "estimate": largest}]


def window_cuts(retries: pd.DataFrame) -> list[dict]:
    """Appendix B: chat-history retries with the reasoning kept that stop at the context window, which prompt and
    output share; and the reasoning's effect (kept minus dropped) if each such retry counted as a fix (the bound)
    or as the share correct among the model's finished retries of the same runs that ran at least as long."""
    chat = part(retries, ["stageC/E20", "stageD/E20scale/E20"], CHAT_SETTINGS + list(LARGER_CHAT))
    full = chat.n_prompt_tokens + chat.n_output_tokens >= chat.max_model_len - 8  # within a few tokens
    cut = chat.truncated & full & (chat.condition_shown == CHAT[1])
    rows, share = [], {}
    for s, g in wrong_attempts(chat).groupby("setting"):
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


# ---- Appendix C: what in the reasoning hinders correction -------------------------------------------------------
def unrelated_details(retries: pd.DataFrame) -> list[dict]:
    """Appendix C: the two unrelated-text controls (the passage in place of the whole attempt, E15; in the
    reasoning's place, E32): their prompt lengths against the full attempt + note, and their other comparisons."""
    core = part(retries, "carry_core")
    floor, e32, e22 = part(retries, "carry_floor"), part(retries, "stageD/E32"), part(retries, "stageC/E22")
    whole, place, other = "floor_neutral_answer_verdict", "unrelated_trace_verdict", "other_item_trace_note"
    rows = []
    for name, run, condition in (("floor", floor, whole), ("e32", e32, place)):
        wrong = wrong_attempts(pd.concat([core, run]))
        prompts = wrong.groupby(["attempt_id", "condition_shown"]).n_prompt_tokens.first().unstack()
        diff = (prompts[condition] - prompts["trace_verdict"]).dropna()
        rows += [{"name": f"{name}.prompt_diff.median", "estimate": diff.median()},
                 {"name": f"{name}.full_note_prompt.median", "estimate": prompts["trace_verdict"].dropna().median()},
                 {"name": f"{name}.prompt_diff.q1", "estimate": diff.quantile(0.25)},
                 {"name": f"{name}.prompt_diff.q3", "estimate": diff.quantile(0.75)},
                 {"name": f"{name}.prompt.median", "estimate": prompts[condition].dropna().median()}]  # fmt: skip
    rows += [number("floor.fix", floor, "fix", whole),
             number("floor.minus_answer_note.every setting once", pd.concat([core, floor]), "fix", whole,
                    "answer_verdict", weighting="every setting once")]  # fmt: skip
    data = pd.concat([core, e32])
    on = data[data.attempt_id.isin(e32.attempt_id)]
    rows += [number("e32.final_note", on, "fix", "final_verdict"),
             number("e32.minus_final.every attempt once", data, "fix", place, "final_verdict", "every attempt once"),
             number("e32.minus_floor", pd.concat([e32, floor]), "fix", place, whole),
             number("e32.minus_other_problem", pd.concat([e32, e22]), "fix", place, other),
             number("e32.repeat", e32, "repeat", place),
             number("e22.repeat", e22, "repeat", other),
             {"name": "e32.final_note.tokens", "estimate": mean_tokens(on, "final_verdict") / 1000}]  # fmt: skip
    budgets = equal_budgets(data, "final_verdict", full=place)
    for s in THINKING:
        for name, scored in (("", data), ("equal_budgets.", budgets)):
            one = scored[scored.setting == s]
            rows.append(number(f"e32.minus_final.{name}{SHORT[s]}", one, "fix", place, "final_verdict"))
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


# A math answer written as a statement ('\max S=2', '88\,607'): the reasoning never states it in this form. It is the
# rule of retry_prompt.edits.decorated, which cannot be imported without Math-Verify; tests/test_paper.py compares them.
STATEMENT = r"=|\\(?:text|displaystyle|approx)|\\[,;:! ]"


def never_mentioned(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Appendix C, masked reasoning (E40): the attempts that were not masked although their answer can be, because the
    reasoning never mentions it. The others left out are puzzles, one-character math answers and statements."""
    ran = wrong_thinking(attempts)
    ran = ran[ran.attempt_id.isin(part(retries, "stageC/E22").attempt_id)]
    left = ran[~ran.attempt_id.isin(part(retries, "stageD/E40").attempt_id)]
    answer = left.answer.str.strip()
    no_mask = left.family.eq("math") & (answer.str.len().lt(2) | answer.str.contains(STATEMENT))
    return [{"name": "masking.never_mentioned", "estimate": (~no_mask & left.family.ne("puzzle")).sum()}]


EDITS = ["conclusion_redirected", "sentences_shuffled", "confidence_stripped", "confidence_added",
         "conclusion_removed", "w_mentions_reduced"]  # fmt: skip


def edits(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Appendix C, edits: each edit's change in the fix rate of the full attempt without the note (edited minus the
    unedited copy of the same attempt), the highest fix rate of the unedited copies in a setting (the room the edits
    have), where retries of a redirected conclusion go, and how often the edited text still states the original
    answer."""
    copies = wrong_attempts(part(retries, "carry_edits", WITHOUT_GEMMA))
    keys = ["setting", "problem_id", "parent_attempt_id"]
    per = copies.groupby([*keys, "edit_type"]).retry_correct.mean().unstack().reset_index()
    per["weight"] = per.parent_attempt_id.map(attempts.set_index("attempt_id").attempt_weight)
    rows = []
    for scope, settings in (("anchors", WITHOUT_GEMMA), ("thinking", THINKING)):
        for edit in EDITS:
            both = per[per.setting.isin(settings)].dropna(subset=[edit, "none"])
            change = (both[edit] - both["none"]).to_numpy()
            result = bootstrap(change, both.problem_id, both.weight.to_numpy())
            rows.append(percent(f"edits.{scope}.{edit}", result))
    unedited = per.dropna(subset=["none"]).groupby("setting")
    fixes = [np.average(g["none"], weights=g.weight) for _, g in unedited]
    rows.append({"name": "edits.unedited_fix.max", "estimate": 100 * max(fixes)})
    redirected = copies[copies.edit_type == "conclusion_redirected"]
    rows += [{"name": "edits.redirect.original", "estimate": 100 * redirected.gives_original_answer.astype(float).mean()},
             {"name": "edits.redirect.new", "estimate": 100 * (redirected.outcome == "w").mean()}]  # fmt: skip
    left = attempts.answer_mentions_after_redirect[attempts.family == "math"].median()
    return rows + [{"name": "edits.mentions_left.math_median", "estimate": left}]


def adoption(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Table 11: how often a retry without the note gives an answer it was shown, how often a fresh retry
    of the same attempt gives it anyway, and the difference (thinking). The own answer is the attempt's wrong answer
    (the repeat rate); another model's answers come from the text flags of the export."""
    core = part(retries, "carry_core")
    rows = [number("adoption.own_answer", core, "repeat", "answer"),
            number("adoption.own_answer.fresh", core, "repeat", "fresh"),
            number("adoption.own_answer.lift", core, "repeat", "answer", "fresh"),
            number("adoption.own_full", core, "repeat", "trace"),
            number("adoption.own_full.lift", core, "repeat", "trace", "fresh")]  # fmt: skip
    a = wrong_thinking(attempts)
    for name in ("other_model", "different_wrong"):
        columns = [f"{name}_answer_given", f"{name}_answer_given_fresh"]
        h = a.dropna(subset=columns)
        given, fresh = (h[c].to_numpy(float) for c in columns)
        for label, values in (("", given), (".fresh", fresh), (".lift", given - fresh)):
            result = bootstrap(values, h.problem_id, h.attempt_weight.to_numpy())
            rows.append(percent(f"adoption.{name}{label}", result))
    # whose derivation: the own full attempt's lift minus another model's, on the attempts that have both
    own = compared(core, "repeat", "trace", "fresh").value.droplevel(["setting", "problem_id"])
    h = a.dropna(subset=["other_model_answer_given", "other_model_answer_given_fresh"])
    other = (h.other_model_answer_given - h.other_model_answer_given_fresh).to_numpy(float)
    gap = own.reindex(h.attempt_id).to_numpy() - other
    weights = {"attempt weights": h.attempt_weight.to_numpy(), "every attempt once": np.ones(len(h))}
    rows += [percent(f"adoption.ownership.{k}", bootstrap(gap, h.problem_id, w)) for k, w in weights.items()]
    return rows


def drag(retries: pd.DataFrame) -> list[dict]:
    """Appendix C, contextual drag: gpt-oss-20b with the prompts of Cheng et al. (2026), with no draft, one or two
    wrong full attempts as drafts."""
    run = part(retries, "drag_confirm", ["gptoss_20b.high"])
    rows = [number(f"drag.{c}", run, "fix", c) for c in ("cheng_direct", "cheng_1f", "cheng_2f")]
    for c in ("cheng_1f", "cheng_2f"):
        rows.append(number(f"drag.{c}.minus_direct", run, "fix", c, "cheng_direct"))
    two_drafts = run[run.attempt_id.isin(run.attempt_id[run.condition_shown == "cheng_2f"])]
    rows.append(number("drag.cheng_2f.direct", two_drafts, "fix", "cheng_direct"))
    none = run.outcome.eq("none").groupby(run.condition_shown).mean()
    return rows + [{"name": "drag.no_answer.min", "estimate": 100 * none.min()},
                   {"name": "drag.no_answer.max", "estimate": 100 * none.max()}]  # fmt: skip


def review_instruction(retries: pd.DataFrame) -> list[dict]:
    """Appendix C: the full attempt without the note with an instruction to review it, against the same text
    without it, per setting."""
    core, review = part(retries, "carry_core", WITHOUT_GEMMA), part(retries, "carry_frame", WITHOUT_GEMMA)
    data = pd.concat([core[core.condition_shown == "trace"], review.assign(condition_shown="trace_review")])
    return [
        number(f"review.{s}", data[data.setting == s], "fix", "trace_review", "trace") for s in WITHOUT_GEMMA
    ]


# ---- Appendix D: the false note ----------------------------------------------------------------------------------
SETTING_NAMES = {"qwen35_9b.think": "Qwen-T", "gemma4_26b.think": "Gemma-T", "gptoss_20b.high": "gpt-oss",
                 "olmo3_7b_think.think": "Olmo-T", "qwen35_9b.nothink": "Qwen-N", "gemma4_26b.nothink": "Gemma-N",
                 "olmo3_7b_instruct.nothink": "Olmo-I"}  # fmt: skip


def false_note_by_setting(retries: pd.DataFrame) -> list[dict]:
    """Table 12: each condition's extra breaks over a fresh retry, per setting."""
    rows = []
    for s in SEVEN:
        sample, scope = false_note_sample(retries, [s]), f"false_note.{SETTING_NAMES[s]}"
        names = [n for n in FALSE_NOTE if s in THINKING or n != "final_note"]
        rows += [number(f"{scope}.{n}", sample, "break", FALSE_NOTE[n], "fresh") for n in names]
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


def counting(retries: pd.DataFrame) -> list[dict]:
    """Table 13: the extra breaks of the answer only + note and the final response + note, and the gap
    between them, when a retry without an answer counts as a break (as registered), is left out, or counts as no
    break (only moves to another answer count)."""
    rows = []
    for pool in ("thinking", "nonthinking"):
        sample = false_note_sample(retries, POOLS[pool])
        answered = sample[sample.outcome != "none"]
        pairs = [("answer_note", "fresh"), ("final_note", "fresh"), ("answer_note", "final_note")]
        for x, y in pairs if pool == "thinking" else pairs[:1]:
            cx, cy = FALSE_NOTE[x], FALSE_NOTE.get(y, y)
            rows += [number(f"counting.{pool}.{x}.{y}.registered", sample, "break", cx, cy),
                     number(f"counting.{pool}.{x}.{y}.left_out", answered, "break", cx, cy),
                     number(f"counting.{pool}.{x}.{y}.moves", sample, "another answer", cx, cy)]  # fmt: skip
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


# ---- Appendix E: combining fixes and breaks ----------------------------------------------------------------------
def frontier(retries: pd.DataFrame) -> list[dict]:
    """Figure 8: per setting, each retry prompt's fixes on wrong attempts and kept correct attempts of the
    false-note sample (the pooled points are the policy table's "fixed" and "kept"); and the breaks of the answer
    only + note minus those of the final response + note."""
    pooled = part(retries, "carry_falsefb")
    rows = [number("appE.answer_minus_final_breaks", pooled, "break", "answer_verdict", "final_verdict")]
    for s in THINKING:
        core, false_note = part(retries, "carry_core", [s]), part(retries, "carry_falsefb", [s])
        correct = {"fresh": core[core.attempt_id.isin(false_note.attempt_id)]}
        for name in NO_FINAL + ["final_note"]:
            condition, prefix = POLICIES[name], f"frontier.{SHORT[s]}.{name}"
            rows.append(number(f"{prefix}.fix", core, "fix", condition))
            rows.append(kept(f"{prefix}.kept", correct.get(name, false_note), condition))
    return rows


def retry_rules(retries: pd.DataFrame) -> list[dict]:
    """Table 14: fixes and output tokens (thousands) of one or two retries (thinking), and the tokens of
    one retry with the final response + note as a share of a fresh retry's, repeated after a wrong one."""
    rows, tokens = [], {}
    for name, condition in (("fresh", "fresh"), ("final_note", "final_verdict")):
        rules = two_retries(part(retries, "carry_core"), condition)
        problems, weights = rules.index.get_level_values("problem_id"), rules.weight.to_numpy()
        for rule in ("one", "after_repeat", "after_wrong"):
            result = bootstrap(rules[rule].to_numpy(), problems, weights)
            rows.append({**percent(f"retry_rules.{name}.{rule}", result), "attempts": result["attempts"]})
            tokens[name, rule] = np.average(rules[f"{rule}_tokens"], weights=weights) / 1000
            rows.append({"name": f"retry_rules.{name}.{rule}.tokens", "estimate": tokens[name, rule]})
    share = 100 * tokens["final_note", "one"] / tokens["fresh", "after_wrong"]
    return rows + [{"name": "retry_rules.final_note_tokens_share", "estimate": share}]


def output_caps(retries: pd.DataFrame, first: pd.DataFrame) -> list[dict]:
    """Appendix E, output caps: at smaller caps, the breaks of a fresh retry and of the full attempt without the note,
    and the comparison at q = 1/4, over all first attempts or over those that finished within the cap themselves."""
    core = part(retries, "carry_core")
    rows = [number(f"caps.{c}.{cap}", capped(core, cap), "break", c)
            for c in ("fresh", "trace") for cap in (4096, 8192, 16384)]  # fmt: skip
    for cap in (32768, 16384):
        rows += at_a_quarter(f"caps.{cap}", capped(retries, cap))
    length = retries.attempt_id.map(first.set_index("attempt_id").n_output_tokens)
    for cap in (16384, 8192, 4096):
        rows += at_a_quarter(f"caps.{cap}.first_attempt_fits", capped(retries[length <= cap], cap))
    return rows


def at_a_quarter(name: str, retries: pd.DataFrame) -> list[dict]:
    """The accuracy (Eq. 2) at q = 1/4 of the final response + note and of the full attempt + note, and the first
    minus the second, with the number of wrong attempts."""
    cells = policy_rates(retries, THINKING, ["final_note", "full_note"])
    final, full = (
        [accuracy(fix, brk, 0.25) for fix, brk in zip(*rates, strict=True)] for rates in cells.values()
    )
    lead = percent(f"{name}.final_minus_full", interval(final[0] - full[0], final[1] - full[1]))
    wrong = wrong_attempts(part(retries, "carry_core")).attempt_id.nunique()
    return [percent(f"{name}.final_note", interval(*final)), percent(f"{name}.full_note", interval(*full)),
            {**lead, "attempts": wrong}]  # fmt: skip


def summary_note(retries: pd.DataFrame) -> list[dict]:
    """Appendix E, summaries: the summary + note against the other conditions with the note, on wrong attempts and
    under a false note; other conditions on the same attempts; and the summary against the full attempt without
    the note."""
    core, e33 = part(retries, "carry_core"), part(retries, "stageD/E33")
    both = pd.concat([core, part(retries, "carry_falsefb"), e33])
    rows = []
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


def summary_checks(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Appendix E: among the attempts sampled as wrong, the summaries that contain the correct answer, and the
    summary against the full attempt without the note when they are left out."""
    rows = []
    for pool, settings in (("thinking", THINKING), ("nonthinking", NONTHINKING)):
        sampled = attempts[attempts.setting.isin(settings) & ~attempts.correct_at_selection]
        flagged = sampled[sampled.summary_has_correct.fillna(False)]
        core = part(retries, "carry_core", settings)
        rows += [{"name": f"summary.{pool}.has_correct", "estimate": 100 * sampled.summary_has_correct.dropna().mean()},
                 number(f"summary.{pool}.minus_full", core, "fix", "summary", "trace"),
                 number(f"summary.{pool}.minus_full.left_out", core[~core.attempt_id.isin(flagged.attempt_id)], "fix",
                        "summary", "trace")]  # fmt: skip
    return rows


# ---- Appendix F: real verifiers, more retries and feedback -------------------------------------------------------
ROUND_ONE = {  # Appendix F, more retries: each arm's first retry is the stored one of this condition
    "fresh_again": "fresh",
    "latest_final_verdict": "final_verdict",
    "latest_trace_verdict": "trace_verdict",
    "all_trace_verdict": "trace_verdict",
    "all_final_verdict": "final_verdict",
}
KEYS = ["setting", "problem_id", "attempt_id"]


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
    for), the final response + note against the others (Appendix F, Table 15), and the shares q at which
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
    for x, y in (("final_note", "full_note"), ("full_note", "fresh")):
        rows.append({"name": f"{name}.break_even.{x}.{y}", **crossover(cells[x], cells[y])})
    return rows


def verifiers(retries: pd.DataFrame, first: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Appendix F: the two vote verifiers and the reference-free judge, their q and each prompt's accuracy on the
    attempts they reject (thinking settings)."""
    votes = eligible_votes(first)
    data = part(retries, ["carry_core", "carry_falsefb"])
    in_rates = data[data.attempt_correct == data.attempt_correct_at_selection]
    universe = pd.Index(sorted(set(votes.problem_id) | set(in_rates.problem_id)))
    analysed = attempts[attempts.setting.isin(THINKING) & (attempts.correct == attempts.correct_at_selection)]
    cells = pd.MultiIndex.from_frame(analysed[["setting", "problem_id", "correct"]])
    weight = analysed.set_index("attempt_id").selection_weight
    rows = []
    for name, across in (("verifier.vote_own", False), ("verifier.vote_others", True)):
        rejected = votes.attempt_id.map(vote_rejects(votes, across))
        w = rejected.to_numpy(float)
        q = resample(votes.correct.to_numpy(float), votes.problem_id, w, universe=universe)
        # an analysed attempt stands for the rejected first attempts of its problem and correctness
        counts = votes[rejected.to_numpy()].groupby(["setting", "problem_id", "correct"]).size()
        rows += on_rejected(retries, counts.reindex(cells).fillna(0).to_numpy() * weight, q, universe, name)
    judge = {"verifier.judge": analysed, "verifier.judge.verdicts_only": analysed[analysed.judge != "none"]}
    for name, judged in judge.items():
        rejected = (judged.judge != "accept").to_numpy(float)  # a reply without a verdict rejects
        universe = pd.Index(sorted(set(judged.problem_id)))
        w = judged.set_index("attempt_id").selection_weight * rejected
        q = resample(judged.correct.to_numpy(float), judged.problem_id, w.to_numpy(), universe=universe)
        rows += on_rejected(retries, w, q, universe, name)
    rows.append({"name": "verifier.judge.no_verdict", "estimate": 100 * (analysed.judge == "none").mean()})
    return rows


def strata(retries: pd.DataFrame) -> list[dict]:
    """Appendix F, Table 16: the accuracy after one retry when one rejected attempt in four is correct, within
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
                right = 100 * accuracy(fix, brk, 0.25)
                rows.append({"name": f"strata.{by}.{value}.{prompt}", "estimate": right})
    return rows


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
        second = later[later.condition_shown == f"{arm}_r2"]
        if arm == "fresh_again":
            second = stored[mine & (position == 1)]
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


def feedback(retries: pd.DataFrame) -> list[dict]:
    """Appendix F: on wrong puzzle attempts, the note followed by the clues the answer violates (E36)."""
    run = part(retries, "stageD/E36")
    core = part(retries, "carry_core")
    both = pd.concat([core[core.attempt_id.isin(run.attempt_id)], run])
    final, full = "final_verdict_violations", "trace_verdict_violations"
    return [number("feedback.final", run, "fix", final),
            number("feedback.full", run, "fix", full),
            number("feedback.full_minus_final", run, "fix", full, final),
            number("feedback.note_alone.full_minus_final", both, "fix", "trace_verdict", "final_verdict"),
            number("feedback.added.final", both, "fix", final, "final_verdict"),
            number("feedback.added.full", both, "fix", full, "trace_verdict")]  # fmt: skip


# ---- Figure 8, drawn from the numbers ----------------------------------------------------------------------------
SUMMARY_DOT = "#7E6BB0"  # the summary's lilac (Figure 1), darker


def fig_frontier(n: pd.DataFrame):
    """Figure 8: wrong attempts fixed under a true note against correct attempts kept under a false note,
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
        kept_ = [(level - (1 - q) * x) / q for x in (0, 45)]
        ax.plot([0, 45], kept_, style, color=MUTED, linewidth=0.8, zorder=1)
        x_floor = (level - q * 52) / (1 - q)
        xl, yl = (x_floor, 52) if x_floor < 44 else (44, (level - (1 - q) * 44) / q)
        ax.text(xl - 0.5, yl + 3.6, f"$q$ = {q}", fontsize=FS, color=INK, ha="right",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=3.5)  # fmt: skip
    ax.set_xlim(0, 45)
    ax.set_ylim(50, 101)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Wrong attempts fixed, true note (%)")
    ax.set_ylabel("Correct attempts kept, false note (%)")
    return fig


FIGURES = {"fig_frontier": fig_frontier}


def numbers(retries: pd.DataFrame, first: pd.DataFrame, attempts: pd.DataFrame) -> pd.DataFrame:
    """Every number of this file by name, from the three released tables."""
    rows = study_set(first, attempts) + verifiers(retries, first, attempts)
    rows += scale_checks(retries, first) + output_caps(retries, first)
    parts = (experiments, budget_below_cap, weightings, split, chat_lengths, placement, window_cuts)
    parts += (unrelated_details, drag, review_instruction)
    parts += (false_note_by_setting, wording, true_and_false_note, counting, reweighted)
    parts += (frontier, retry_rules, summary_note, strata, more_retries, feedback)
    rows += [row for compute in parts for row in compute(retries)]
    parts = (no_summary, grading_misses, checks, other_problem_checks, never_mentioned, edits, adoption)
    parts += (summary_checks,)
    rows += [row for compute in parts for row in compute(retries, attempts)]
    return pd.DataFrame(rows).set_index("name")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tables = released()
    table = numbers(*tables)
    table.to_csv(args.out / "appendix_numbers.csv")
    pooled = pd.DataFrame(policy(tables[0])).set_index("name")  # Figure 8 also shows the rates of Table 4
    draw(FIGURES, pd.concat([table, pooled]), args.out)
    print(f"{len(table)} numbers and {len(FIGURES)} figure -> {args.out}")


if __name__ == "__main__":
    main()
