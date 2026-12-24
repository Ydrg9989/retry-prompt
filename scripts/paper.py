"""The numbers and figures of the paper's main text, from the released tables in data/release.

    python scripts/paper.py [--out results]

runs on a CPU in about 10 seconds and writes

    figures/fig_central.pdf        Figure 2
    figures/fig_restatement.pdf    Figure 3
    figures/fig_note.pdf           Figure 4
    figures/fig_what_pulls.pdf     Figure 5
    numbers.csv                    one row per number: estimate, 95% and 90% intervals, p-value, attempts

The first part of a number's name says where it belongs:

    Section 3      benchmarks (Tables 1 and 7), counts, margins (Table 2)
    Section 4.1    central and chat_larger (Figure 2), restatement (Figure 3), note (Figure 4),
                   by_setting (Table 9), s41
    Section 4.2    what_pulls and controls (Figure 5), s42, e23
    Section 4.3    false_note (Table 3), chat_breaks
    Section 4.4    policy (Table 4), break_even (also Appendix E)

Where the main text quotes an analysis of the appendix, such as the real verifiers, the number comes from
scripts/appendix.py. tests/test_paper.py checks the numbers of both files against the paper's.

Rates and differences are in percent or percentage points, from retry_prompt.rates and retry_prompt.policy. The
stored names of runs (`source`) and conditions are explained in data/release/README.md."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory

from retry_prompt.policy import accuracy, break_even
from retry_prompt.rates import draws, equal_budgets, estimate, holm, interval, with_replacements

DATA = Path(__file__).resolve().parents[1] / "data" / "release"
THINKING = ["qwen35_9b.think", "gemma4_26b.think", "gptoss_20b.high", "olmo3_7b_think.think"]
NONTHINKING = ["qwen35_9b.nothink", "gemma4_26b.nothink", "olmo3_7b_instruct.nothink"]
SEVEN = THINKING + NONTHINKING  # the settings of both pools, without the scale check
LARGER = ["qwen35_27b.think", "qwen35_27b.nothink", "gptoss_120b.high"]  # the scale check
POOLS = {"thinking": THINKING, "nonthinking": NONTHINKING, "larger": LARGER, "both": SEVEN}
WITH_REASONING = set(THINKING) | {"qwen35_27b.think", "gptoss_120b.high"}
# the three stronger thinking settings, with fewer wrong attempts than the 400 aimed for
STRONGER = ["qwen35_9b.think", "gemma4_26b.think", "gptoss_20b.high"]
# the false-note test was first set for these, and the edits and the review instruction ran on them
WITHOUT_GEMMA = [s for s in SEVEN if not s.startswith("gemma")]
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


def released() -> list[pd.DataFrame]:
    """The released tables: the retries, the first attempts and the attempts sampled for retries."""
    return [pd.read_parquet(DATA / f"{name}.parquet") for name in ("retries", "first_attempts", "attempts")]


def part(retries: pd.DataFrame, sources, settings=THINKING, family: str | None = None) -> pd.DataFrame:
    """The retries of some stored runs, for some settings and, optionally, one task family."""
    sources = [sources] if isinstance(sources, str) else sources
    keep = retries.source.isin(sources) & retries.setting.isin(settings)
    if family is not None:
        keep &= retries.family == FAMILIES[family]
    return retries[keep]


def wrong_attempts(retries: pd.DataFrame) -> pd.DataFrame:
    """The retries of wrong attempts that stay in every rate (the revised grader agrees with the selection)."""
    stays = retries.attempt_correct == retries.attempt_correct_at_selection
    return retries[~retries.attempt_correct & stays]


def wrong_thinking(attempts: pd.DataFrame) -> pd.DataFrame:
    """The wrong attempts of the thinking settings that stay in every rate."""
    stays = attempts.correct == attempts.correct_at_selection
    return attempts[attempts.setting.isin(THINKING) & ~attempts.correct & stays]


def number(name: str, retries: pd.DataFrame, rate: str, condition: str, minus: str | None = None,
           weighting: str = "attempt weights") -> dict:  # fmt: skip
    """A rate, or with `minus` a difference of rates, in percent, with its intervals and p-value."""
    r = estimate(retries, rate, condition, minus, weighting)
    percent = {k: 100 * r[k] for k in ("estimate", "lo95", "hi95", "lo90", "hi90")}
    return {"name": name, **percent, "p": r["p"], "attempts": r["attempts"]}


def percent(name: str, result: dict) -> dict:
    return {"name": name, **{k: 100 * result[k] for k in ("estimate", "lo95", "hi95")}}


def kept(name: str, retries: pd.DataFrame, condition: str) -> dict:
    """The share of retries of correct attempts that keep the correct answer: 100 minus the break rate."""
    b = number(name, retries, "break", condition)
    flipped = {"estimate": 100 - b["estimate"], "lo95": 100 - b["hi95"], "hi95": 100 - b["lo95"],
               "lo90": 100 - b["hi90"], "hi90": 100 - b["lo90"]}  # fmt: skip
    return {**b, **flipped}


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


# ---- Section 3: the problems, the attempts and the margins ---------------------------------------------------------
def benchmarks(first: pd.DataFrame) -> list[dict]:
    """Tables 1 and 7: the study problems per benchmark (the puzzle generators counted by family) and per task
    family. The planning column comes from the split itself (problems.py), not from the released tables."""
    one = first[first.setting == "qwen35_9b.think"].drop_duplicates("problem_id")
    source = one.benchmark.str.replace(r"^(kk|zebra).*", r"\1", regex=True)
    rows = [{"name": f"benchmarks.{b}.study", "estimate": n} for b, n in source.value_counts().items()]
    rows.append({"name": "benchmarks.total.study", "estimate": len(one)})
    families = one.family.value_counts()
    return rows + [{"name": f"benchmarks.study.{k}", "estimate": families[v]} for k, v in FAMILIES.items()]


def counts(retries: pd.DataFrame, first: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """The counts and shares the text gives about the attempts, the retries and their grading."""
    core = part(retries, "carry_core", SEVEN)
    graded = core[core.attempt_correct == core.attempt_correct_at_selection]  # the retries of Section 4
    no_answer = graded.outcome.eq("none")
    analysed = attempts[attempts.correct == attempts.correct_at_selection]
    thinking = analysed[analysed.setting.isin(THINKING)]
    reasoning = thinking.reasoning_tokens
    # "about a fifth of a fresh retry's output": the full attempt without the note, thinking
    with_reasoning = part(retries, "carry_core")
    short = mean_tokens(with_reasoning, "trace") / mean_tokens(with_reasoning, "fresh")
    rows = [
        {"name": "counts.retries", "estimate": len(graded)},
        {"name": "counts.no_answer", "estimate": 100 * no_answer.mean()},
        {"name": "counts.cut_off", "estimate": 100 * graded.truncated.mean()},
        {"name": "counts.no_answer_not_cut_off", "estimate": 100 * (no_answer & ~graded.truncated).mean()},
        {"name": "counts.median_reasoning_tokens", "estimate": reasoning.median()},
        {"name": "counts.median_reasoning_tokens.wrong", "estimate": reasoning[~thinking.correct].median()},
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
    return rows


CLAIMS = {  # Table 2: each claim of no difference and the difference it rests on
    "final_vs_answer": "s41.final_minus_answer_note",
    "full_vs_final_breaks": "by_setting.pooled:thinking.P3",
    "other_vs_own": "s42.other_minus_own",
    "note_only_breaks": "false_note.thinking.all.note_only.break",
}


def margins(table: pd.DataFrame) -> list[dict]:
    """Section 3, Table 2: the smallest margin within which each claim's 90% interval lies, rounded up to a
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


# ---- Section 4.1: showing the reasoning hinders correction ------------------------------------------------------
# the attempt as an earlier assistant turn: reasoning kept minus dropped (Gemma-4 ran only with it dropped)
CHAT = ("fix", "pt_trace_note", "pt_final_note")
CHAT_SETTINGS = ["qwen35_9b.think", "gptoss_20b.high", "olmo3_7b_think.think"]
LARGER_CHAT = {"qwen35_27b.think": "qwen27", "gptoss_120b.high": "gptoss120"}
WITHOUT_NOTE = {
    "thinking": ["fresh", "answer", "final", "summary", "trace"],
    "nonthinking": ["fresh", "answer", "summary", "trace"],
}


def central(retries: pd.DataFrame) -> list[dict]:
    """Figure 2: the central comparison (P2) pasted, by setting, larger model and task family, and with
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
    """Figure 3: without the note, the share of correct attempts kept and of wrong attempts whose
    wrong answer is given again, by what the retry sees."""
    rows = []
    for pool, settings in (("thinking", THINKING), ("nonthinking", NONTHINKING)):
        core = part(retries, "carry_core", settings)
        for condition in WITHOUT_NOTE[pool]:
            rows.append(kept(f"restatement.kept.{pool}.{condition}", core, condition))
            rows.append(number(f"restatement.repeat.{pool}.{condition}", core, "repeat", condition))
    return rows


def note(retries: pd.DataFrame) -> list[dict]:
    """Figure 4: fix rates without and with the note for each content, and the note's effect (thinking)."""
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


def by_setting(retries: pd.DataFrame) -> list[dict]:
    """Table 9: the five main comparisons pooled and by setting, task family and larger model. The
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


def right_after_leaving(core: pd.DataFrame, condition: str) -> tuple[float, float]:
    """The repeat rate under `condition`, and how often the other retries, which leave the shown answer, are right
    (in percent)."""
    fix, repeat = (estimate(core, rate, condition)["estimate"] for rate in ("fix", "repeat"))
    return repeat, 100 * fix / (1 - repeat)


def section_4_1(retries: pd.DataFrame) -> list[dict]:
    """The numbers of Section 4.1 that the figures and the table above do not hold."""
    core = part(retries, "carry_core")
    noted = ("answer_verdict", "final_verdict", "trace_verdict")
    rows = [number(f"s41.repeat.{c}", core, "repeat", c) for c in noted]
    for c in noted[1:]:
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
    for c in ("fresh", "final_verdict", "trace_verdict", "trace"):
        rows.append({"name": f"s41.fix_given_leave.{c}", "estimate": right_after_leaving(core, c)[1]})
    weight = wrong_attempts(core).drop_duplicates("attempt_id").groupby("setting").attempt_weight.sum()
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


def chat_larger(retries: pd.DataFrame) -> list[dict]:
    """Section 4.1: the chat-history comparison at the larger size of two families (six retries per attempt at
    Qwen3.5-27B)."""
    data = part(retries, "stageD/E20scale/E20", list(LARGER_CHAT))
    return [number(f"chat_larger.{name}", data[data.setting == s], *CHAT) for s, name in LARGER_CHAT.items()]


# ---- Section 4.2: reasoning for another problem also hinders correction -----------------------------------------
CONTROLS = {  # Section 4.2: further passages in the reasoning's place, run after the other results
    "encyclopedia": ("stageD/E35", "domain_trace_verdict"),
    "shuffled": ("stageD/E34", "shuffled_trace_verdict"),
    "masked": ("stageD/E40", "masked_trace_verdict"),
    "mask_control": ("stageD/E40", "maskctrl_trace_verdict"),
    "other_family": ("stageD/E39", "crossfamily_trace_verdict"),
}


def what_pulls(retries: pd.DataFrame) -> list[dict]:
    """Figure 5: fix rates and output tokens (thousands) with the note when another passage takes the
    reasoning's place; the further passages are in `controls`."""
    passages = {
        "none": ("carry_core", "final_verdict"),
        "unrelated": ("stageD/E32", "unrelated_trace_verdict"),
        "first_half": ("stageC/E23", "trace_first_half_note"),
        "second_half": ("stageC/E23", "trace_second_half_note"),
        "other_problem": ("stageC/E22", "other_item_trace_note"),
        "own_full": ("carry_core", "trace_verdict"),
        "fresh": ("carry_core", "fresh"),
    }
    rows = []
    for name, (source, condition) in passages.items():
        run = part(retries, source)
        rows += [number(f"what_pulls.{name}", run, "fix", condition),
                 {"name": f"what_pulls.{name}.tokens", "estimate": mean_tokens(run, condition) / 1000}]  # fmt: skip
    return rows


def section_4_2(retries: pd.DataFrame) -> list[dict]:
    """The numbers of Section 4.2 that Figure 5 does not hold."""
    e22 = part(retries, ["carry_core", "stageC/E22"])
    e23 = part(retries, ["carry_core", "stageC/E23"])
    e32 = part(retries, ["carry_core", "stageD/E32"])
    other, unrelated = ("fix", "other_item_trace_note"), ("fix", "unrelated_trace_verdict")
    rows = [number("s42.other_minus_own", e22, *other, "trace_verdict")]
    for w in ("every attempt once", "every setting once"):
        rows.append(number(f"s42.other_minus_own.{w}", e22, *other, "trace_verdict", w))
    rows.append(number("s42.other_minus_final", e22, *other, "final_verdict"))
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


def half_checks(retries: pd.DataFrame, attempts: pd.DataFrame) -> list[dict]:
    """Section 4.2, half of the reasoning: the first half against the final response + note on the math and
    multiple-choice attempts whose first half never states the wrong answer."""
    clean = wrong_thinking(attempts)
    clean = clean[clean.first_half_names_answer == False]  # noqa: E712 - untestable attempts are NA
    data = pd.concat([part(retries, "carry_core"), part(retries, "stageC/E23")])
    data = data[data.attempt_id.isin(clean.attempt_id)]
    return [{"name": "e23.first_half_silent.attempts", "estimate": len(clean)},
            number("e23.first_half_silent", data, "fix", "trace_first_half_note", "final_verdict")]  # fmt: skip


def controls(retries: pd.DataFrame) -> list[dict]:
    """Section 4.2 and Figure 5: each further passage's fix rate and output tokens (thousands), the fix
    rate of the attempt's own reasoning on the same attempts, and the passage against it and against the final
    response + note; the encyclopedia text against the unrelated text of the same length."""
    core = part(retries, "carry_core")
    rows = []
    for name, (source, condition) in CONTROLS.items():
        run = part(retries, source)
        both = pd.concat([core[core.attempt_id.isin(run.attempt_id)], run])
        rows += [number(f"controls.{name}", run, "fix", condition),
                 {"name": f"controls.{name}.tokens", "estimate": mean_tokens(run, condition) / 1000},
                 number(f"controls.{name}.own", both, "fix", "trace_verdict"),
                 number(f"controls.{name}.minus_own", both, "fix", condition, "trace_verdict"),
                 number(f"controls.{name}.minus_final", both, "fix", condition, "final_verdict")]  # fmt: skip
    texts = part(retries, ["stageD/E35", "stageD/E32"])
    rows.append(number("controls.encyclopedia.minus_unrelated", texts, "fix", "domain_trace_verdict",
                       "unrelated_trace_verdict"))  # fmt: skip
    return rows


# ---- Section 4.3: the false note ---------------------------------------------------------------------------------
# the conditions with the note that ran on correct attempts under a false note
FALSE_NOTE = {"note_only": "verdict", "answer_note": "answer_verdict", "final_note": "final_verdict",
              "full_note": "trace_verdict"}  # fmt: skip


def false_note_sample(retries: pd.DataFrame, settings: list[str]) -> pd.DataFrame:
    """The 200 correct attempts per setting that ran under a false note (carry_falsefb), with their other retries
    (the fresh retry and the conditions without the note) from the core."""
    false_note = part(retries, "carry_falsefb", settings)
    core = part(retries, "carry_core", settings)
    return pd.concat([false_note, core[core.attempt_id.isin(false_note.attempt_id)]])


def false_note(retries: pd.DataFrame) -> list[dict]:
    """Table 3 and Section 4.3: under a false note, the breaks of a fresh retry of the same correct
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
    thinking, full = false_note_sample(retries, THINKING), "false_note.thinking.all.full_note"
    rows += [number(f"{full}.every attempt once", thinking, "break", "trace_verdict", "fresh", "every attempt once"),
             number(f"{full}.minus_final", thinking, "break", "trace_verdict", "final_verdict")]  # fmt: skip
    registered = false_note_sample(retries, WITHOUT_GEMMA)
    return rows + [number(f"false_note.registered.{name}", registered, "break", FALSE_NOTE[name], "fresh")
                   for name in ("answer_note", "final_note")]  # fmt: skip


def chat_breaks(retries: pd.DataFrame) -> list[dict]:
    """Section 4.3, chat history: under a false note, the breaks with the reasoning kept minus dropped, as
    registered and with the retries that stopped inside their reasoning continued after the close marker."""
    stored = part(retries, "stageC/E20", CHAT_SETTINGS)
    close = part(retries, "stageC/close", CHAT_SETTINGS)
    both = pd.concat([stored, close[close.replaces_source == "stageC/E20"]])
    versions = {"registered": stored, "continued": with_replacements(both, "stageC/close")}
    rows = []
    for version, data in versions.items():
        rows.append(number(f"chat_breaks.{version}", data, "break", *CHAT[1:]))
        for s in CHAT_SETTINGS:
            one = data[data.setting == s]
            rows.append(number(f"chat_breaks.{version}.{SHORT[s]}", one, "break", *CHAT[1:]))
    return rows


# ---- Section 4.4: what a retry prompt should show ----------------------------------------------------------------
POLICIES = {  # Table 4: the retry prompts that Section 4.4 compares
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
    """Table 4 (Eq. 2 at four shares q), the differences of Section 4.4 and the break-even shares of
    Appendix E, for both pools."""
    rows = []
    for pool, settings in (("thinking", THINKING), ("nonthinking", NONTHINKING)):
        cells = policy_rates(retries, settings, POOL_POLICIES[pool])
        for name, ((fix, fixes), (brk, brks)) in cells.items():
            for label, q in SHARES.items():
                result = interval(accuracy(fix, brk, q), accuracy(fixes, brks, q))
                rows.append(percent(f"policy.{pool}.{name}.{label}", result))
        rows += [
            {"name": f"break_even.{pool}.{x}.{y}", **crossover(cells[x], cells[y])}
            for x, y in BREAK_EVEN[pool]
        ]
        if pool == "thinking":
            rows += policy_differences(cells)
    return rows


def crossover(x: tuple, y: tuple) -> dict:
    """The share q at which two retry prompts leave as many attempts correct, with its interval, from their two
    rates and resamples (`policy_rates`)."""
    (fx, fxs), (bx, bxs) = x
    (fy, fys), (by, bys) = y
    return interval(break_even(fx, bx, fy, by), break_even(fxs, bxs, fys, bys))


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


def derived(table: pd.DataFrame) -> list[dict]:
    """Numbers the text derives from those above: ranges over settings, ratios and shares."""
    e = table.estimate
    rows = []
    for c in ("final_verdict", "trace_verdict"):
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
    return rows


# ---- Figures 2 to 5, drawn from the numbers ---------------------------------------------------------------------
# Blue is the correct answer, orange the earlier wrong answer (slots 1-2 of a palette that passes colour-vision
# checks); marker shape repeats the pool, so the figures read in greyscale. All text is black and 9 pt (the main
# text is 11 pt, captions 10 pt); Figure 3 has room for caption-size text.
CORRECT, EARLIER_WRONG = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID = "#000000", "#52514e", "#9a9994", "#e4e3df"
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


def fig_central(n: pd.DataFrame):
    """Figure 2: the central comparison with the attempt pasted (pooled, by model, the larger models, by
    task family) and kept in the chat history (pooled, by model, the larger models), each change printed at the right;
    the band is the pooled pasted 95% interval."""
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
    fig.subplots_adjust(left=0.47, right=0.845, top=0.995, bottom=0.52 / height)
    ax.set_xlim(-37, 8)
    ax.set_xticks([-30, -20, -10, 0])
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Change in fix rate from adding\nthe reasoning (percentage points)")
    sep = heads[1][0] - 0.75  # the line between the pasted and the chat-history panels
    # the band covers the pasted panel only, so it is not read as the chat-history reference
    _, lo, hi = values[0]
    ax.fill_betweenx([-0.6, sep], lo, hi, color=CORRECT, alpha=0.10, linewidth=0, zorder=0.5)
    ax.axvline(0, color=INK2, linewidth=0.7, zorder=1)
    for yy, v in zip(ys, values, strict=True):
        dot(ax, yy, *v, CORRECT)
    ax.set_yticks(ys, labels, fontsize=FS)
    tr = blended_transform_factory(fig.transFigure, ax.transData)
    for yy, head in heads:
        ax.text(0.005, yy, head, transform=tr, ha="left", va="center", fontsize=FS, fontweight="bold",
                color=INK)  # fmt: skip
    for yy, label, (change, _, _) in zip(ys, labels, values, strict=True):
        weight = "bold" if label.endswith("pooled") else "normal"
        ax.text(0.985, yy, minus(f"{change:.1f}"), transform=tr, ha="right", va="center", fontsize=FS, fontweight=weight,
                color=INK)  # fmt: skip
    ax.plot([0.0, 1.0], [sep, sep], transform=tr, color=GRID, linewidth=0.8, clip_on=False)
    ax.set_ylim(y - 0.6, -0.6)
    return fig


def fig_restatement(n: pd.DataFrame):
    """Figure 3: correct attempts kept and wrong attempts repeated as the retry sees more of the attempt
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
    ax.plot([x], [after], "o", markersize=5.0, color=CORRECT, markeredgecolor="white", markeredgewidth=0.5,
            zorder=3)  # fmt: skip
    up = after > before
    ax.text(x, after + (2.1 if up else -2.1), minus(f"{change:+.1f}"), ha="center", va="bottom" if up else "top",
            fontsize=FS, fontweight="bold", color=INK)  # fmt: skip


def fig_note(n: pd.DataFrame):
    """Figure 4: fix rates without and with the note (thinking), printed beside the dots; the change in bold is
    the paired note effect."""
    contents = [("answer", "Answer\nonly"), ("final", "Final\nresponse"), ("summary", "Summary"),
                ("trace", "Full\nattempt")]  # fmt: skip
    fix = n.estimate
    fig, ax = plt.subplots(figsize=(COL_W, 1.95))
    fig.subplots_adjust(left=0.10, right=0.985, top=0.77, bottom=0.22)
    ax.spines["left"].set_visible(True)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.axhline(fix["note.fresh"], color=INK2, linewidth=0.7, linestyle=(0, (1.2, 1.4)), zorder=0.5)
    # below its line, clear of the summary's rate with the note
    ax.text(3.43, fix["note.fresh"] - 0.4, f"fresh retry {fix['note.fresh']:.1f}", fontsize=FS, color=INK, va="top",
            ha="right")  # fmt: skip
    for i, (c, _) in enumerate(contents):
        rates = fix[f"note.{c}"], fix[f"note.{c}_verdict"]
        dumbbell(ax, i, *rates, fix[f"note.effect.{c}"])
        for rate in rates:
            ax.text(i + 0.13, rate, f"{rate:.1f}", fontsize=FS, color=INK, va="center", ha="left")
    ax.set_xticks(range(len(contents)), [label for _, label in contents], fontsize=FS, linespacing=0.95)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.45, 3.45)
    ax.set_ylim(0, 33)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_title("Fix rate on wrong attempts (%)", fontsize=FS, loc="left", pad=4, color=INK)
    handles = [plt.Line2D([], [], marker="o", linewidth=0, markersize=4.6, markerfacecolor="white",
                          markeredgecolor=INK2, markeredgewidth=1.0, label="without the note"),
               plt.Line2D([], [], marker="o", linewidth=0, markersize=4.6, color=INK2, label="with the note")]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 0.865), ncol=2, fontsize=FS,
               handletextpad=0.2, columnspacing=1.2)  # fmt: skip
    return fig


def fig_what_pulls(n: pd.DataFrame):
    """Figure 5: by the passage before the final response and the note, the fix rate, the output tokens of
    a retry, and what the passage rules out as the main cause (thinking); dotted lines: a fresh retry; the double
    dagger marks the passages run after the other results."""
    groups = [
        [("none", "what_pulls.none", "")],
        [("unrelated text‡", "what_pulls.unrelated", "length alone"),
         ("encyclopedia text‡", "controls.encyclopedia", "domain vocabulary")],
        [("own reasoning, in full", "what_pulls.own_full", ""),
         ("own, sentences shuffled‡", "controls.shuffled", "order of the steps"),
         ("own, wrong answer masked‡", "controls.masked", "wrong-answer mentions"),
         ("another problem’s", "what_pulls.other_problem", "this problem’s content"),
         ("another task family’s‡", "controls.other_family", "subject matter")],
        [("own, first half only", "what_pulls.first_half", ""),
         ("own, second half only", "what_pulls.second_half", "")],
    ]  # fmt: skip
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.41, 1.98), sharey=True, width_ratios=[1.15, 1])
    fig.subplots_adjust(left=0.247, right=0.782, top=0.915, bottom=0.12, wspace=0.08)
    value = {"ha": "left", "va": "center", "zorder": 4,  # a plate keeps the dotted line off the number
             "bbox": {"facecolor": "white", "edgecolor": "none", "pad": 0.4}}  # fmt: skip
    rows, y = [], 0.0  # one row per passage, counted from the top
    for members in groups:
        for label, key, rules_out in members:
            (est, lo, hi), tokens = ci(n, key), n.estimate[f"{key}.tokens"]
            left.barh(y, est, height=0.66, color=CORRECT, zorder=2)
            left.plot([lo, hi], [y, y], color=INK, linewidth=0.7, zorder=3)
            left.text(hi + 0.6, y, f"{est:.1f}", **value)
            right.barh(y, tokens, height=0.66, color="#b9b8b2", zorder=2)
            right.text(tokens + 0.4, y, f"{tokens:.1f}", **value)
            right.text(26, y, rules_out, ha="left", va="center")
            rows.append((y, label))
            y += 1
        y += 0.35  # a little air between the groups
    for ax, head, key, limit in ((left, "Fixed (%)", "what_pulls.fresh", 35.5),
                                 (right, "Output tokens (K)", "what_pulls.fresh.tokens", 25)):  # fmt: skip
        ax.spines["left"].set_visible(True)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.axvline(n.estimate[key], color=INK2, linewidth=0.7, linestyle=(0, (1.2, 1.4)), zorder=2.5)
        ax.text(0, -0.85, head, ha="left", va="bottom", fontweight="bold")
        ax.set_xlim(0, limit)
        ax.set_xticks(range(0, int(limit), 10))
    left.text(-0.9, -0.85, "Passage", ha="right", va="bottom", fontweight="bold")
    left.text(n.estimate["what_pulls.fresh"] + 0.4, -0.85, "fresh retry", ha="left", va="bottom")
    right.text(26, -0.85, "Rules out as main cause", ha="left", va="bottom", fontweight="bold")
    left.set_yticks([yy for yy, _ in rows], [label for _, label in rows])
    left.set_ylim(rows[-1][0] + 0.55, -0.6)  # top row first
    return fig


FIGURES = {"fig_central": fig_central, "fig_restatement": fig_restatement, "fig_note": fig_note,
           "fig_what_pulls": fig_what_pulls}  # fmt: skip


def numbers(retries: pd.DataFrame, first: pd.DataFrame, attempts: pd.DataFrame) -> pd.DataFrame:
    """Every number of this file by name, from the three released tables."""
    rows = benchmarks(first) + counts(retries, first, attempts) + half_checks(retries, attempts)
    parts = (central, restatement, note, by_setting, section_4_1, chat_larger)
    parts += (what_pulls, section_4_2, controls, false_note, chat_breaks, policy)
    rows += [row for compute in parts for row in compute(retries)]
    table = pd.DataFrame(rows).set_index("name")
    return pd.concat([table, pd.DataFrame(derived(table) + margins(table)).set_index("name")])


def draw(figures: dict, n: pd.DataFrame, out: Path) -> None:
    """Writes each figure, drawn from the numbers `n`, as a PDF under `out`/figures."""
    plt.switch_backend("Agg")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, make in figures.items():
            fig = make(n)
            fig.savefig(out / "figures" / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table = numbers(*released())
    table.to_csv(args.out / "numbers.csv")
    draw(FIGURES, table, args.out)
    print(f"{len(table)} numbers and {len(FIGURES)} figures -> {args.out}")


if __name__ == "__main__":
    main()
