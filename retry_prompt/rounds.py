"""Later retries, each built from the graded retries before it (paper Appendix F, "Three retries").

A chain is one wrong attempt under one arm. Its first round is a stored retry of the arm's condition. A later round
is run only while every retry so far was wrong, as behind a verifier that accepts a correct answer. It shows the
attempt and the chain's retries that gave an answer the grader could read: the latest of them, or all of them.
"""

from __future__ import annotations

from dataclasses import dataclass

from retry_prompt.attempts import Attempt
from retry_prompt.conditions import (
    CONDITIONS,
    INSTRUCTIONS,
    NOTE,
    Condition,
    Prompt,
    first_prompt,
    head_kept_out,
    history_prompt,
    note_counts,
    retry_prompt,
)
from retry_prompt.problems import Item

# the passage that shows every attempt so far, each followed by the note
SEVERAL = "Here are previous attempts:"
EACH = f"<previous_attempt>\n{{attempt}}\n</previous_attempt>\n{NOTE}"


@dataclass(frozen=True)
class Arm:
    first: str  # the condition of the chain's first round (a key of conditions.CONDITIONS)
    shows: str  # of the attempts so far, a later round shows the "latest" or "all"; "": a fresh retry again
    stored: int = 1  # the stored retries of that condition that are the chain's first rounds


ARMS = {
    "fresh_again": Arm("fresh", "", stored=2),  # the two stored fresh retries are rounds one and two
    "latest_final_verdict": Arm("final_verdict", "latest"),
    "latest_trace_verdict": Arm("trace_verdict", "latest"),
    "all_final_verdict": Arm("final_verdict", "all"),
    "all_trace_verdict": Arm("trace_verdict", "all"),
    # in the chat history every attempt so far is an earlier turn
    "pt_final_note": Arm("pt_final_note", "all"),
    "pt_trace_note": Arm("pt_trace_note", "all"),
}


def later_condition(arm: str, round_: int) -> Condition:
    """The condition of an arm's later round: stored as "<arm>_r<round>", with the description that was registered
    for it hashed into its id."""
    first, shows = CONDITIONS[ARMS[arm].first], ARMS[arm].shows
    if first.layout:
        described = f"{first.registered} (once per attempt)"
    elif shows == "all":
        described = f"{SEVERAL}\n{EACH} (once per attempt so far) {{frame}}"
    else:
        described = first.text + (" | attempt: the chain's latest readable attempt" if shows else "")
    return Condition(
        f"{arm}_r{round_}", f"{first.paper}, retry {round_}", first.text, first.shows, layout=first.layout,
        registered=f"{described} | round {round_}",
    )  # fmt: skip


def so_far(first: list[dict], later: dict[int, list[dict]], arm: str, round_: int) -> list[dict] | None:
    """The chain's retries of the rounds before `round_`, oldest first. `first` holds the stored retries of the
    arm's condition in the order of their samples, `later` this experiment's own stored retries by round. None
    when the chain does not reach the round: a retry before it was correct, or a round before it was not run."""
    between = [later[k][0] for k in sorted(later) if k < round_ and later[k]]
    history = first[: ARMS[arm].stored] + between
    if len(history) != round_ - 1 or any(retry["outcome"] == "gold" for retry in history):
        return None
    return history


def with_answer(history: list[dict]) -> list[dict]:
    """The retries that gave a wrong answer the grader could read: only these are shown to a later round."""
    return [retry for retry in history if retry["outcome"] in ("w", "other")]


def shown_attempts(attempt: Attempt, history: list[dict], arm: str) -> list[dict[str, str]]:
    """The attempts a later round shows, oldest first, each as the parts "reasoning" and "final"."""
    attempts = [{"reasoning": (attempt.reasoning or "").strip(), "final": attempt.final_response}]
    attempts += [{"reasoning": retry["reasoning"], "final": retry["final"]} for retry in with_answer(history)]
    return attempts[-1:] if ARMS[arm].shows == "latest" else attempts


def several_prompt(problem: Item, with_reasoning: bool, attempts: list[dict[str, str]]) -> Prompt:
    """Every attempt so far pasted after the problem, each followed by the note, then the instruction. The prompt
    must hold each shown text and the note as `note_counts` says; without the reasonings, none of their first
    characters unless a shown text holds them."""
    system, user = first_prompt(problem).messages
    pasted = [f"{a['reasoning']}\n{a['final']}" if with_reasoning else a["final"] for a in attempts]
    shown = [a[part] for a in attempts for part in (("reasoning", "final") if with_reasoning else ("final",))]
    blocks = "\n".join(EACH.format(attempt=text) for text in pasted)
    text = f"{SEVERAL}\n{blocks} {INSTRUCTIONS['neutral']}"
    absent = [head for a in attempts for head in head_kept_out(problem, a["reasoning"], shown)]
    messages = [system, {"role": "user", "content": f"{user['content']}\n\n{text}"}]
    return Prompt(messages, [problem.problem, *shown], absent, counts=note_counts(EACH, shown, len(attempts)))


def later_prompt(problem: Item, arm: str, attempts: list[dict[str, str]]) -> Prompt:
    """The prompt of an arm's later round, given the attempts it shows (`shown_attempts`)."""
    first, shows = CONDITIONS[ARMS[arm].first], ARMS[arm].shows
    if not shows:
        return first_prompt(problem)
    if first.layout:
        return history_prompt(problem, first, attempts)
    if shows == "all":
        return several_prompt(problem, "reasoning" in first.shows, attempts)
    (latest,) = attempts  # in the place of the first round's attempt
    return retry_prompt(problem, first, latest, latest["reasoning"])


def chain_fields(attempt: Attempt, history: list[dict], arm: str, round_: int) -> dict:
    """Stored beside a later retry: its round and arm, the answers shown before it (`w`: the latest), the retries
    of its chain, and the tokens they wrote."""
    answers = [attempt.answer, *(retry["answer"] for retry in with_answer(history))]
    return {
        "round": round_,
        "arm": arm,
        "w": answers[-1],
        "w_first": attempt.answer,
        "shown_answers": answers,
        "chain_request_ids": [f"{retry['request_id']}:{retry['sample_idx']}" for retry in history],
        "n_shown_attempts": len(answers),
        "earlier_output_tokens": sum(retry["n_output_tokens"] for retry in history),
    }
