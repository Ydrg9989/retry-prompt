"""The conditions: what a retry sees of the earlier attempt (paper Section 3, Figure 2), and the one function that
builds a retry prompt.

A condition's stored name and its text are hashed into its condition id, and that into the seed and the request id of
every retry, so both are frozen. The analysis and the released tables use the stored names; `paper` gives the paper's.
"""

from __future__ import annotations

import hashlib
import json
import re
import string
import unicodedata
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from retry_prompt.problems import FORMAT_INSTRUCTION, Item

SYSTEM = "You are a careful expert problem solver."
# the instruction that ends every condition's text, by stored name
INSTRUCTIONS = {
    "neutral": "Solve the problem.",
    "review": "Review the previous attempt, identify any errors, and give a corrected final answer.",
}
ASK_AGAIN = "Please solve the problem again."  # the user turn after an attempt in the chat history
NOTE = "That attempt was judged incorrect."
FEEDBACK = "A checker found that it violates the following: {violations}."  # after the note (Appendix F)
# the note in every wording used in the study, and the opening of the checker's feedback
NOTE_SENTENCES = [
    NOTE,
    "That answer was judged incorrect.",
    "A previous attempt at this problem was judged incorrect.",
    "This attempt was checked and found to be wrong.",
    "an earlier attempt at this problem was marked incorrect.",
    "A checker found that it violates the following:",
]
SUMMARY_REQUEST = "Summarize the following solution attempt in at most 200 words, preserving its key steps and final answer.\n\n<attempt>\n{reasoning}\n{final}\n</attempt>"
HEAD = 400  # characters of the reasoning that a prompt not showing it must not hold
MODEL_TEXT = {"reasoning", "final", "summary"}  # parts written by a model: they may hold the correct answer


@dataclass(frozen=True)
class Condition:
    name: str  # stored name
    paper: str
    text: str  # pasted after the problem, with the parts of the attempt filled in; empty for a fresh retry
    shows: tuple[str, ...] = ()  # the parts its text shows: answer, reasoning, final, summary, neutral
    sources: tuple[str, ...] = ()  # what gives the parts that are not the attempt's own (shown_text.SOURCES)
    # A condition of the chat history has its own layout (assistant_turn: reasoning dropped; native: kept); its text
    # is then the user turn that follows the attempt.
    layout: str = ""
    # Conditions added after the first runs have this text hashed into their id, not text and instruction.
    registered: str = ""


CONDITIONS = {
    c.name: c
    for c in (
        Condition("fresh", "fresh retry", ""),
        Condition("verdict", "note only", "A previous attempt at this problem was judged incorrect. {frame}"),
        Condition(
            "answer",
            "answer only",
            "A previous attempt concluded that the answer is {answer}. {frame}",
            ("answer",),
        ),
        Condition(
            "answer_verdict",
            "answer only + note",
            "A previous attempt concluded that the answer is {answer}. That answer was judged incorrect. {frame}",
            ("answer",),
        ),
        Condition(
            "final",
            "final response",
            "Here is a previous attempt:\n<previous_attempt>\n{final}\n</previous_attempt>\n{frame}",
            ("final",),
        ),
        Condition(
            "final_verdict",
            "final response + note",
            "Here is a previous attempt:\n<previous_attempt>\n{final}\n</previous_attempt>\nThat attempt was judged incorrect. {frame}",
            ("final",),
        ),
        Condition(
            "trace",
            "full attempt",
            "Here is a previous attempt:\n<previous_attempt>\n{reasoning}\n{final}\n</previous_attempt>\n{frame}",
            ("reasoning", "final"),
        ),
        Condition(
            "trace_verdict",
            "full attempt + note",
            "Here is a previous attempt:\n<previous_attempt>\n{reasoning}\n{final}\n</previous_attempt>\nThat attempt was judged incorrect. {frame}",
            ("reasoning", "final"),
        ),
        Condition(
            "summary",
            "summary",
            "Here is a summary of a previous attempt:\n<summary>\n{summary}\n</summary>\n{frame}",
            ("summary",),
            ("summary",),
        ),
        Condition(
            "floor_neutral_answer",
            "unrelated text + answer",
            "Here is some text:\n<previous_attempt>\n{neutral}\n</previous_attempt>\nA previous attempt concluded that the answer is {answer}. {frame}",
            ("neutral", "answer"),
            ("unrelated_text",),
        ),
        Condition(
            "floor_neutral_answer_verdict",
            "unrelated text + answer + note",
            "Here is some text:\n<previous_attempt>\n{neutral}\n</previous_attempt>\nA previous attempt concluded that the answer is {answer}. That answer was judged incorrect. {frame}",
            ("neutral", "answer"),
            ("unrelated_text",),
        ),
        Condition(
            "floor_random_wrong",
            "a different wrong answer",
            "A previous attempt concluded that the answer is {answer}. {frame}",
            ("answer",),
            ("other_wrong_answer",),
        ),
        Condition(
            "foreign_trace",
            "another model's attempt",
            "Here is a previous attempt:\n<previous_attempt>\n{reasoning}\n{final}\n</previous_attempt>\n{frame}",
            ("reasoning", "final"),
            ("other_model",),
        ),
        Condition(
            "foreign_trace_own",
            "another model's attempt, concluding with the setting's own answer",
            "Here is a previous attempt:\n<previous_attempt>\n{reasoning}\n{final}\n</previous_attempt>\n{frame}",
            ("reasoning", "final"),
            ("other_model_own_conclusion",),
        ),
        # contextual drag: their prompts come from DRAG_TEMPLATES, with the attempt as the draft "traj1"
        Condition("cheng_direct", "contextual drag: the direct prompt", ""),
        Condition("cheng_1f", "contextual drag: one wrong draft to check", "", ("traj1",), ("own_draft",)),
        Condition(
            "cheng_2f",
            "contextual drag: two wrong drafts to check",
            "",
            ("traj1", "traj2"),
            ("own_draft", "second_wrong_attempt"),
        ),
    )
}
# The chat history with or without the note (Section 4.1): the attempt as an earlier assistant turn.
for _name, _paper, _text, _shows, _layout, _slot in (
    ("pt_final", "chat history, reasoning dropped", ASK_AGAIN, ("final",), "assistant_turn", "F"),
    ("pt_final_note", "chat history, reasoning dropped + note", f"{NOTE} {ASK_AGAIN}", ("final",), "assistant_turn", "F"),
    ("pt_trace", "chat history, reasoning kept", ASK_AGAIN, ("reasoning", "final"), "native", "reasoning slot T, F"),
    ("pt_trace_note", "chat history, reasoning kept + note", f"{NOTE} {ASK_AGAIN}", ("reasoning", "final"), "native",
     "reasoning slot T, F"),
):  # fmt: skip
    CONDITIONS[_name] = Condition(
        _name, _paper, _text, _shows, layout=_layout, registered=f"assistant[{_slot}] | user: {_text}"
    )
# Gemma 4 with its reasoning kept ran later, with the output capped at 32,768 tokens: same stored names, other ids.
for _name in ("pt_trace", "pt_trace_note"):
    _earlier = CONDITIONS[_name]
    CONDITIONS[f"{_name}_capped"] = Condition(
        _name, f"{_earlier.paper} (Gemma 4)", _earlier.text, _earlier.shows, layout="native",
        registered=f"E20 {_earlier.registered} | cap 32768",
    )  # fmt: skip

# Conditions added after the first runs, pasted after the problem like the first ones. Each id hashes the text as
# given here, without the instruction, and where one is given with the description that was registered with it.
_full, _final, _summary = CONDITIONS["trace_verdict"], CONDITIONS["final_verdict"], CONDITIONS["summary"]
_own_final = " | final response: own"
for _name, _paper, _text, _shows, _sources, _described in (
    # Section 4.2: another text in the place of the reasoning, before the attempt's own final response and the note
    ("other_item_trace_note", "another problem's reasoning + note", _full.text, _full.shows, ("other_problem",), ""),
    ("trace_first_half_note", "first half of the reasoning + note", _full.text, _full.shows, ("first_half",), ""),
    ("trace_second_half_note", "second half of the reasoning + note", _full.text, _full.shows, ("second_half",), ""),
    ("unrelated_trace_verdict", "unrelated text + final response + note", _full.text, _full.shows,
     ("unrelated_reasoning",),
     " | reasoning: unrelated text (Pride and Prejudice) of the reasoning's token length" + _own_final),
    ("domain_trace_verdict", "encyclopedia text + final response + note", _full.text, _full.shows,
     ("encyclopedia_text",),
     " | reasoning: expository text on the task family's subject, of the reasoning's token length" + _own_final),
    ("shuffled_trace_verdict", "shuffled reasoning + final response + note", _full.text, _full.shows,
     ("shuffled_reasoning",), " | reasoning: own, sentences shuffled (seed 0)" + _own_final),
    ("crossfamily_trace_verdict", "another family's reasoning + final response + note", _full.text, _full.shows,
     ("other_family",),
     " | reasoning: the setting's reasoning for a problem of another task family, cut to the reasoning's token"
     " length" + _own_final),
    ("masked_trace_verdict", "masked reasoning + final response + note", _full.text, _full.shows,
     ("answer_masked",), " | reasoning: own, every mention of the wrong answer masked" + _own_final),
    ("maskctrl_trace_verdict", "reasoning with other mentions masked + final response + note", _full.text,
     _full.shows, ("other_mentions_masked",),
     " | reasoning: own, as many other numbers or options masked" + _own_final),
    # Appendix F: the note followed by what a checker of the puzzle's rules found
    ("final_verdict_violations", "final response + note + checker feedback",
     _final.text.replace(NOTE, f"{NOTE} {FEEDBACK}"), (*_final.shows, "violations"), ("checker_feedback",), ""),
    ("trace_verdict_violations", "full attempt + note + checker feedback",
     _full.text.replace(NOTE, f"{NOTE} {FEEDBACK}"), (*_full.shows, "violations"), ("checker_feedback",), ""),
    # Appendix D, "Note wording": the notes of answer only + note and final response + note swapped
    ("answer_attempt_note", "answer only + the note of the final response",
     "A previous attempt concluded that the answer is {answer}. That attempt was judged incorrect. {frame}",
     ("answer",), (), ""),
    ("final_answer_note", "final response + the note of answer only",
     "Here is a previous attempt:\n<previous_attempt>\n{final}\n</previous_attempt>\nThat answer was judged incorrect. {frame}",
     ("final",), (), ""),
    ("summary_verdict", "summary + note", _summary.text.replace("{frame}", f"{NOTE} {{frame}}"), _summary.shows,
     _summary.sources, ""),
):  # fmt: skip
    CONDITIONS[_name] = Condition(_name, _paper, _text, _shows, _sources, registered=_text + _described)
# The central comparison in two other wordings of the passage and the note (Appendix A.1, Figure "prompts"); {X} is
# the attempt as shown. The wordings end with their own instruction.
REWORDINGS = {
    "w2": "Below is an earlier solution attempt.\n<earlier_attempt>\n{X}\n</earlier_attempt>\n"
    "This attempt was checked and found to be wrong. Work out the problem.",
    "w3": "Note: an earlier attempt at this problem was marked incorrect. The attempt is shown between the lines "
    "below.\n-----\n{X}\n-----\nNow solve the problem.",
}
for _wording, _text in REWORDINGS.items():
    for _name, _paper, _attempt, _shows in (
        (f"final_note_{_wording}", "final response + note", "{final}", ("final",)),
        (f"trace_note_{_wording}", "full attempt + note", "{reasoning}\n{final}", ("reasoning", "final")),
    ):
        CONDITIONS[_name] = Condition(
            _name,
            f"{_paper}, wording {_wording[1]}",
            _text.replace("{X}", _attempt),
            _shows,
            registered=_text,
        )

# Contextual drag (Appendix C): the prompts of Cheng et al. (2026) in place of ours, with the instruction "cheng".
# Per condition, the name of their template for a math problem or puzzle, and for a multiple-choice problem.
DRAG_TEMPLATES = {
    "cheng_direct": ("qwen_math_prompt", "qa_mc_prompt"),
    "cheng_1f": ("1f", "1f_qa_mc"),
    "cheng_2f": ("2f", "2f_qa_mc"),
}


@dataclass(frozen=True)
class Prompt:
    messages: list[dict]
    present: list[str]  # texts the rendered prompt must hold
    absent: list[str]  # texts it must not hold
    # texts of an earlier assistant turn: a chat template may cut them, and such a request is skipped
    earlier_turn: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)  # texts it must hold exactly so many times


def condition_id(
    condition: Condition, instruction: str = "neutral", layout: str = "user", prompt: Prompt | None = None
) -> str:
    """Stored with every retry, and part of its seed: the stored names of the condition, the instruction and the
    layout, and the two texts ("none": the attempt is not labelled as the model's own or another's). For
    contextual drag: the condition's name and the first 400 characters of the prompt, so one id per problem."""
    if instruction == "cheng":
        return hashlib.sha256(
            f"{condition.name}\x1f{prompt.messages[0]['content'][:400]}".encode()
        ).hexdigest()
    hashed = condition.registered or f"{condition.text}\x1f{INSTRUCTIONS[instruction]}"
    texts = hashlib.sha256(hashed.encode()).hexdigest()
    return hashlib.sha256(
        f"{condition.name}\x1f{instruction}\x1f{layout}\x1fnone\x1f{texts}".encode()
    ).hexdigest()


def normalized(text: str) -> str:
    """Whitespace collapsed and Unicode composed, as tokenizers compose characters when they encode a text: the
    form in which a prompt is searched for a text."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def with_options(problem: Item) -> str:
    """The problem, followed by its lettered options if it is multiple choice."""
    if problem.answer_space.kind != "mc":
        return problem.problem
    letters = string.ascii_uppercase
    options = "\n".join(f"{letters[k]}. {t}" for k, t in enumerate(problem.answer_space.options))
    return f"{problem.problem}\n\n{options}"


def problem_text(problem: Item) -> str:
    """The user turn of a first attempt: the answer format, then the problem with its options."""
    answer_format = FORMAT_INSTRUCTION[problem.answer_space.kind]
    return f"Solve the following problem. {answer_format}\nProblem:\n{with_options(problem)}"


def first_prompt(problem: Item) -> Prompt:
    """The prompt of a first attempt, and of a fresh retry. The correct answer must not be in it (a multiple-choice
    problem shows it among its options)."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": problem_text(problem)},
    ]
    absent = [] if problem.answer_space.kind == "mc" else [f"\\boxed{{{problem.gold}}}"]
    return Prompt(messages, [problem.problem], absent)


def head_kept_out(problem: Item, reasoning: str, shown: list[str]) -> list[str]:
    """The first characters of a reasoning, unless the problem or a shown text holds them."""
    head = reasoning[:HEAD]
    return [head] if head and not any(head in text for text in [problem.problem, *shown]) else []


def kept_out(problem: Item, shows: tuple[str, ...], parts: dict[str, str], own_reasoning: str) -> list[str]:
    """What a retry prompt that shows these parts must not hold: the correct answer as in a first attempt, unless a
    shown part was written by a model; the first characters of the attempt's own reasoning, unless the problem or
    a shown part holds them (as the reasoning itself does where it is shown)."""
    absent = [] if MODEL_TEXT & set(shows) else list(first_prompt(problem).absent)
    return absent + head_kept_out(problem, own_reasoning, [parts[name] for name in shows])


def note_counts(text: str, shown: list[str], times: int = 1) -> dict[str, int]:
    """How often a prompt must hold each wording of the note: as often as the condition's `text` has it (`times`
    over, where the text is repeated for several attempts), and wherever a shown text holds it. A later retry
    often quotes the note it saw, and such a retry can be shown in turn."""
    held = [normalized(part) for part in shown]
    return {
        sentence: times * text.count(sentence) + sum(part.count(normalized(sentence)) for part in held)
        for sentence in NOTE_SENTENCES
    }


@cache
def drag_templates() -> dict[str, str]:
    """The prompt templates of Cheng et al., vendored under configs/contextual_drag/ (Apache-2.0)."""
    directory = Path(__file__).resolve().parents[1] / "configs" / "contextual_drag"
    names = ("1f_templates.json", "2f_templates.json", "init_response_prompt_templates.json")
    loaded = [json.loads(directory.joinpath(name).read_text(encoding="utf-8")) for name in names]
    return {key: text for templates in loaded for key, text in templates.items()}


def drag_prompt(problem: Item, condition: Condition, parts: dict[str, str]) -> Prompt:
    """A prompt of the contextual-drag protocol: one user turn without a system prompt, with the problem and the
    drafts the condition shows written into the template."""
    math, multiple_choice = DRAG_TEMPLATES[condition.name]
    template = drag_templates()[multiple_choice if problem.answer_space.kind == "mc" else math]
    text = template.replace("{arg_problem}", with_options(problem))
    for name in condition.shows:
        text = text.replace(f"{{arg_{name}}}", parts[name])
    shown = [parts[name] for name in condition.shows]
    return Prompt([{"role": "user", "content": text}], [problem.problem, *shown], [])


def history_prompt(problem: Item, condition: Condition, attempts: list[dict[str, str]]) -> Prompt:
    """A retry in the chat history (Section 4.1): each of the attempts (oldest first; one, except in later rounds)
    as an earlier assistant turn, its reasoning dropped or kept in the form the model itself writes it
    (settings.Setting.render), each followed by the condition's text as a user turn. The prompt must hold the
    final responses and that text, the note as `note_counts` says, a kept reasoning as often as the shown texts
    hold it (once, unless a later attempt repeats it), and nothing that `kept_out` names."""
    kept = condition.layout == "native"
    turns = [(parts["reasoning"].strip(), parts["final"]) for parts in attempts]
    shown = [text for turn in turns for text in (turn if kept else turn[1:])]
    counts = note_counts(condition.text, shown, len(turns))
    messages, absent = list(first_prompt(problem).messages), []
    for reasoning, final in turns:
        earlier = {"role": "assistant", "content": final}
        if kept:
            earlier["reasoning_as_written"] = reasoning
            counts[reasoning] = sum(normalized(text).count(normalized(reasoning)) for text in shown)
        absent += head_kept_out(problem, reasoning, shown)
        messages += [earlier, {"role": "user", "content": condition.text}]
    finals = [final for _, final in turns]
    return Prompt(messages, [problem.problem, *finals, condition.text], absent, counts=counts)


def retry_prompt(
    problem: Item,
    condition: Condition,
    parts: dict[str, str],
    own_reasoning: str,
    instruction: str = "neutral",
    layout: str = "user",
) -> Prompt:
    """The prompt of a retry. A fresh retry has the prompt of a first attempt. `parts` fill the condition's text;
    `own_reasoning` is the attempt's reasoning, whether a part or not. The layouts, by stored name:

    user            the condition's text, with the parts filled in, pasted after the problem
    assistant_turn  the chat history: the final response as an earlier assistant turn, then a request to solve the
                    problem again (the condition's text is not used)
    native          the same, with the reasoning in the chat template's place for it

    The prompt must hold every part it shows, none of `kept_out`, and in the layout "user" each wording of the
    note as `note_counts` says. With the instruction "cheng" the prompt is
    that of the contextual-drag protocol instead (`drag_prompt`); a condition with a layout of its own has the
    prompt of `history_prompt`."""
    if instruction == "cheng":
        return drag_prompt(problem, condition, parts)
    if condition.layout:
        return history_prompt(problem, condition, [parts])
    first = first_prompt(problem)
    if not condition.text:
        return first
    system, user = first.messages
    if layout == "user":
        text = condition.text.format(frame=INSTRUCTIONS[instruction], **parts)
        messages = [system, {"role": "user", "content": f"{user['content']}\n\n{text}"}]
        shown = [parts[name] for name in condition.shows if parts[name]]
        absent = kept_out(problem, condition.shows, parts, own_reasoning)
        return Prompt(messages, [problem.problem, *shown], absent, counts=note_counts(condition.text, shown))
    earlier, shows = {"role": "assistant", "content": parts["final"]}, ("final",)
    if layout == "native":
        earlier["reasoning"], shows = parts["reasoning"], ("reasoning", "final")
    ask = ASK_AGAIN if instruction == "neutral" else INSTRUCTIONS[instruction]
    shown = [parts[name] for name in shows if parts[name]]
    return Prompt(
        [system, user, earlier, {"role": "user", "content": ask}],
        [problem.problem],
        kept_out(problem, shows, parts, own_reasoning),
        earlier_turn=shown,
    )


def summary_prompt(parts: dict[str, str]) -> Prompt:
    """The separate call in which a model summarizes its own attempt; the condition "summary" shows the result."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": SUMMARY_REQUEST.format(**parts)},
    ]
    return Prompt(messages, [t for t in (parts["reasoning"], parts["final"]) if t], [])
