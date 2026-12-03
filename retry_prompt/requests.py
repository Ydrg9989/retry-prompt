"""From a prompt to a request, and the request lists of an experiment: first attempts, the summary call, or the
retries of some conditions (paper Section 3).

Every request is closed the same way (`request`): the prompt is rendered with the setting's chat template and checked,
a prompt that leaves too little of the context window is skipped, and the request id is the hash of everything that
decides its samples. The seed formulas and the stored field names are frozen: stored samples are found by their
request id, and the analysis reads the fields.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import yaml

from retry_prompt import continuation, rounds, settings, verifiers
from retry_prompt.attempts import Attempt, chosen, read_first_attempts, sample, seed_from, stratify
from retry_prompt.conditions import (
    CONDITIONS,
    Prompt,
    condition_id,
    first_prompt,
    normalized,
    retry_prompt,
    summary_prompt,
)
from retry_prompt.engine import GenRequest, make_request_id
from retry_prompt.grading import current_verdict
from retry_prompt.problems import Item, assign_splits, load_benchmarks
from retry_prompt.settings import Setting
from retry_prompt.shown_text import (
    UNUSABLE,
    edited_copies,
    fill,
    other_answers,
    other_attempts,
    other_reasonings,
    own_parts,
    usable_summaries,
)
from retry_prompt.store import iter_records

MIN_OUTPUT = 2048  # tokens of the context window that a prompt must leave for the output
# encyclopedia articles per task family (math, mc, puzzle), with their revisions and licences
ARTICLES = Path(__file__).resolve().parents[1] / "configs" / "encyclopedia"


class IntegrityError(ValueError):
    """A rendered prompt does not hold what it must, or holds what it must not."""


def check(rendered: str, prompt: Prompt, what: str) -> None:
    rendered = normalized(rendered)
    for text in prompt.present:
        if normalized(text) not in rendered:
            raise IntegrityError(f"{what}: the prompt lacks {text[:80]!r}")
    for text in prompt.absent:
        if normalized(text) in rendered:
            raise IntegrityError(f"{what}: the prompt holds {text[:80]!r}")
    for text, times in prompt.counts.items():
        found = rendered.count(normalized(text))
        if found != times:
            raise IntegrityError(f"{what}: the prompt holds {text[:80]!r} {found} times, not {times}")


def request(
    setting: Setting,
    prompt: Prompt,
    seed: int,
    samples: int,
    max_tokens: int,
    what: str,
    window: int | None = None,
) -> GenRequest | None:
    """The request for `samples` outputs of `prompt`. None when the chat template cut the text of an earlier turn
    (Qwen3.5 keeps only what follows the last "</think>" of an assistant turn), or when the prompt leaves less than
    MIN_OUTPUT tokens of the context window (the setting's, unless an experiment runs with a larger `window`)."""
    ids = setting.render(prompt.messages)
    rendered = setting.template.decode(ids)
    if any(normalized(text) not in normalized(rendered) for text in prompt.earlier_turn):
        return None
    check(rendered, prompt, what)
    if len(ids) + MIN_OUTPUT > (window or setting.window):
        return None
    sampling = setting.spec.spec.sampling
    request_id = make_request_id(
        setting.config.revision, setting.hash, ids, sampling, seed, samples, max_tokens
    )
    return GenRequest(request_id, ids, samples, max_tokens, sampling, seed, setting.template.stop_token_ids())


def request_fields(made: GenRequest, setting: Setting, window: int | None = None) -> dict:
    """Stored with the samples of every request: what was asked of the engine."""
    return {
        "n_prompt_tokens": len(made.prompt_token_ids),
        "payload_ok": True,
        "seed": made.seed,
        "max_tokens": made.max_tokens,
        "prompt_sha": hashlib.sha256(json.dumps(made.prompt_token_ids).encode()).hexdigest(),
        "max_model_len": window or setting.window,
    }


def problem_fields(problem: Item) -> dict:
    return {
        "item_id": problem.item_id,
        "benchmark": problem.benchmark,
        "source_id": problem.source_id,
        "split": problem.split,
        "kind": problem.answer_space.kind,
    }


def first_attempt_requests(
    setting: Setting, problems: Iterable[Item], samples: int, seed: int
) -> tuple[list[GenRequest], dict[str, dict]]:
    requests, records = [], {}
    for problem in problems:
        cap = setting.spec.spec.caps.for_kind(problem.answer_space.kind)
        made = request(
            setting, first_prompt(problem), seed_from(seed, problem.item_id, setting.hash), samples, cap,
            f"first attempt at {problem.benchmark}/{problem.source_id}",
        )  # fmt: skip
        if made is None:
            continue
        requests.append(made)
        records[made.request_id] = {
            "option_permutation": None,
            **problem_fields(problem),
            **request_fields(made, setting),
        }
    return requests, records


def summary_requests(
    setting: Setting, problems: dict[str, Item], attempts: Iterable[Attempt], max_tokens: int, seed: int
) -> tuple[list[GenRequest], dict[str, dict]]:
    """One summary call per attempt."""
    requests, records = [], {}
    for attempt in attempts:
        problem = problems[attempt.problem_id]
        made = request(
            setting, summary_prompt(own_parts(attempt)),
            seed_from(seed, attempt.attempt_id, "summary", setting.hash), 1, max_tokens,
            f"summary of attempt {attempt.attempt_id[:12]}",
        )  # fmt: skip
        if made is None:
            continue
        requests.append(made)
        records[made.request_id] = {
            **problem_fields(problem),
            "attempt_id": attempt.attempt_id,
            "aux_kind": "summary",
            "gold": problem.gold,
            **request_fields(made, setting),
        }
    return requests, records


def retry_fields(
    problem: Item, attempt: Attempt, condition, instruction: str, layout: str, shown: str
) -> dict:
    """Stored with the samples of a retry: its problem, its attempt and what it was shown (stored names)."""
    fields = {
        **problem_fields(problem),
        "attempt_id": attempt.attempt_id,
        "carried_correct": attempt.correct_at_selection,
        "w": attempt.answer,
        "p_hat_cf": attempt.p_hat_cf,
        "bin": attempt.level,
        "sel_weight": attempt.selection_weight,
        "carrier": condition.name,
        "carrier_effective": condition.name,
        "frame": instruction,
        "placement": layout,
        "attribution": "none",
        "condition_id": shown,
        **({"edit_type": "none", "parent_attempt_id": attempt.attempt_id} | attempt.edit_fields),
    }
    if layout == "assistant_turn" and not condition.layout:
        # the first runs gave the full attempt's name to a final response in the chat history; the chat templates
        # drop the reasoning of an earlier turn
        fields["carrier_effective"] = "final_only"
    if instruction == "cheng":  # the stored records of contextual drag have no such field
        del fields["attribution"]
    return fields


# what an experiment file of kind "retries" may leave out
RETRIES = {
    "benchmarks": None,  # only the sampled attempts at problems of these benchmarks
    "attempts": "all",  # of these: all, wrong or correct
    "first": None,  # only the first so many of them, in selection order
    "with_attempts_of": None,  # and the attempts that this other experiment retries
    "edits": [],  # also retry these edited copies of each (wrong) attempt
    "only_with_thinking": [],  # conditions not run in settings without thinking
    "only_wrong": [],  # conditions not run on correct attempts
    "not_run": {},  # per setting, conditions not run on it
    "skip": [],  # attempts whose texts cannot be shown: names of shown_text.UNUSABLE
    "instruction": "neutral",
    "layout": "user",  # of the conditions without a layout of their own
    "max_tokens": None,  # an output cap below the setting's
    "seed_salt": "",  # appended to the seeded text, where later runs repeat a condition of earlier ones
    "window": {},  # per setting, a context window larger than its own
    # only the requests whose prompt and output cap do not fit into the setting's own window
    "only_cut_by_window": False,
}
# what an experiment file of kind "continuations" may leave out
CONTINUATIONS = {"conditions": [], "window": {}}


def retry_request(
    setting: Setting, problem: Item, attempt: Attempt, key: str, material: dict, experiment: dict
) -> tuple[GenRequest, dict] | None:
    """The request for the retries of one attempt under the condition `key`, and the fields stored with them.
    None when a source of the condition has nothing for the attempt (shown_text.fill reads the sources from
    `material`), when the texts to show are unusable by one of the experiment's `skip` rules, when `request` gives
    none, or when the experiment wants only the requests that its larger window was needed for and this one fits
    into the setting's own. A source can replace the stored answer `w` by the one it shows."""
    condition, instruction, seed = CONDITIONS[key], experiment["instruction"], experiment["seed"]
    layout, window = condition.layout or experiment["layout"], experiment["window"].get(setting.name)
    cap = setting.spec.spec.caps.for_kind(problem.answer_space.kind)
    cap = min(cap, experiment["max_tokens"] or cap)
    filled = fill(condition, attempt, problem, material, seed, experiment["skip"])
    if filled is None:
        return None
    parts, about_parts = filled
    prompt = retry_prompt(problem, condition, parts, attempt.reasoning or "", instruction, layout)
    shown = condition_id(condition, instruction, layout, prompt)
    salted = setting.hash + experiment["seed_salt"]
    what = f"{key} of attempt {attempt.attempt_id[:12]}"
    retry_seed = seed_from(seed, attempt.attempt_id, shown, salted)
    made = request(setting, prompt, retry_seed, experiment["samples"], cap, what, window)
    if made is None:
        return None
    if experiment["only_cut_by_window"] and len(made.prompt_token_ids) + cap <= setting.window:
        return None
    fields = {
        **retry_fields(problem, attempt, condition, instruction, layout, shown),
        **request_fields(made, setting, window),
        **about_parts,
    }
    return made, fields


def retry_requests(
    setting: Setting,
    problems: dict[str, Item],
    attempts: Iterable[Attempt],
    conditions: list[str],
    material: dict,
    experiment: dict,
) -> tuple[list[GenRequest], dict[str, dict]]:
    """Per attempt and condition, the request for the retries (`retry_request`), under the options of an
    experiment file (the keys of RETRIES, `samples` and `seed`)."""
    requests, records = [], {}
    for attempt in attempts:
        for key in conditions:
            if attempt.correct_at_selection and key in experiment["only_wrong"]:
                continue
            made = retry_request(setting, problems[attempt.problem_id], attempt, key, material, experiment)
            if made is not None:
                requests.append(made[0])
                records[made[0].request_id] = made[1]
    return requests, records


# ---- from the experiment files to the requests -----------------------------------------------------------------
def load_experiments(directory: Path) -> dict[str, dict]:
    """The experiment files of a directory by name. They belong together: first_attempts.yaml says which problems
    each setting answers and how many attempts are sampled, and the other experiments retry those attempts."""
    return {p.stem: yaml.safe_load(p.read_text()) for p in sorted(Path(directory).glob("*.yaml"))}


def study_problems(benchmarks: list[str]) -> dict[str, Item]:
    """The study problems of these benchmarks by id ("confirm" is the stored name of the study split)."""
    return {p.item_id: p for p in assign_splits(load_benchmarks(benchmarks)) if p.split == "confirm"}


def settings_of(experiments: dict[str, dict], name: str) -> list[str]:
    """The settings an experiment runs on: those it lists, or every setting of first_attempts.yaml."""
    return list(experiments[name].get("settings") or experiments["first_attempts"]["settings"])


def first_attempts_of(
    experiments: dict[str, dict], store: Path, problems: dict[str, Item], names: Iterable[str]
) -> dict[str, dict[str, list[dict]]]:
    """The stored first attempts of these settings at these problems, by setting."""
    directory = store / experiments["first_attempts"]["store"]
    return {
        name: read_first_attempts(directory / name, settings.specification(name)[1].hash(), set(problems))
        for name in names
    }


def other_answers_of(
    experiments: dict[str, dict], setting: Setting, store: Path, problems: dict[str, Item]
) -> dict[str, list[str]]:
    """The other answers to each problem (shown_text.other_answers), from the first attempts of every setting
    with the same problems."""
    asked = {name: design["problems"] for name, design in experiments["first_attempts"]["settings"].items()}
    same = [name for name in asked if asked[name] == asked[setting.name]]
    return other_answers(problems, first_attempts_of(experiments, store, problems, same).values())


def other_models(experiments: dict[str, dict], setting: Setting) -> list[str]:
    """The settings whose attempts can stand in for this setting's: other models, with thinking on or off alike."""
    specifications = {
        name: settings.specification(name) for name in experiments["first_attempts"]["settings"]
    }
    return [
        name
        for name, (config, spec) in specifications.items()
        if config.name != setting.config.name and spec.spec.thinking == setting.spec.spec.thinking
    ]


def load_material(
    experiments: dict[str, dict],
    conditions: list[str],
    setting: Setting,
    store: Path,
    problems: dict[str, Item],
    first_attempts: dict[str, list[dict]],
) -> dict:
    """What the sources of these conditions read (shown_text). `first_attempts` are the setting's own."""
    needed = {source for name in conditions for source in CONDITIONS[name].sources}
    material = {"count_tokens": setting.count_tokens, "first_attempts": first_attempts}
    if "summary" in needed:
        directory = store / experiments["summaries"]["store"] / setting.name
        material["summaries"] = usable_summaries(iter_records(directory))
    if "other_wrong_answer" in needed:
        material["other_answers"] = other_answers_of(experiments, setting, store, problems)
    if needed & {"other_model", "other_model_own_conclusion"}:
        others = other_models(experiments, setting)
        material["other_attempts"] = other_attempts(first_attempts_of(experiments, store, problems, others))
    if "encyclopedia_text" in needed:
        material["articles"] = {
            path.stem: json.loads(path.read_text()) for path in sorted(ARTICLES.glob("*.json"))
        }
    if needed & {"other_problem", "other_family"}:
        material["other_reasonings"] = other_reasonings(
            first_attempts, problems, setting.name, setting.count_tokens
        )
    return material


def retries_of(
    experiments: dict[str, dict],
    name: str,
    setting: Setting,
    store: Path,
    problems: dict[str, Item],
    first_attempts: dict[str, list[dict]],
    sampled: list[Attempt],
) -> tuple[list[GenRequest], dict[str, dict]]:
    """The retry requests of experiment `name` on the setting's sampled attempts."""
    experiment = RETRIES | experiments[name]
    in_scope = experiment["benchmarks"] or {a.benchmark for a in sampled}
    attempts = chosen(
        [a for a in sampled if a.benchmark in in_scope], experiment["attempts"], experiment["first"]
    )
    if experiment["with_attempts_of"]:
        other = RETRIES | experiments[experiment["with_attempts_of"]]
        ours = {a.attempt_id for a in attempts}
        attempts += [
            a for a in chosen(sampled, other["attempts"], other["first"]) if a.attempt_id not in ours
        ]
    if experiment["edits"]:
        if experiment["attempts"] != "wrong":
            raise ValueError(f"experiment {name}: edits are made of wrong attempts only")
        replacing = "conclusion_redirected" in experiment["edits"]
        pool = other_answers_of(experiments, setting, store, problems) if replacing else {}
        attempts = edited_copies(attempts, problems, experiment["edits"], pool, experiment["seed"])
    not_run = [*experiment["not_run"].get(setting.name, [])]
    if not setting.spec.spec.thinking:
        not_run += experiment["only_with_thinking"]
    conditions = [c for c in experiment["conditions"] if c not in not_run]
    material = load_material(experiments, conditions, setting, store, problems, first_attempts)
    return retry_requests(setting, problems, attempts, conditions, material, experiment)


def continuations_of(
    experiments: dict[str, dict], name: str, setting: Setting, store: Path
) -> tuple[list[GenRequest], dict[str, dict]]:
    """The requests of experiment `name` that continue stored retries of the experiments it lists under `of`
    (continuation.continuations). A continuation is stored with the fields of the retry it continues, the store
    that holds the retry, and what was asked of the engine; `n_prompt_tokens` stays the length of the retry's
    prompt."""
    experiment = CONTINUATIONS | experiments[name]
    window = experiment["window"].get(setting.name, setting.window)
    requests, records = [], {}
    for source in experiment["of"]:
        if setting.name not in settings_of(experiments, source):
            continue
        built, fields = build(experiments, source, setting, store)
        source_store = experiments[source]["store"]
        made = continuation.continuations(
            setting, {r.request_id: r for r in built}, fields,
            iter_records(store / source_store / setting.name), experiment, window,
        )  # fmt: skip
        for request, link in made:
            about = fields[link["source_request_id"]]
            requests.append(request)
            records[request.request_id] = {
                **about,
                **request_fields(request, setting, window),
                "n_prompt_tokens": about["n_prompt_tokens"],
                "source_store": source_store,
                **link,
            }
    return requests, records


def read_retries(directory: Path, names: set[str]) -> dict[tuple[str, str], list[dict]]:
    """(attempt id, stored condition name) -> the stored retries of wrong attempts under these conditions, each
    with the revised grader's outcome and answer, in the order of their requests and samples. A retry without a
    grade is an error: a round is graded before the next one is built."""
    grades = {(g["request_id"], g["sample_idx"]): g for g in iter_records(directory / "verdicts")}
    retries = defaultdict(list)
    for r in iter_records(directory):
        if r["carrier"] not in names or r["carried_correct"] or r["edit_type"] != "none":
            continue
        key = (r["request_id"], r["sample_idx"])
        if key not in grades:
            raise ValueError(f"retry {key[0][:12]}:{key[1]} in {directory} has no grade")
        revised = current_verdict(r, grades[key], w=r["w"])
        retries[(r["attempt_id"], r["carrier"])].append({
            "request_id": r["request_id"],
            "sample_idx": r["sample_idx"],
            "reasoning": (r["reasoning_text"] or "").strip(),
            "final": r["final_text"] or "",
            "outcome": revised["category"],
            "answer": revised["parsed_answer"],
            # a continuation counts what the retry it continues wrote
            "n_output_tokens": r.get("n_output_tokens_total", r["n_output_tokens"]),
        })  # fmt: skip
    for stored in retries.values():
        stored.sort(key=lambda retry: (retry["request_id"], retry["sample_idx"]))
    return retries


def later_request(
    setting: Setting,
    problem: Item,
    attempt: Attempt,
    arm: str,
    round_: int,
    history: list[dict],
    experiment: dict,
) -> tuple[GenRequest, dict] | None:
    """The request of one later retry of a chain (rounds.py) and the fields stored with it: one sample. None when
    a shown text is unusable by one of the experiment's `skip` rules, when an attempt whose reasoning the chat
    history keeps has none, or when `request` gives none."""
    first, condition = CONDITIONS[rounds.ARMS[arm].first], rounds.later_condition(arm, round_)
    attempts = rounds.shown_attempts(attempt, history, arm)
    for parts in attempts:
        shown = [parts[name] for name in first.shows]
        if any(UNUSABLE[rule](parts, shown) for rule in experiment["skip"]):
            return None
    if first.layout == "native" and not all(parts["reasoning"] for parts in attempts):
        return None
    layout = condition.layout or "user"
    shown_id = condition_id(condition, "neutral", layout)
    salted = setting.hash + experiment["seed_salt"].format(round=round_)
    cap = setting.spec.spec.caps.for_kind(problem.answer_space.kind)
    what = f"{condition.name} of attempt {attempt.attempt_id[:12]}"
    seed = seed_from(experiment["seed"], attempt.attempt_id, shown_id, salted)
    made = request(setting, rounds.later_prompt(problem, arm, attempts), seed, 1, cap, what)
    if made is None:
        return None
    fields = {
        **retry_fields(problem, attempt, condition, "neutral", layout, shown_id),
        **request_fields(made, setting),
        **rounds.chain_fields(attempt, history, arm, round_),
    }
    return made, fields


def rounds_of(
    experiments: dict[str, dict],
    name: str,
    setting: Setting,
    store: Path,
    problems: dict[str, Item],
    sampled: list[Attempt],
) -> tuple[list[GenRequest], dict[str, dict]]:
    """The later retries of experiment `name` on the setting's wrong attempts: per arm and round, one request for
    every chain that reaches the round (rounds.so_far). The first rounds are the stored retries of the experiment
    named under `of`; the rounds between are read from this experiment's own store, so a round can be built once
    the one before it is stored and graded."""
    experiment = experiments[name]
    arms, later_rounds = experiment["arms"], experiment["rounds"]
    first_names = {CONDITIONS[rounds.ARMS[arm].first].name for arm in arms}
    first = read_retries(store / experiments[experiment["of"]]["store"] / setting.name, first_names)
    own = store / experiment["store"] / setting.name
    before = {f"{arm}_r{k}" for arm in arms for k in later_rounds[:-1]}
    later = read_retries(own, before) if own.exists() else {}
    requests, records = [], {}
    for attempt in chosen(sampled, "wrong", None):
        for arm in arms:
            stored = first.get((attempt.attempt_id, CONDITIONS[rounds.ARMS[arm].first].name), [])
            mine = {k: later.get((attempt.attempt_id, f"{arm}_r{k}"), []) for k in later_rounds}
            for round_ in later_rounds:
                history = rounds.so_far(stored, mine, arm, round_)
                if history is None:
                    continue
                problem = problems[attempt.problem_id]
                made = later_request(setting, problem, attempt, arm, round_, history, experiment)
                if made is not None:
                    requests.append(made[0])
                    records[made[0].request_id] = made[1]
    return requests, records


def sampled_attempts(
    experiments: dict[str, dict], name: str, setting_hash: str, store: Path
) -> tuple[dict[str, Item], dict[str, list[dict]], list[Attempt]]:
    """For the setting `name`: its study problems, its stored first attempts and the attempts sampled from them."""
    first = experiments["first_attempts"]
    design = first["settings"][name]
    problems = study_problems(first["problems"][design["problems"]])
    rows = read_first_attempts(store / first["store"] / name, setting_hash, set(problems))
    sampled = stratify(sample(rows, name, first["seed"]), design["wrong"], design["correct"], first["seed"])
    return problems, rows, sampled


def judgments_of(
    experiments: dict[str, dict], name: str, setting: Setting, store: Path
) -> tuple[list[GenRequest], dict[str, dict]]:
    """The requests of experiment `name` in which the setting judges, one by one, the sampled attempts of the
    settings listed under `of` (verifiers.judge_prompt). The seed of a judgment is the hash of the experiment's
    `seed_salt` and the attempt's id. An attempt is left out when its prompt does not leave the whole output cap
    of the context window."""
    experiment = experiments[name]
    requests, records = [], {}
    for judged in experiment["of"]:
        judged_hash = settings.specification(judged)[1].hash()
        problems, _, sampled = sampled_attempts(experiments, judged, judged_hash, store)
        for attempt in chosen(sampled, "all", None):
            problem = problems[attempt.problem_id]
            made = request(
                setting, verifiers.judge_prompt(problem, attempt.final_response),
                seed_from(experiment["seed_salt"], attempt.attempt_id), 1, experiment["max_tokens"],
                f"judgment of attempt {attempt.attempt_id[:12]}",
            )  # fmt: skip
            if made is None or len(made.prompt_token_ids) + made.max_tokens > setting.window:
                continue
            requests.append(made)
            records[made.request_id] = {
                "attempt_model_mode": judged,
                "attempt_id": attempt.attempt_id,
                **problem_fields(problem),
                "carried_correct": attempt.correct_at_selection,
                "bin": attempt.level,
                "sel_weight": attempt.selection_weight,
                **request_fields(made, setting),
            }
    return requests, records


def build(
    experiments: dict[str, dict], name: str, setting: Setting, store: Path
) -> tuple[list[GenRequest], dict[str, dict]]:
    """The requests of experiment `name` for one setting, and per request id the fields stored with its samples.
    `store` holds one directory per experiment, with one directory per setting."""
    experiment = experiments[name]
    if setting.name not in settings_of(experiments, name):
        raise ValueError(f"experiment {name} does not run on {setting.name}")
    if experiment["kind"] == "continuations":
        return continuations_of(experiments, name, setting, store)
    if experiment["kind"] == "judgments":
        return judgments_of(experiments, name, setting, store)
    if experiment["kind"] == "first attempts":
        design = experiments["first_attempts"]["settings"][setting.name]
        problems = study_problems(experiments["first_attempts"]["problems"][design["problems"]])
        return first_attempt_requests(setting, problems.values(), experiment["samples"], experiment["seed"])
    problems, rows, attempts = sampled_attempts(experiments, setting.name, setting.hash, store)
    if experiment["kind"] == "summaries":
        return summary_requests(setting, problems, attempts, experiment["max_tokens"], experiment["seed"])
    if experiment["kind"] == "rounds":
        return rounds_of(experiments, name, setting, store, problems, attempts)
    if experiment["kind"] != "retries":
        raise ValueError(f"experiment {name}: unknown kind {experiment['kind']!r}")
    return retries_of(experiments, name, setting, store, problems, rows, attempts)
