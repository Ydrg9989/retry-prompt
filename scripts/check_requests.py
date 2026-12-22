#!/usr/bin/env python
"""Request-id replay: do the experiment files and the current code still give the stored request ids?

    python scripts/check_requests.py                          # every reported store (about 135 directories)
    python scripts/check_requests.py store/stageC/E20         # one store
    python scripts/check_requests.py store/carry_core/qwen35_9b.think --jobs 1 --out /tmp/one.csv

For every directory <store>/<setting> the requests of the store's experiment files (configs/experiments/) are built
again by retry_prompt, in process, and nothing is generated. The run manifests of the directory (run-*.json) are
grouped by the arguments that selected their requests (everything except where and how a job ran: out, workers,
worker_id, shard_size, engine, ...). One row per group:

    stored     request ids of the records whose run_id belongs to the group
    rebuilt    request ids that the experiment files of the store give for the setting
    both       in stored and rebuilt
    cut        stored, not rebuilt, because the chat template cut the shown text (payload_ok false): such requests
               are skipped, and the analysis leaves their retries out
    relabelled stored, not rebuilt, because the revised grader changed the correctness of the attempt: such attempts
               get no retries (attempts.chosen), and the analysis sets them aside
    recut      stored, not rebuilt, because the runner of the time showed another problem's reasoning in the cut made
               for another attempt that got the same reasoning (store stageC/E22; see recut_for_another); the request
               that the current code builds for the same attempt is then not counted as extra
    missing    stored, not rebuilt, for no such reason
    elsewhere  rebuilt, stored by another group of the directory
    extra      rebuilt, stored nowhere in the directory
    fields     rebuilt and stored requests whose record fields differ (the fields that retry_prompt stores with a
               request, compared with the stored record)
    equal      missing = 0, extra = 0 and fields = 0

Run from the repository root with the tokenizers and the benchmarks in the local Hugging Face cache
(HF_HUB_OFFLINE=1); GPQA-Diamond is gated, access is asked for on its page. No GPU is used. Any attempt to create or
write a file under the store raises (an audit hook), so a passing run has read it only.

On our stores every row is equal: 113,352 of 115,258 stored ids are rebuilt, and the others are relabelled (1,833),
cut (64) or recut (9).

Without store/, from a copy of the outputs dataset (huggingface.co/datasets/Yiderigun/retry-prompt-outputs):

    python scripts/check_requests.py --dataset <dataset dir> --store <new dir>

The dataset withholds the texts of GPQA. A request that shows one is built with a placeholder and counts as missing
and extra, so many rows are not equal and the script exits with 1: that is the expected result. 96,162 of the 115,194
stored ids in the dataset are rebuilt; every other difference is on such a request, or on a relabelled or recut one.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
STORE = REPO / "store"

# the reported stores and the experiment files that build their requests
EXPERIMENTS = {
    "screen": ["first_attempts"],
    "aux": ["summaries"],
    "carry_core": ["conditions"],
    "carry_falsefb": ["false_note"],
    "carry_floor": ["unrelated_text_answer", "different_wrong_answer"],
    "carry_frame": ["review_instruction"],
    "carry_place": ["chat_history_without_note", "chat_history_without_note_reasoning_kept"],
    "carry_foreign": ["another_models_attempt"],
    "carry_edits": ["edited_attempts"],
    "drag_confirm": ["contextual_drag"],
    "stageC/E19b": ["equal_output_budgets", "equal_output_budgets_rerun"],
    "stageC/close": ["forced_close"],
    "stageC/E20": ["chat_history"],
    "stageC/E21": ["rewordings"],
    "stageC/E22": ["another_problems_reasoning"],
    "stageC/E23": ["half_of_the_reasoning"],
    "stageC/E25": ["more_retries_27b"],
    "stageD/E27": ["note_wording"],
    "stageD/E30": ["chat_history_gemma_kept"],
    "stageD/E32": ["unrelated_text_final_response"],
    "stageD/E33": ["summary_note"],
    "stageD/E34": ["shuffled_reasoning"],
    "stageD/E35": ["encyclopedia_text"],
    "stageD/E36": ["violated_clues"],
    "stageD/E37": ["three_retries"],
    "stageD/E38": ["three_retries_chat_history"],
    "stageD/E39": ["another_familys_reasoning"],
    "stageD/E40": ["masked_reasoning"],
    "stageD/E20scale/E20": ["chat_history_larger_models", "chat_history_larger_models_more_retries"],
    "stageD/V3judge": ["judge"],
}
# a field that the runner of the time stored with another value than today's code: (store, field) -> stored value.
# The chat-history runs of 30 Sep stored the name of the full attempt; the analysis reads final_only.
STORED_BEFORE = {("carry_place", "carrier_effective"): "trace"}
# A continuation names the retry it continues. retry_prompt writes source_store, source_request_id and
# source_sample_idx; the two runners of October used the names below, and the first did not store the store.
STORED_AS = {
    ("stageC/E19b", "source_request_id"): "core_request_id",
    ("stageC/E19b", "source_sample_idx"): "core_sample_idx",
    (
        "stageC/close",
        "source_store",
    ): "close_source",  # "core" for carry_core, else the last part of the store
}
# Fields that retry_prompt stores with a request and that some runner of the time did not: what was asked of the
# engine (the first runner), the store of a continued retry, and prev_text, which the executor joins with the output.
NOT_STORED = {"seed", "max_tokens", "prompt_sha", "max_model_len", "prev_text", "source_store"}
# fields of the problem and the request that the judge's script did not store with a judgment
NOT_STORED_WITH_A_JUDGMENT = {"source_id", "split", "payload_ok"}
# manifest arguments that say where and how a job ran, not which requests it built
RUN_ONLY = {"out", "shard_size", "engine", "gpu_mem", "max_num_seqs", "workers", "worker_id", "render_only",
            "dump_prompts", "pop_of", "cmd"}  # fmt: skip
COLUMNS = ["store", "setting", "runs", "args", "commits", "stored", "rebuilt", "both", "cut", "relabelled", "recut",
           "missing", "elsewhere", "extra", "fields", "equal", "note"]  # fmt: skip
WRITE_EVENTS = {"os.mkdir", "os.rename", "os.remove", "os.rmdir", "os.link", "os.symlink", "os.truncate"}


def refuse_store_writes(event: str, args: tuple) -> None:
    """Audit hook: stop when anything opens a file for writing, or creates, renames or removes one, under store/."""
    if event == "open":
        paths = args[:1] if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT) else ()
    else:
        paths = args[:2] if event in WRITE_EVENTS else ()
    for path in paths:
        if isinstance(path, (str, os.PathLike)) and os.path.abspath(path).startswith(f"{STORE}{os.sep}"):
            raise RuntimeError(f"the replay tried to write into the store: {event} {path}")


def watch_the_store() -> None:
    sys.addaudithook(refuse_store_writes)


def run_args(manifest: dict) -> dict:
    """The recorded arguments; the manifests of the first attempts (September) hold them at the top level."""
    if "args" in manifest:
        return manifest["args"]
    return {
        "model": f"configs/models/{manifest['model']}.yaml",
        "mode": manifest["mode"],
        **{k: manifest[k] for k in ("benchmarks", "split", "k", "seed")},
    }


def rebuild(store: str, setting: str) -> dict[str, dict]:
    """Request id -> the fields that retry_prompt stores with the request's samples, for one directory."""
    from retry_prompt import requests, settings

    experiments = requests.load_experiments(REPO / "configs" / "experiments")
    fields = {}
    for name in EXPERIMENTS[store]:
        if setting in requests.settings_of(experiments, name):
            fields |= requests.build(experiments, name, settings.load(setting), STORE)[1]
    return fields


# ---- one directory <store>/<setting> ----------------------------------------------------------------------------
def request_args(manifest: dict) -> dict:
    return {k: v for k, v in run_args(manifest).items() if k not in RUN_ONLY}


def reported(manifest: dict) -> bool:
    """First attempts and summaries: the study split only (the same directories hold the exploration runs)."""
    return manifest["stage"] not in ("screen", "aux") or request_args(manifest).get("split") == "confirm"


def skipped_on_purpose(setting: str, manifest: dict, records: list[dict]) -> tuple[set[str], set[str]]:
    """(cut, relabelled): the request ids among these stored records that the current code skips on purpose (see the
    module docstring), judged from the stored records and the revised grades of the first attempts."""
    from retry_prompt import tables
    from retry_prompt.attempts import read_first_attempts

    cut = {r["request_id"] for r in records if not r.get("payload_ok", True)}
    rest = [r for r in records if r["request_id"] not in cut]
    if not rest:
        return cut, set()
    first = read_first_attempts(
        STORE / "screen" / setting, manifest["modespec_hash"], {r["item_id"] for r in rest}
    )
    now = tables.revised(first, setting)
    # a summary request holds no correctness of the attempt it summarizes
    relabelled = {
        r["request_id"]
        for r in rest
        if "carried_correct" in r
        and r["attempt_id"] in now
        and now[r["attempt_id"]]["Z"] != int(r["carried_correct"])
    }
    return cut, relabelled


def recut_for_another(records: list[dict], missing: set[str]) -> dict[str, str]:
    """Stored request id -> attempt id, for the requests among `missing` that showed another problem's reasoning in
    another attempt's cut. The runner of 2 Oct 2026 read the cut texts into a table keyed by the first attempt they
    came from, so where two attempts of a setting got reasoning from the same first attempt, both were shown the cut
    made for one of them (9 of 976 attempts; at most 1.7% longer or shorter than their own cut). retry_prompt cuts
    the reasoning for each attempt, as the paper describes, so it does not build these nine requests. Judged from
    the stored records: the request shows reasoning that another attempt of the directory was shown too."""
    shown_to = {}
    for r in records:
        if "e22_donor_key" in r:
            shown_to.setdefault(tuple(r["e22_donor_key"]), set()).add(r["attempt_id"])
    by_id = {r["request_id"]: r for r in records}
    return {
        rid: by_id[rid]["attempt_id"]
        for rid in missing
        if len(shown_to.get(tuple(by_id[rid].get("e22_donor_key") or ()), ())) > 1
    }


def differs(store: str, stored: dict, key: str, value) -> bool:
    """Does the stored record hold another value for a field that retry_prompt writes?"""
    name = STORED_AS.get((store, key), key)
    not_stored = NOT_STORED | (NOT_STORED_WITH_A_JUDGMENT if store == "stageD/V3judge" else set())
    if name not in stored and key in not_stored:
        return False
    if name == "close_source":
        value = "core" if value == "carry_core" else value.rsplit("/", 1)[-1]
    return stored.get(name, "no such field") not in (value, STORED_BEFORE.get((store, key), value))


def check_directory(directory: Path) -> list[dict]:
    from retry_prompt.store import iter_records

    t0 = time.time()
    manifests = sorted(
        (json.loads(p.read_text()) for p in directory.glob("run-*.json")), key=lambda m: m["started"]
    )
    stored: dict[str, set[str]] = {}
    first_record: dict[str, dict] = {}
    for record in iter_records(directory):
        stored.setdefault(record["run_id"], set()).add(record["request_id"])
        first_record.setdefault(record["request_id"], record)
    everything = set().union(*stored.values())
    groups: dict[str, list[dict]] = {}
    for m in filter(reported, manifests):
        groups.setdefault(json.dumps(request_args(m), sort_keys=True), []).append(m)
    keys = [json.loads(key) for key in groups]
    varying = {k for one in keys for k in one if any(other.get(k) != one[k] for other in keys)}
    rows = []
    for key, members in groups.items():
        mine = set().union(*(stored.get(m["run_id"], set()) for m in members))
        row = {
            "store": str(directory.parent.relative_to(STORE)),
            "setting": directory.name,
            "runs": "+".join(m["run_id"] for m in members),
            "args": " ".join(f"{k}={v}" for k, v in json.loads(key).items() if k in varying),
            "commits": "+".join(dict.fromkeys(m["git_commit"][:7] for m in members)),
            "stored": len(mine),
        }
        notes = [f"rebuilt from {', '.join(EXPERIMENTS[row['store']])}"]
        try:
            fields = rebuild(row["store"], directory.name)
            rebuilt = set(fields)
        except Exception as error:  # noqa: BLE001 - a builder that stops is a result of the check, reported in the row
            rows.append(
                {**row, "equal": False, "note": f"rebuild stopped: {type(error).__name__}: {error}"[:500]}
            )
            continue
        missing, extra = mine - rebuilt, rebuilt - everything
        cut, relabelled = set(), set()
        if missing:
            cut, relabelled = skipped_on_purpose(
                directory.name, members[0], [first_record[rid] for rid in missing]
            )
            missing -= cut | relabelled
        recut = recut_for_another(list(first_record.values()), missing)
        missing -= set(recut)
        extra -= {rid for rid in extra if fields[rid]["attempt_id"] in recut.values()}
        planned = set().union(*(m.get("expected_samples", {}) for m in members))
        totals = {m["n_requests_total"] for m in members if m.get("n_requests_total") is not None}
        if totals - {len(rebuilt)}:
            notes.append(f"the manifests record {sorted(totals)} requests in total")
        if extra:
            notes.append(
                f"{len(extra & planned)} of the extra ids were planned by a run of the group and not stored"
            )
        differ = [
            rid
            for rid in mine & set(fields)
            if any(differs(row["store"], first_record[rid], k, v) for k, v in fields[rid].items())
        ]
        row.update(rebuilt=len(rebuilt), both=len(mine & rebuilt), cut=len(cut), relabelled=len(relabelled),
                   recut=len(recut), missing=len(missing), elsewhere=len(rebuilt & everything - mine), extra=len(extra),
                   fields=len(differ),
                   equal=not missing and not extra and not differ, note="; ".join(notes))  # fmt: skip
        rows.append(row)
    print(f"{directory.relative_to(STORE)}: {len(rows)} groups, {sum(r['equal'] for r in rows)} equal, "
          f"{time.time() - t0:.0f}s", file=sys.stderr, flush=True)  # fmt: skip
    return rows


def write_store(dataset: Path, store: Path) -> None:
    """The store layout of the reported runs from the outputs dataset: one directory per run and setting."""
    import pyarrow.parquet as pq

    from retry_prompt.store import write_back

    runs: dict[tuple[str, str], list[dict]] = {}
    for line in (dataset / "runs.jsonl").read_text().splitlines():
        run = json.loads(line)
        runs.setdefault((run.pop("source"), run.pop("setting")), []).append(run)
    for path in sorted(dataset.glob("*/*/*.parquet")):
        rows = pq.read_table(path).to_pylist()
        source, setting = rows[0]["source"], rows[0]["setting"]
        write_back(store / source / setting, rows, runs[(source, setting)])


def main() -> int:
    global STORE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "stores", nargs="*", help="store/<name> or store/<name>/<setting>; default: every reported store"
    )
    ap.add_argument(
        "--out", default=str(REPO / "reports" / "replay" / f"requests_{time.strftime('%Y-%m-%d')}.csv")
    )
    ap.add_argument("--jobs", type=int, default=32, help="processes, one directory each")
    ap.add_argument("--store", type=Path, default=STORE, help="where the stores are (default: store/)")
    ap.add_argument(
        "--dataset", type=Path, help="write the outputs dataset into --store first, a new directory"
    )
    a = ap.parse_args()
    STORE = a.store.resolve()
    if a.dataset:
        STORE.mkdir(parents=True)  # a new directory: nothing stored is overwritten
        write_store(a.dataset, STORE)
    os.chdir(REPO)  # the manifests hold paths relative to the repository root
    directories = []
    for store in [Path(s).resolve() for s in a.stores] or [STORE / s for s in EXPERIMENTS]:
        has_runs = any(store.glob("run-*.json"))
        directories += (
            [store] if has_runs else sorted(d for d in store.iterdir() if any(d.glob("run-*.json")))
        )
    with ProcessPoolExecutor(a.jobs, initializer=watch_the_store) as pool:
        rows = [row for rows in pool.map(check_directory, directories) for row in rows]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    unequal = [r for r in rows if not r["equal"]]
    print(f"{len(rows)} rows, {len(unequal)} not equal -> {a.out}", file=sys.stderr)
    for r in unequal:
        print("  ", *(r.get(c, "") for c in COLUMNS), sep=" | ", file=sys.stderr)
    return 1 if unequal else 0


if __name__ == "__main__":
    sys.exit(main())
