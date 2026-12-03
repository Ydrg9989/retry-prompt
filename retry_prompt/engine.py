"""Generation: a request, the engines that answer it (vLLM, or a fake one for tests), and the run that stores the
outputs of the requests a store does not hold yet.

A request id is the hash of everything that decides the outputs: the model revision, the setting, the prompt token
ids, the sampling settings, the seed, the number of samples and the output cap. Stored outputs are found by it.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from retry_prompt.settings import EngineCfg, Sampling
from retry_prompt.store import stored_samples, write_records

# ---- requests and engines ------------------------------------------------------------------------------------------
LOGPROB_TAIL = 256  # top-5 logprobs are kept for the last N output tokens (the final-answer span lives there)


@dataclass(frozen=True)
class GenRequest:
    request_id: str
    prompt_token_ids: list[int]
    n: int
    max_tokens: int
    sampling: Sampling
    seed: int
    stop_token_ids: list[int] = field(default_factory=list)


@dataclass
class RawSample:
    request_id: str
    sample_idx: int
    token_ids: list[int]
    text: str  # decoded with skip_special_tokens=False so reasoning delimiters survive
    n_output_tokens: int
    finish_reason: str  # "stop" | "length" | other engine reasons
    # for each of the last LOGPROB_TAIL tokens, its five likeliest tokens as (token id, logprob)
    tail_top_logprobs: list[list[tuple[int, float]]] | None
    latency_s: float


def make_request_id(
    revision: str,
    modespec_hash: str,
    prompt_token_ids: list[int],
    sampling: Sampling,
    seed: int,
    n: int,
    max_tokens: int,
) -> str:
    ids_sha = hashlib.sha256(json.dumps(prompt_token_ids).encode()).hexdigest()
    payload = {
        "revision": revision,
        "modespec": modespec_hash,
        "prompt_ids_sha": ids_sha,
        "sampling": sampling.model_dump(),
        "seed": seed,
        "n": n,
        "max_tokens": max_tokens,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class Engine(Protocol):
    version: str

    def generate(self, requests: list[GenRequest]) -> list[RawSample]: ...


class FakeEngine:
    """Deterministic stand-in: emits a think block and a boxed integer derived from the seed."""

    version = "fake-0"

    def __init__(self, thinking: bool = True):
        self.thinking = thinking

    def generate(self, requests):
        out = []
        for r in requests:
            for i in range(r.n):
                answer = (r.seed + i) % 1000
                text = (
                    f"fake reasoning for {r.request_id[:8]} sample {i}\n</think>\n\n" if self.thinking else ""
                ) + f"The answer is \\boxed{{{answer}}}."
                ids = [int(b) for b in hashlib.sha256(text.encode()).digest()[:12]]
                out.append(RawSample(r.request_id, i, ids, text, len(ids), "stop", None, 0.0))
        return out


class VllmEngine:
    def __init__(self, model_path: str, cfg: EngineCfg, seed: int = 0):
        from retry_prompt.chat_templates import validate_model_weights

        validate_model_weights(model_path)
        import vllm
        from vllm import LLM

        self.version = f"vllm-{vllm.__version__}"
        kwargs: dict[str, Any] = dict(
            model=model_path,
            tensor_parallel_size=cfg.tp,
            max_model_len=cfg.max_model_len,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            enable_prefix_caching=cfg.enable_prefix_caching,
            seed=seed,
        )
        if cfg.max_num_seqs:
            kwargs["max_num_seqs"] = cfg.max_num_seqs
        kwargs.update(cfg.extra)
        self.llm = LLM(**kwargs)

    def generate(self, requests):
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        prompts, params = [], []
        for r in requests:
            s = r.sampling
            prompts.append(TokensPrompt(prompt_token_ids=list(r.prompt_token_ids)))
            params.append(
                SamplingParams(
                    n=r.n,
                    max_tokens=r.max_tokens,
                    temperature=s.temperature,
                    top_p=s.top_p,
                    top_k=s.top_k,
                    min_p=s.min_p,
                    presence_penalty=s.presence_penalty,
                    repetition_penalty=s.repetition_penalty,
                    seed=r.seed,
                    logprobs=5,
                    skip_special_tokens=False,
                    stop_token_ids=r.stop_token_ids or None,
                )
            )
        t0 = time.time()
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        latency = time.time() - t0
        out = []
        for r, o in zip(requests, outputs, strict=True):
            for c in o.outputs:
                tail = None
                if c.logprobs:
                    tail = [
                        sorted(((tid, lp.logprob) for tid, lp in step.items()), key=lambda x: -x[1])[:5]
                        for step in c.logprobs[-LOGPROB_TAIL:]
                    ]
                out.append(
                    RawSample(
                        r.request_id,
                        c.index,
                        list(c.token_ids),
                        c.text,
                        len(c.token_ids),
                        str(c.finish_reason),
                        tail,
                        latency,
                    )
                )
        return out


# ---- running requests into a store ---------------------------------------------------------------------------------
def git_commit() -> str | None:
    """The commit of this checkout, or None where the package is not in a git checkout of its own."""
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():  # git would answer with the commit of a repository further up
        return None
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def source_code_sha256(root: Path | None = None) -> str:
    """A hash of the package's Python files, their paths and bytes: the code that a run was made with, also where
    the working tree differs from the commit."""
    root = root or Path(__file__).resolve().parent
    paths = sorted(root.rglob("*.py"))
    if not paths:
        raise ValueError(f"no Python files under {root}")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def gpu_uuids() -> list[str]:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).split()
    except (OSError, subprocess.CalledProcessError):
        return []


def write_manifest(path: Path, manifest: dict) -> None:
    """Readers see either the previous complete manifest or the new one."""
    part = path.with_name(f".{path.name}.part")
    part.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    os.replace(part, path)


def pending(
    requests: list[GenRequest], stored: dict[str, set[int]], workers: int = 1, worker_id: int = 0
) -> list[GenRequest]:
    """The requests that a worker still has to run: those whose samples are not all stored, and of these, with
    several workers, the ones whose id falls to this worker. A request with stored samples it does not ask for,
    or a request listed twice, is an error."""
    if workers < 1 or not 0 <= worker_id < workers:
        raise ValueError("workers must be positive and worker_id must be in [0, workers)")
    if len({r.request_id for r in requests}) != len(requests):
        raise ValueError("a request is listed twice")
    todo = []
    for request in requests:
        asked, present = set(range(request.n)), stored.get(request.request_id, set())
        if present - asked:
            raise ValueError(
                f"stored samples {sorted(present - asked)} of request {request.request_id} were not asked for"
            )
        if asked - present and int(request.request_id[:8], 16) % workers == worker_id:
            todo.append(request)
    return todo


def sample_record(sample: RawSample, fields: dict, setting, run_id: str, continuation: bool = False) -> dict:
    """The stored record of one sample: the engine's output, the fields of its request, and the output split into
    reasoning and final response. A continuation's text is joined with the text of the retry it continues
    (`prev_text` among the fields), and the record counts the tokens of both."""
    text = fields.get("prev_text", "") + sample.text if continuation else sample.text
    split = setting.template.split_output(text, thinking=setting.spec.spec.thinking)
    record = {
        **asdict(sample),
        **fields,
        "run_id": run_id,
        "modespec_hash": setting.hash,
        "reasoning_text": split.reasoning,
        "final_text": split.final,
        "reasoning_closed": split.reasoning_closed,
        "truncated": sample.finish_reason == "length",
    }
    if continuation and "prev_text" in fields:
        total = fields["prev_n_output_tokens"] + sample.n_output_tokens
        record.update(continuation_text=sample.text, text=text, n_output_tokens_total=total)
        record.pop("prev_text")
    return record


def run(
    setting,
    make_engine: Callable[[], Engine],
    requests: list[GenRequest],
    fields: dict[str, dict],
    out: Path,
    stage: str,
    *,
    batch_size: int = 2000,
    workers: int = 1,
    worker_id: int = 0,
    continuation: bool = False,
    manifest: dict | None = None,
) -> None:
    """Generate the samples that `out` does not hold yet, and store them in files of `batch_size` requests.

    A request with some samples stored is generated again with its own seed and sample count, so that the engine
    samples as it did, and only the missing samples are stored. The engine is made only if there is something to
    run. The run's manifest (run-<id>.json) records the setting, the engine, the commit and a hash of this
    package's source, the planned samples, and what the caller passes as `manifest` (its arguments, the
    experiment file). One line per batch goes to throughput.jsonl beside the setting's directory."""
    out = Path(out)
    stored = stored_samples(out)
    todo = pending(requests, stored, workers, worker_id)
    complete = sum(set(range(r.n)) <= stored.get(r.request_id, set()) for r in requests)
    print(f"{complete} requests already complete, {len(todo)} to run (worker {worker_id})", file=sys.stderr)
    if not todo:
        return
    out.mkdir(parents=True, exist_ok=True)
    engine, run_id = make_engine(), uuid.uuid4().hex[:12]
    record = {
        "run_id": run_id,
        "stage": stage,
        "model": setting.config.name,
        "mode": setting.spec.mode,
        "modespec_hash": setting.hash,
        "repo": setting.config.repo,
        "revision": setting.config.revision,
        "engine": engine.version,
        "python": platform.python_version(),
        "git_commit": git_commit(),
        "code_sha256": source_code_sha256(),
        "gpus": [] if isinstance(engine, FakeEngine) else gpu_uuids(),
        "logprob_tail": LOGPROB_TAIL,
        "n_requests_total": len(requests),
        "n_todo_this_worker": len(todo),
        "expected_samples": {r.request_id: r.n for r in todo},
        "started": time.time(),
        **(manifest or {}),
    }
    write_manifest(out / f"run-{run_id}.json", record)
    for number, start in enumerate(range(0, len(todo), batch_size)):
        batch, name = todo[start : start + batch_size], f"{stage}-{run_id}-w{worker_id}-{number:04d}"
        began = time.time()
        samples = engine.generate(batch)
        seconds = time.time() - began
        if sorted((s.request_id, s.sample_idx) for s in samples) != sorted(
            (r.request_id, i) for r in batch for i in range(r.n)
        ):
            raise RuntimeError(f"the engine did not return each sample of batch {name} once")
        new = [s for s in samples if s.sample_idx not in stored.get(s.request_id, ())]
        write_records(
            out, name, (sample_record(s, fields[s.request_id], setting, run_id, continuation) for s in new)
        )
        output_tokens = sum(s.n_output_tokens for s in samples)
        line = {
            "ts": time.time(), "engine": engine.version, "model_mode": setting.name, "shard_id": name,
            "n_requests": len(batch), "n_samples": len(samples),
            "prompt_tokens": sum(len(r.prompt_token_ids) for r in batch), "output_tokens": output_tokens,
            "seconds": round(seconds, 3), "truncated": sum(s.finish_reason == "length" for s in samples),
        }  # fmt: skip
        with open(out.parent / "throughput.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(line) + "\n")
        print(f"{name}: {len(samples)} samples in {seconds:.0f}s", file=sys.stderr, flush=True)
    write_manifest(out / f"run-{run_id}.json", record | {"finished": time.time()})
