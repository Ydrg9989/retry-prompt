#!/usr/bin/env python
"""Generate the outputs of one experiment for one setting.

    python scripts/run.py configs/experiments/conditions.yaml --setting qwen35_9b.think

Builds the experiment's requests (retry_prompt.requests.build) and generates those that the store does not hold yet,
into <store>/<the experiment's store>/<setting>/. The experiment files of one directory belong together:
first_attempts.yaml comes first, then the grading of its outputs, then summaries.yaml, then the retries, and last the
files that build on stored retries (their key `of` names them). Some retries show another model's attempt and need
the first attempts of every setting. The paper's runs used one NVIDIA H200 (141 GB) per job.

The first run of a model downloads its weights, at the revision in configs/models/, into the Hugging Face cache.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from retry_prompt import requests, settings  # noqa: E402
from retry_prompt.chat_templates import model_files  # noqa: E402
from retry_prompt.engine import FakeEngine, VllmEngine, run  # noqa: E402

# stored in manifests and file names
STAGE = {"first attempts": "screen", "summaries": "aux", "retries": "carry", "continuations": "continuation",
         "rounds": "rounds", "judgments": "judgments"}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", help="a file of configs/experiments/")
    ap.add_argument("--setting", required=True, help="one of the settings of first_attempts.yaml")
    ap.add_argument("--store", default=str(REPO / "store"))
    ap.add_argument("--engine", default="vllm", choices=["vllm", "fake"], help="fake: made-up text, no GPU")
    ap.add_argument("--shard-size", type=int, default=2000, help="requests per stored file")
    ap.add_argument("--workers", type=int, default=1, help="split the requests across N independent engines")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=None, help="share of the GPU memory for the engine")
    ap.add_argument("--max-num-seqs", type=int, default=None)
    a = ap.parse_args()

    name, store = Path(a.experiment).stem, Path(a.store)
    experiments = requests.load_experiments(Path(a.experiment).parent)
    experiment = experiments[name]
    setting = settings.load(a.setting)
    made, records = requests.build(experiments, name, setting, store)
    print(f"{name}, {setting.name}: {len(made)} requests", file=sys.stderr)

    window = experiment.get("window", {}).get(setting.name)  # a context window larger than the setting's

    def engine():
        if a.engine == "fake":
            return FakeEngine(thinking=setting.spec.spec.thinking)
        asked = {"gpu_memory_utilization": a.gpu_mem, "max_model_len": window, "max_num_seqs": a.max_num_seqs}
        config = setting.config.engine.model_copy(update={k: v for k, v in asked.items() if v is not None})
        # the gpt-oss repositories hold their weights in two more formats, which vLLM does not read
        weights = model_files(
            setting.config.repo, setting.config.revision, ignore_patterns=["original/*", "metal/*"]
        )
        return VllmEngine(weights, config, experiment["seed"])

    manifest = {
        "seed": experiment["seed"],
        "args": vars(a) | {"max_model_len": window},
        "experiment": name,
        "config": experiment,
    }
    if experiment["kind"] == "first attempts":  # the analysis reads the number of first attempts from here
        manifest["k"] = experiment["samples"]
    run(
        setting, engine, made, records, store / experiment["store"] / setting.name, STAGE[experiment["kind"]],
        batch_size=a.shard_size, workers=a.workers, worker_id=a.worker_id,
        continuation=experiment["kind"] == "continuations",  # the stored text is the retry's joined with the new
        manifest=manifest,
    )  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
