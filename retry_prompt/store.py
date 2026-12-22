"""The store of outputs: one directory per experiment and setting, holding files of records.

A record is one JSON object: a sample of a request with the fields stored beside it, or a grade. A file holds the
records of one batch as compressed JSON lines. It is written under a temporary name and renamed when it is complete,
so a reader only ever sees whole files, and no file is rewritten. An interrupted run leaves nothing of its last batch;
it is resumed by generating the samples that the finished files do not hold.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path

import zstandard as zstd


def write_records(directory: Path, name: str, records: Iterable[dict]) -> Path:
    """Write the records as the file <name>.jsonl.zst of the directory. A file of that name must not exist."""
    path = Path(directory) / f"{name}.jsonl.zst"
    if path.exists():
        raise FileExistsError(f"{path} exists; a stored file is never rewritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)
    part = path.with_name(f".{path.name}.part")
    part.write_bytes(zstd.ZstdCompressor(level=9).compress(lines.encode()))
    os.replace(part, path)
    return path


def read_file(path: Path) -> Iterator[dict]:
    lines = zstd.ZstdDecompressor().decompress(Path(path).read_bytes())
    for line in lines.splitlines():
        if line.strip():
            yield json.loads(line)


def iter_records(directory: Path) -> Iterator[dict]:
    """The records of every finished file of the directory, files in the order of their names. A directory that
    does not exist holds none."""
    for path in sorted(Path(directory).glob("*.jsonl.zst")):
        yield from read_file(path)


def stored_samples(directory: Path) -> dict[str, set[int]]:
    """Request id -> the sample indices that the directory holds. A sample stored twice is an error."""
    stored: dict[str, set[int]] = {}
    for record in iter_records(directory):
        indices = stored.setdefault(record["request_id"], set())
        if record["sample_idx"] in indices:
            raise ValueError(
                f"sample {record['request_id']}:{record['sample_idx']} is stored twice in {directory}"
            )
        indices.add(record["sample_idx"])
    return stored


def write_back(directory: Path, rows: Iterable[dict], runs: Iterable[dict]) -> None:
    """Write rows of the outputs dataset (huggingface.co/datasets/Yiderigun/retry-prompt-outputs) into a store
    directory, as the runs wrote them, so that the request builder reads them as it reads the store: each record
    with its texts (and, for a retry that a later run continues, the token ids and text of its output), its grade
    under verdicts/, and the run manifests."""
    records, grades = [], []
    for row in rows:
        record = json.loads(row["record"]) | {
            "reasoning_text": row["reasoning"],
            "final_text": row["final_response"],
        }
        if row.get("output_token_ids") is not None:
            record |= {"token_ids": list(row["output_token_ids"]), "text": row["output_text"]}
        records.append(record)
        if row.get("grade") is not None:
            grades.append(json.loads(row["grade"]))
    write_records(directory, "dataset", records)
    if grades:
        write_records(Path(directory) / "verdicts", "dataset", grades)
    for run in runs:
        (Path(directory) / f"run-{run['run_id']}.json").write_text(json.dumps(run))
