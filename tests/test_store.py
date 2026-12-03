"""Files of records in a store directory (retry_prompt.store)."""

import pytest
import zstandard as zstd

from retry_prompt.store import iter_records, read_file, stored_samples, write_back, write_records

FIRST = [{"request_id": "r1", "sample_idx": 0, "text": "\u00e5"}, {"sample_idx": 1, "request_id": "r1"}]


def test_a_file_is_written_whole_and_read_back(tmp_path):
    path = write_records(tmp_path / "store", "b-0000", iter(FIRST))
    assert path == tmp_path / "store" / "b-0000.jsonl.zst"
    assert [p.name for p in path.parent.iterdir()] == ["b-0000.jsonl.zst"]  # nothing temporary is left
    assert list(read_file(path)) == FIRST
    # one JSON object per line, keys sorted, characters as they are
    lines = zstd.ZstdDecompressor().decompress(path.read_bytes()).decode()
    assert (
        lines
        == '{"request_id": "r1", "sample_idx": 0, "text": "\u00e5"}\n{"request_id": "r1", "sample_idx": 1}\n'
    )
    with pytest.raises(FileExistsError, match="b-0000.jsonl.zst exists; a stored file is never rewritten"):
        write_records(tmp_path / "store", "b-0000", [])
    assert list(read_file(path)) == FIRST


def test_records_of_every_finished_file_in_the_order_of_the_file_names(tmp_path):
    write_records(tmp_path, "b-0001", [{"request_id": "r2", "sample_idx": 0}])
    write_records(tmp_path, "b-0000", FIRST)
    # an unfinished file, and a file of another kind, are not read
    (tmp_path / ".b-0002.jsonl.zst.part").write_bytes(b"half a file")
    (tmp_path / "run-1.json").write_text("{}")
    assert [(r["request_id"], r["sample_idx"]) for r in iter_records(tmp_path)] == [
        ("r1", 0),
        ("r1", 1),
        ("r2", 0),
    ]
    assert stored_samples(tmp_path) == {"r1": {0, 1}, "r2": {0}}
    # a directory that does not exist holds nothing
    assert list(iter_records(tmp_path / "verdicts")) == [] and stored_samples(tmp_path / "verdicts") == {}


def test_a_sample_stored_twice_is_an_error(tmp_path):
    write_records(tmp_path, "b-0000", FIRST)
    write_records(tmp_path, "b-0001", FIRST[1:])
    with pytest.raises(ValueError, match="sample r1:1 is stored twice in"):
        stored_samples(tmp_path)


def test_an_empty_line_is_no_record(tmp_path):
    (tmp_path / "x.jsonl.zst").write_bytes(zstd.ZstdCompressor().compress(b'{"a": 1}\n\n  \n{"a": 2}\n'))
    assert list(read_file(tmp_path / "x.jsonl.zst")) == [{"a": 1}, {"a": 2}]


def test_dataset_rows_are_written_back_as_the_runs_stored_them(tmp_path):
    rows = [
        # a retry that a later run continues: its output's token ids and text come back
        {"record": '{"request_id": "r1", "run_id": "a", "sample_idx": 0}', "reasoning": "think", "final_response": "42",
         "grade": '{"category": "gold", "request_id": "r1", "sample_idx": 0}', "output_token_ids": [7, 8],
         "output_text": "think</think>42"},
        # a summary: no grade, no token ids
        {"record": '{"request_id": "r2", "run_id": "a", "sample_idx": 0}', "reasoning": None, "final_response": ""},
    ]  # fmt: skip
    write_back(tmp_path / "aux" / "s", rows, [{"run_id": "a", "stage": "aux"}])
    assert list(iter_records(tmp_path / "aux" / "s")) == [
        {"request_id": "r1", "run_id": "a", "sample_idx": 0, "reasoning_text": "think", "final_text": "42",
         "token_ids": [7, 8], "text": "think</think>42"},
        {"request_id": "r2", "run_id": "a", "sample_idx": 0, "reasoning_text": None, "final_text": ""},
    ]  # fmt: skip
    assert list(iter_records(tmp_path / "aux" / "s" / "verdicts")) == [
        {"category": "gold", "request_id": "r1", "sample_idx": 0}
    ]
    assert (tmp_path / "aux" / "s" / "run-a.json").read_text() == '{"run_id": "a", "stage": "aux"}'
