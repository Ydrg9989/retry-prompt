"""Running requests into a store with the fake engine (retry_prompt.engine)."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from retry_prompt.engine import (
    FakeEngine,
    GenRequest,
    make_request_id,
    pending,
    run,
    sample_record,
    source_code_sha256,
)
from retry_prompt.settings import ModelConfig, Sampling, Setting
from retry_prompt.store import iter_records, write_records


class Template:
    def split_output(self, text, *, thinking):
        reasoning, final = text.split("</think>", 1)
        return SimpleNamespace(reasoning=reasoning.strip(), final=final.strip(), reasoning_closed=True)


def setting_and_request(n=2):
    config = ModelConfig.model_validate(
        {"name": "test", "repo": "test/model", "revision": "revision", "adapter": "test",
         "modes": {"think": {"thinking": True, "sampling": {}, "caps": {"default": 64}}}}
    )  # fmt: skip
    setting = Setting(config, config.mode_spec("think"), Template())
    request_id = make_request_id("revision", setting.hash, [1, 2], setting.spec.spec.sampling, 7, n, 64)
    return setting, GenRequest(request_id, [1, 2], n, 64, setting.spec.spec.sampling, 7)


def request(request_id, n=2):
    return GenRequest(request_id, [1], n, 8, None, 0)


def test_identities_of_the_test_setting_and_request():
    setting, made = setting_and_request()
    # stored literals of the first runs: a change here changes every stored request id
    assert setting.hash == "af9dfb8c3a452a7925e1d7246a81101161652c737edb1dc52511d4f199a3f58c"
    assert made.request_id == "c4385bb44ef1fcabeba620b9003e1918383c659cf670adb9dae4db60bca444cb"


def test_request_id_is_content_addressed():
    s = Sampling(temperature=1.0)
    a = make_request_id("rev", "spec", [1, 2, 3], s, 7, 8, 100)
    assert a == make_request_id("rev", "spec", [1, 2, 3], s, 7, 8, 100)
    assert a != make_request_id("rev", "spec", [1, 2, 4], s, 7, 8, 100)
    assert a != make_request_id("rev", "spec", [1, 2, 3], s, 8, 8, 100)


def test_fake_engine_is_deterministic():
    r = GenRequest("abc", [1, 2], n=2, max_tokens=10, sampling=Sampling(), seed=5)
    a, b = FakeEngine().generate([r]), FakeEngine().generate([r])
    assert [s.text for s in a] == [s.text for s in b] and a[0].text != a[1].text
    assert "\\boxed{5}" in a[0].text and "</think>" in a[0].text


def test_which_requests_are_still_to_run():
    a, b, c = request("00000000a"), request("00000001b"), request("00000002c", n=1)
    assert pending([a, b, c], {}) == [a, b, c]
    # complete requests are done; one with a sample missing is run again
    assert pending([a, b, c], {"00000000a": {0, 1}, "00000001b": {1}, "00000002c": {0}}) == [b]
    # with several workers, a request falls to the worker that its id names
    assert pending([a, b, c], {}, workers=2, worker_id=0) == [a, c]
    assert pending([a, b, c], {}, workers=2, worker_id=1) == [b]
    assert pending([a, b, c], {"00000001b": {0, 1}}, workers=2, worker_id=1) == []
    for workers, worker_id in ((0, 0), (2, 2), (1, -1)):
        with pytest.raises(ValueError, match="worker_id must be in"):
            pending([a], {}, workers, worker_id)
    with pytest.raises(ValueError, match=r"stored samples \[2, 3\] of request 00000000a were not asked for"):
        pending([a], {"00000000a": {0, 2, 3}})
    with pytest.raises(ValueError, match="a request is listed twice"):
        pending([a, a], {})


def test_a_run_stores_each_sample_once_and_is_resumed(tmp_path, capsys):
    setting, made = setting_and_request()
    first = FakeEngine().generate([made])[0]
    saved = sample_record(first, {"carrier": "fresh"}, setting, "earlier")
    assert (saved["reasoning_text"], saved["final_text"]) == (
        "fake reasoning for c4385bb4 sample 0",
        "The answer is \\boxed{7}.",
    )
    assert (saved["run_id"], saved["modespec_hash"], saved["truncated"], saved["carrier"]) == (
        "earlier",
        setting.hash,
        False,
        "fresh",
    )
    write_records(tmp_path / "s" / "test.think", "earlier", [saved])
    out = tmp_path / "s" / "test.think"
    engines = []

    def engine():
        engines.append(FakeEngine())
        return engines[-1]

    run(setting, engine, [made], {made.request_id: {"carrier": "fresh"}}, out, "carry", manifest={"seed": 0})
    records = list(iter_records(out))
    assert (
        sorted(r["sample_idx"] for r in records) == [0, 1] and saved in records
    )  # only the missing sample is new
    assert next(r for r in records if r["sample_idx"] == 1)["final_text"] == "The answer is \\boxed{8}."
    (manifest,) = [json.loads(p.read_text()) for p in out.glob("run-*.json")]
    assert (manifest["stage"], manifest["model"], manifest["mode"], manifest["engine"]) == (
        "carry",
        "test",
        "think",
        "fake-0",
    )
    assert (
        manifest["expected_samples"] == {made.request_id: 2}
        and manifest["seed"] == 0
        and manifest["gpus"] == []
    )
    assert manifest["finished"] >= manifest["started"] and len(manifest["code_sha256"]) == 64
    assert (manifest["n_requests_total"], manifest["n_todo_this_worker"]) == (1, 1)
    # a record holds the engine's output, the fields of its request, and the split output
    assert set(records[0]) == {
        "request_id", "sample_idx", "token_ids", "text", "n_output_tokens", "finish_reason", "latency_s",
        "carrier", "run_id", "modespec_hash", "reasoning_text", "final_text", "reasoning_closed", "truncated",
    }  # fmt: skip
    (line,) = [json.loads(x) for x in (out.parent / "throughput.jsonl").read_text().splitlines()]
    assert (line["n_requests"], line["n_samples"], line["prompt_tokens"], line["output_tokens"]) == (
        1,
        2,
        2,
        24,
    )
    assert "0 requests already complete, 1 to run" in capsys.readouterr().err
    # a second run finds everything stored and makes no engine
    run(setting, engine, [made], {made.request_id: {}}, out, "carry")
    assert len(engines) == 1 and len(list(out.glob("run-*.json"))) == 1 and len(list(iter_records(out))) == 2
    assert "1 requests already complete, 0 to run" in capsys.readouterr().err


def test_batches_are_files_of_so_many_requests(tmp_path):
    setting, _ = setting_and_request()
    requests = [GenRequest(f"0000000{i}", [1], 1, 8, None, i) for i in range(5)]
    run(
        setting,
        FakeEngine,
        requests,
        {r.request_id: {} for r in requests},
        tmp_path / "t",
        "carry",
        batch_size=2,
    )
    files = sorted(p.name for p in (tmp_path / "t").glob("*.jsonl.zst"))
    assert [name[-14:] for name in files] == ["0000.jsonl.zst", "0001.jsonl.zst", "0002.jsonl.zst"]
    assert (
        len(list(iter_records(tmp_path / "t"))) == 5 and "-w0-" in files[0] and files[0].startswith("carry-")
    )


def test_a_continuation_is_stored_joined_with_the_retry_it_continues(tmp_path):
    setting, made = setting_and_request()
    fields = {made.request_id: {"prev_text": "earlier reasoning: ", "prev_n_output_tokens": 3}}
    run(setting, FakeEngine, [made], fields, tmp_path / "t", "continuation", continuation=True)
    records = list(iter_records(tmp_path / "t"))
    assert [r["sample_idx"] for r in records] == [0, 1]
    for record in records:
        assert record["text"] == "earlier reasoning: " + record["continuation_text"]
        assert record["reasoning_text"].startswith("earlier reasoning: fake reasoning")
        assert (record["n_output_tokens"], record["n_output_tokens_total"]) == (12, 15)
        assert "prev_text" not in record and record["request_id"] == made.request_id
    assert [r["final_text"] for r in records] == ["The answer is \\boxed{7}.", "The answer is \\boxed{8}."]
    # without the flag the fields are stored as they are and nothing is joined
    plain = sample_record(FakeEngine().generate([made])[0], fields[made.request_id], setting, "r")
    assert plain["prev_text"] == "earlier reasoning: " and "continuation_text" not in plain
    assert plain["text"].startswith("fake reasoning")


def test_an_engine_that_returns_a_sample_twice_or_not_at_all_stops_the_run(tmp_path):
    setting, made = setting_and_request()

    class Broken(FakeEngine):
        def generate(self, requests):
            return super().generate(requests)[:1] * self.copies

    for copies in (1, 2):
        Broken.copies = copies
        with pytest.raises(RuntimeError, match="the engine did not return each sample of batch carry-"):
            run(setting, Broken, [made], {made.request_id: {}}, tmp_path / str(copies), "carry")


def test_the_source_hash_ignores_where_the_files_are_and_what_is_no_source(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    for root in (left, right):
        root.mkdir()
        (root / "run.py").write_text("print('source')\\n")
    expected = hashlib.sha256(b"run.py\0print('source')\\n\0").hexdigest()
    assert source_code_sha256(left) == expected
    (right / "ignored.pyc").write_bytes(b"different bytecode")
    (right / "notes.txt").write_text("different notes")
    assert source_code_sha256(right) == expected
    (right / "run.py").write_text("print('changed')\\n")
    assert source_code_sha256(right) != expected
    with pytest.raises(ValueError, match="no Python files under"):
        source_code_sha256(tmp_path / "left" / "none")
