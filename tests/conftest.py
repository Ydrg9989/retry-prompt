import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


import pytest


@pytest.fixture(autouse=True)
def isolated_puzzle_cache(tmp_path, monkeypatch):
    """Generated puzzles go to the test's own directory, not to the repository's data/puzzles. A test module that
    generates puzzles imports retry_prompt.problems when it is collected; without the extra `gen` (pip install -e .
    alone, enough for tests/test_paper.py) the module cannot be imported, and nothing is generated."""
    monkeypatch.setenv("RB_PUZZLE_CACHE", str(tmp_path / "puzzles"))  # for the scripts a test runs
    if "retry_prompt.problems" in sys.modules:
        monkeypatch.setattr(sys.modules["retry_prompt.problems"], "PUZZLE_CACHE", tmp_path / "puzzles")


class CharTokenizer:
    def encode(self, text, add_special_tokens):
        return [1] * add_special_tokens + [ord(c) for c in text]  # a start token, if asked for


class CharTemplate:
    """A chat template without a tokenizer: every character of the roles and contents is one token. The reasoning
    of an assistant turn, where a message has one, stands in brackets before its content."""

    name = "test"  # of no model family
    tokenizer = CharTokenizer()

    def render(self, messages, *, thinking, template_kwargs):
        turns = [
            f"<{m['role']}>" + (f"[{m['reasoning']}]" if "reasoning" in m else "") + m["content"]
            for m in messages
        ]
        return [ord(c) for c in "".join(turns)]

    def decode(self, ids):
        return "".join(map(chr, ids))

    def stop_token_ids(self):
        return [7]


@pytest.fixture
def make_setting():
    """A setting "test.think" or "test.nothink" on CharTemplate, with its own context window."""
    from retry_prompt.settings import ModelConfig, Setting

    def make(window=100_000, mode="think", template=None):
        sampling = {"temperature": 0.5}
        modes = {
            "think": {
                "thinking": True,
                "sampling": sampling,
                "caps": {"default": 64, "by_kind": {"integer": 128}},
            },
            "nothink": {"thinking": False, "sampling": sampling, "caps": {"default": 32}},
        }
        config = ModelConfig.model_validate(
            {"name": "test", "repo": "test/model", "revision": "revision", "adapter": "test",
             "engine": {"max_model_len": window}, "modes": modes}
        )  # fmt: skip
        return Setting(config, config.mode_spec(mode), template or CharTemplate())

    return make


class ShardWriter:
    """Collects the records of one file of a test store; `finalize` writes it."""

    def __init__(self, directory, name):
        self.directory, self.name, self.records = directory, name, []

    def append(self, record):
        self.records.append(record)

    def finalize(self):
        from retry_prompt.store import write_records

        return write_records(self.directory, self.name, self.records)
