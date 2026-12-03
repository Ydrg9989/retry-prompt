"""Continuing a stored retry from its own tokens (retry_prompt.continuation), on a template without a tokenizer:
every character is one token, token 7 ends a turn."""

from collections import namedtuple

import pytest

from retry_prompt.attempts import seed_from
from retry_prompt.continuation import (
    WHICH,
    continuation,
    continuations,
    ended_inside_the_reasoning,
    stopped_at_the_window,
    written,
)
from retry_prompt.engine import GenRequest, make_request_id
from tests.conftest import CharTemplate, CharTokenizer

Split = namedtuple("Split", "reasoning final reasoning_closed")
CLOSE = "\n</think>\n\n"  # what Qwen3.5 writes to close its reasoning


class EndTokens(CharTokenizer):
    eos_token_id, unk_token_id = 0, 3

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": 2}.get(token, 3)


class Closing(CharTemplate):
    name = "qwen35"
    tokenizer = EndTokens()

    def split_output(self, text, *, thinking):
        if not thinking:
            return Split(None, text, True)
        reasoning, closed, final = text.partition(CLOSE)
        return Split(reasoning, final, bool(closed))


def ids(text):
    return [ord(c) for c in text]


def source(max_tokens=10):
    return GenRequest("r1", ids("<user>Q"), 2, max_tokens, {"temperature": 0.5}, 11, [7])


def stored(text, finish_reason, reasoning_closed=True, sample_idx=1, end=True):
    tokens = ids(text) + ([7] if end else [])
    return {"request_id": "r1", "sample_idx": sample_idx, "text": text, "token_ids": tokens,
            "n_output_tokens": len(tokens), "finish_reason": finish_reason,
            "reasoning_closed": reasoning_closed}  # fmt: skip


def test_which_retries_are_continued():
    cut = stored("abcd", "length", end=False)
    assert stopped_at_the_window(cut, source(5)) and not stopped_at_the_window(cut, source(4))
    assert not stopped_at_the_window(stored("abc", "stop"), source(5))
    assert ended_inside_the_reasoning(stored("abc", "stop", reasoning_closed=False), source())
    assert not ended_inside_the_reasoning(stored("abc", "stop"), source())
    assert not ended_inside_the_reasoning(stored("abc", "length", reasoning_closed=False), source())
    assert WHICH == {
        "stopped at the window": (stopped_at_the_window, False),
        "ended inside the reasoning": (ended_inside_the_reasoning, True),
    }


def test_what_a_retry_wrote(make_setting):
    setting = make_setting(template=Closing())
    assert written(setting, stored("abc", "length", end=False), close=False) == (ids("abc"), "abc")
    # a forced close: the token that ended the turn makes room for the text that closes the reasoning
    assert written(setting, stored("abc", "stop"), close=True) == (ids("abc" + CLOSE), "abc" + CLOSE)
    assert written(setting, stored("abc", "stop"), close=False) == ([*ids("abc"), 7], "abc")
    with pytest.raises(ValueError, match="retry r1:1 does not end with a token that ends a turn"):
        written(setting, stored("abc", "stop", end=False), close=True)
    with pytest.raises(ValueError, match="retry r1:1 stores 4 tokens, not 9"):
        written(setting, stored("abc", "stop") | {"n_output_tokens": 9}, close=False)


def test_a_continuation_gets_what_the_cap_and_the_window_leave(make_setting):
    setting = make_setting(template=Closing())
    made = continuation(setting, source(10), ids("abcd"), seed=5, window=100)
    assert made.prompt_token_ids == ids("<user>Qabcd") and (made.n, made.seed, made.max_tokens) == (1, 5, 6)
    sampling = setting.spec.spec.sampling  # the setting's, whatever the source request holds
    assert made.request_id == make_request_id("revision", setting.hash, ids("<user>Qabcd"), sampling, 5, 1, 6)
    assert (made.sampling, made.stop_token_ids) == (sampling, [7])
    # the prompt has 11 tokens: a window of 16 leaves 5, a window of 11 nothing
    assert continuation(setting, source(10), ids("abcd"), 5, window=16).max_tokens == 5
    assert continuation(setting, source(10), ids("abcd"), 5, window=12).max_tokens == 1
    assert continuation(setting, source(10), ids("abcd"), 5, window=11) is None
    # a retry that used its whole cap has nothing left
    assert continuation(setting, source(5), ids("abcd"), 5, window=100).max_tokens == 1
    assert continuation(setting, source(4), ids("abcd"), 5, window=100) is None


FIELDS = {"r1": {"attempt_id": "a1", "condition_id": "c1", "carrier": "trace"}}


def test_continuations_of_the_retries_cut_by_the_window(make_setting):
    setting = make_setting(template=Closing())
    experiment = {
        "continue": "stopped at the window",
        "conditions": [],
        "seed": 3,
        "seed_salt": ":x:{sample}",
    }
    records = [
        stored("abcd", "length", sample_idx=0, end=False),
        stored("abcdefghij", "length", sample_idx=1, end=False),  # reached its cap of 10
        stored("abc", "stop", sample_idx=2),
        stored("abcd", "length", sample_idx=3, end=False)
        | {"request_id": "another"},  # not among the sources
    ]
    ((made, link),) = continuations(setting, {"r1": source(10)}, FIELDS, records, experiment, window=100)
    assert made.prompt_token_ids == ids("<user>Qabcd") and made.max_tokens == 6
    assert made.seed == seed_from(3, "a1", "c1", setting.hash + ":x:0")
    assert link == {
        "source_request_id": "r1",
        "source_sample_idx": 0,
        "prev_text": "abcd",
        "prev_n_output_tokens": 4,
    }
    # only the conditions an experiment names; nothing where the window leaves nothing
    assert (
        continuations(
            setting, {"r1": source(10)}, FIELDS, records, experiment | {"conditions": ["final"]}, 100
        )
        == []
    )
    assert (
        len(
            continuations(
                setting, {"r1": source(10)}, FIELDS, records, experiment | {"conditions": ["trace"]}, 100
            )
        )
        == 1
    )
    assert continuations(setting, {"r1": source(10)}, FIELDS, records, experiment, window=11) == []


def test_continuations_after_a_forced_close(make_setting):
    setting = make_setting(template=Closing())
    experiment = {"continue": "ended inside the reasoning", "conditions": [], "seed": 0,
                  "seed_salt": ":close:{request}:{sample}"}  # fmt: skip
    records = [stored("abc", "stop", reasoning_closed=False), stored("abc", "stop", sample_idx=0)]
    ((made, link),) = continuations(setting, {"r1": source(40)}, FIELDS, records, experiment, window=100)
    assert made.prompt_token_ids == ids("<user>Qabc" + CLOSE)
    assert made.max_tokens == 40 - 3 - len(CLOSE)  # the cap, less what the retry wrote and the closing text
    assert made.seed == seed_from(0, "a1", "c1", setting.hash + ":close:r1:1")
    assert link == {"source_request_id": "r1", "source_sample_idx": 1, "prev_text": "abc" + CLOSE,
                    "prev_n_output_tokens": 3}  # fmt: skip
