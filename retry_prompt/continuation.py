"""Continuing a stored retry from its own tokens (paper Appendix B: equal output budgets, forced close).

A retry can stop before it has answered: the context window left it less room than its output cap, or it ended its
turn inside its reasoning. A continuation is one more request. Its prompt is the retry's prompt followed by what the
retry wrote, and it may write what the retry had left of its output cap. Its record names the retry it continues;
the stored output is the retry's text joined with the continuation's.
"""

from __future__ import annotations

from collections.abc import Iterable

from retry_prompt.attempts import seed_from
from retry_prompt.engine import GenRequest, make_request_id
from retry_prompt.settings import Setting


def stopped_at_the_window(record: dict, source: GenRequest) -> bool:
    """The retry was cut off before its output cap: the engine lowers the cap of a request to what the context
    window leaves after the prompt."""
    return record["finish_reason"] == "length" and record["n_output_tokens"] < source.max_tokens


def ended_inside_the_reasoning(record: dict, source: GenRequest) -> bool:
    """The retry ended its turn itself with its reasoning still open, so it has no final response."""
    return record["finish_reason"] == "stop" and not record["reasoning_closed"]


# Which stored retries an experiment continues (its key `continue`), and whether the model's own text that closes
# the reasoning is written for it first (the forced close).
WHICH = {
    "stopped at the window": (stopped_at_the_window, False),
    "ended inside the reasoning": (ended_inside_the_reasoning, True),
}


def written(setting: Setting, record: dict, close: bool) -> tuple[list[int], str]:
    """What the retry wrote, as the continuation's prompt takes it up: its tokens and its text. For a forced close
    the token that ended its turn is replaced by the text that closes the reasoning."""
    tokens, text = list(record["token_ids"]), record["text"]
    if len(tokens) != record["n_output_tokens"]:
        raise ValueError(
            f"retry {record['request_id'][:12]}:{record['sample_idx']} stores {len(tokens)} tokens, "
            f"not {record['n_output_tokens']}"
        )
    if not close:
        return tokens, text
    if tokens[-1] not in setting.turn_ends():
        raise ValueError(
            f"retry {record['request_id'][:12]}:{record['sample_idx']} does not end with a token that ends a turn"
        )
    marker, marker_text = setting.reasoning_close()
    return tokens[:-1] + marker, text + marker_text


def continuation(
    setting: Setting, source: GenRequest, tokens: list[int], seed: int, window: int
) -> GenRequest | None:
    """The request that continues a retry of `source` after the `tokens` it wrote: one sample, with what the
    retry's output cap and the context window leave. None when nothing is left."""
    prompt = list(source.prompt_token_ids) + tokens
    max_tokens = min(source.max_tokens - len(tokens), window - len(prompt))
    if max_tokens <= 0:
        return None
    sampling = setting.spec.spec.sampling
    request_id = make_request_id(setting.config.revision, setting.hash, prompt, sampling, seed, 1, max_tokens)
    return GenRequest(request_id, prompt, 1, max_tokens, sampling, seed, setting.template.stop_token_ids())


def continuations(
    setting: Setting,
    sources: dict[str, GenRequest],
    fields: dict[str, dict],
    stored: Iterable[dict],
    experiment: dict,
    window: int,
) -> list[tuple[GenRequest, dict]]:
    """The continuations of the stored retries that the experiment selects, each with the fields that name the
    retry it continues. `sources` and `fields` are the rebuilt requests of the retries and their stored fields by
    request id; a stored retry whose request is not among them is left alone. The experiment gives `continue` (a
    key of WHICH), `conditions` (stored names; empty: all), `seed` and `seed_salt`, in which "{request}" and
    "{sample}" stand for the continued retry."""
    selects, close = WHICH[experiment["continue"]]
    made = []
    for record in stored:
        source = sources.get(record["request_id"])
        if source is None or not selects(record, source):
            continue
        about = fields[record["request_id"]]
        if experiment["conditions"] and about["carrier"] not in experiment["conditions"]:
            continue
        tokens, text = written(setting, record, close)
        salt = experiment["seed_salt"].format(request=record["request_id"], sample=record["sample_idx"])
        seed = seed_from(experiment["seed"], about["attempt_id"], about["condition_id"], setting.hash + salt)
        request = continuation(setting, source, tokens, seed, window)
        if request is not None:
            link = {
                "source_request_id": record["request_id"],
                "source_sample_idx": record["sample_idx"],
                "prev_text": text,  # the executor joins it with the continuation's text and does not store it
                # the retry's own tokens: without the token that ended its turn, if that was replaced
                "prev_n_output_tokens": record["n_output_tokens"] - int(close),
            }
            made.append((request, link))
    return made
