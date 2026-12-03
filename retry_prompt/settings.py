"""A setting: one model with thinking on or off (paper Section 3, Appendix Table "models").

Its name ("qwen35_9b.think") is the directory of its outputs in every store; the hash of its specification is part
of every seed and request id, so the files under configs/models/ are frozen.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from retry_prompt.chat_templates import Adapter, get_adapter

MODELS = Path(__file__).resolve().parents[1] / "configs" / "models"


# ---- a model's file under configs/models/ ---------------------------------------------------------------------
class Sampling(BaseModel):
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0


class Caps(BaseModel):
    default: int
    by_kind: dict[str, int] = Field(default_factory=dict)  # answer kind -> max output tokens

    def for_kind(self, kind: str) -> int:
        return self.by_kind.get(kind, self.default)


class Mode(BaseModel):
    thinking: bool
    template_kwargs: dict[str, Any] = Field(default_factory=dict)
    sampling: Sampling
    caps: Caps


class EngineCfg(BaseModel):
    tp: int = 1
    max_model_len: int = 65536
    gpu_memory_utilization: float = 0.90
    enable_prefix_caching: bool = True
    max_num_seqs: int | None = None
    extra: dict[str, Any] = Field(default_factory=dict)  # passed verbatim to vllm.LLM


class ModelConfig(BaseModel):
    name: str
    repo: str
    revision: str  # pinned snapshot SHA
    adapter: str
    adapter_kwargs: dict[str, Any] = Field(default_factory=dict)
    engine: EngineCfg = Field(default_factory=EngineCfg)
    modes: dict[str, Mode]

    def mode_spec(self, mode: str) -> ModeSpec:
        return ModeSpec(
            model=self.name,
            repo=self.repo,
            revision=self.revision,
            adapter=self.adapter,
            mode=mode,
            spec=self.modes[mode],
        )


class ModeSpec(BaseModel):
    """Immutable identity of a model-mode: everything that changes what a request means."""

    model: str
    repo: str
    revision: str
    adapter: str
    mode: str
    spec: Mode

    model_config = {"frozen": True}

    @property
    def name(self) -> str:
        return f"{self.model}.{self.mode}"

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()


def load_model_config(path: str | Path) -> ModelConfig:
    return ModelConfig.model_validate(yaml.safe_load(Path(path).read_text()))


# ---- a setting -----------------------------------------------------------------------------------------------------
# Per model family: an earlier assistant turn as its chat template renders it without reasoning, where the
# reasoning has to be put back ({0}: final response), and the turn as the model writes it ({0}: reasoning, {1}: final
# response). Olmo-3-Think starts its reasoning right after "<think>".
WRITTEN = {
    "qwen35": (
        "<|im_start|>assistant\n{0}<|im_end|>",
        "<|im_start|>assistant\n<think>\n{0}\n</think>\n\n{1}<|im_end|>",
    ),
    "gemma4": ("<|turn>model\n{0}<turn|>", "<|turn>model\n<|channel>thought\n{0}<channel|>{1}<turn|>"),
    "olmo3": (None, "<think>{0}\n</think>\n\n{1}"),
}
# Per model family: what the model writes to close its reasoning and open its final response.
CLOSES = {
    "qwen35": "\n</think>\n\n",
    "gemma4": "<channel|>",
    "gptoss": "<|end|><|start|>assistant<|channel|>final<|message|>",
    "olmo3": "\n</think>\n\n",
}
TURN_ENDS = (
    "<turn|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|return|>",
    "<|call|>",
    "<eos>",
)  # in any of the families


@dataclass(frozen=True)
class Setting:
    config: ModelConfig  # the model: repository, pinned revision, context window
    spec: ModeSpec  # thinking on or off: chat-template options, sampling, output caps
    template: Adapter  # the model family's chat template and tokenizer

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def hash(self) -> str:
        return self.spec.hash()

    @property
    def window(self) -> int:
        """The context window in tokens, shared by the prompt and the output."""
        return self.config.engine.max_model_len

    def render(self, messages: list[dict]) -> list[int]:
        """Token ids of a chat. An assistant message may hold `reasoning` (put where the family's chat template
        puts an earlier turn's reasoning, if it has such a place) or `reasoning_as_written` (the reasoning in the
        form the model itself writes it before its final response; then every assistant turn must have one)."""
        mode = self.spec.spec
        kept = [(m["reasoning_as_written"], m["content"]) for m in messages if "reasoning_as_written" in m]
        if kept:
            plain = [{k: v for k, v in m.items() if k != "reasoning_as_written"} for m in messages]
            return render_as_written(self, plain, kept)
        return self.template.render(messages, thinking=mode.thinking, template_kwargs=mode.template_kwargs)

    def count_tokens(self, text: str) -> int:
        return len(self.template.tokenizer.encode(text, add_special_tokens=False))

    def reasoning_close(self) -> tuple[list[int], str]:
        """The text that closes the reasoning, as token ids and as text. It must survive encoding and decoding,
        and the template must read a final response after it."""
        text = CLOSES[self.template.name]
        ids = self.template.tokenizer.encode(text, add_special_tokens=False)
        read = self.template.split_output(f"reasoning{text}Answer: X", thinking=True)
        if self.template.decode(ids) != text or not read.reasoning_closed or read.final != "Answer: X":
            raise ValueError(f"{self.name}: {text!r} does not close the reasoning")
        return ids, text

    def turn_ends(self) -> set[int]:
        """The tokens that end a turn: the template's stop tokens, the tokenizer's end token, and the end
        tokens of the model families that the tokenizer knows (Gemma 4 stops on the engine's default)."""
        tokenizer = self.template.tokenizer
        named = (tokenizer.convert_tokens_to_ids(token) for token in TURN_ENDS)
        known = {i for i in named if isinstance(i, int) and i != tokenizer.unk_token_id}
        return (set(self.template.stop_token_ids()) | {tokenizer.eos_token_id} | known) - {None}


def render_as_written(setting: Setting, plain: list[dict], kept: list[tuple[str, str]]) -> list[int]:
    """Token ids of the chat `plain` with the reasoning of its assistant turns kept as the model writes it; `kept`
    holds the reasoning and the final response of each."""
    family = setting.template.name
    turns = [m for m in plain if m["role"] == "assistant"]
    if family == "gptoss":  # its template keeps an earlier turn's reasoning in a channel of its own
        for m, (reasoning, _) in zip(turns, kept, strict=True):
            m["reasoning"] = reasoning
    if family == "olmo3":  # written into the turn's content
        for m, written in zip(turns, kept, strict=True):
            m["content"] = WRITTEN[family][1].format(*written)
    ids = setting.render(plain)
    return ids if family in ("gptoss", "olmo3") else put_back(setting, ids, kept)


def put_back(setting: Setting, ids: list[int], kept: list[tuple[str, str]]) -> list[int]:
    """For Qwen3.5 and Gemma 4, whose chat templates drop an earlier turn's reasoning: the rendered prompt with each
    earlier turn (reasoning, final response) rewritten as the model writes it, encoded again."""
    tokenizer, (dropped, written) = setting.template.tokenizer, WRITTEN[setting.template.name]
    text = setting.template.decode(ids)
    if tokenizer.encode(text, add_special_tokens=False) != ids:
        raise ValueError(f"{setting.name}: the rendered prompt does not survive decoding and encoding")
    for i, (reasoning, final) in enumerate(kept):
        turn, later = dropped.format(final), sum(f == final for _, f in kept[i:])
        if text.count(turn) != later:  # found once, or once per later turn with the same final response
            raise ValueError(
                f"{setting.name}: an earlier turn is {text.count(turn)} times in the prompt, not {later}"
            )
        text = text.replace(turn, written.format(reasoning, final), 1)
    return tokenizer.encode(text, add_special_tokens=False)


def specification(name: str) -> tuple[ModelConfig, ModeSpec]:
    """The model config and the mode of a setting, without loading its tokenizer."""
    model, mode = name.rsplit(".", 1)
    config = load_model_config(MODELS / f"{model}.yaml")
    return config, config.mode_spec(mode)


def load(name: str) -> Setting:
    config, spec = specification(name)
    template = get_adapter(config.adapter, config.repo, config.revision, **config.adapter_kwargs)
    return Setting(config, spec, template)
