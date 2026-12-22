"""Chat templates per model family (paper Appendix A.2): messages to token ids, and an output to its reasoning and
final response.

Each family (Qwen3.5, Gemma 4, gpt-oss, Olmo 3) is rendered with the chat template that ships with the model at its
pinned revision. A template keeps or drops the reasoning of an earlier assistant turn in its own way; settings.py
builds on these classes where a condition keeps it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from openai_harmony import (
    Conversation,
    DeveloperContent,
    HarmonyEncodingName,
    Message,
    ReasoningEffort,
    RenderConversationConfig,
    Role,
    SystemContent,
    load_harmony_encoding,
)
from transformers import AutoTokenizer

# ---- the interface -------------------------------------------------------------------------------------------------
TOKENIZER_FILES = ["*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken"]


def model_files(repo: str, revision: str, **patterns: list[str]) -> str:
    """The local directory of a model at its pinned revision: from the Hugging Face cache, which also works without a
    network, else downloaded. `patterns` (allow_patterns, ignore_patterns) says which of its files are needed."""
    try:
        return snapshot_download(repo, revision=revision, local_files_only=True, **patterns)
    except LocalEntryNotFoundError:
        return snapshot_download(repo, revision=revision, **patterns)


class UnsupportedPlacement(ValueError):
    """The vendor template cannot carry prior-turn reasoning in this representation."""


@dataclass(frozen=True)
class Split:
    reasoning: str | None  # None when the mode has no reasoning block
    final: str
    reasoning_closed: bool  # False when the completion ended inside the reasoning block (truncation)


# What opens and what closes the reasoning in an output. A Qwen3.5 or Olmo 3 prompt ends with the opening text, so
# the output starts inside the reasoning; Gemma 4 writes the opening itself.
REASONING = {
    "qwen35": (None, "</think>"),
    "gemma4": ("<|channel>thought\n", "<channel|>"),
    "olmo3": (None, "</think>"),
}
ANALYSIS, FINAL = "<|channel|>analysis<|message|>", "<|channel|>final<|message|>"  # the channels of gpt-oss


def split_output(family: str, text: str, thinking: bool) -> Split:
    """An output, decoded with its special tokens, as reasoning and final response. An output that does not close
    its reasoning ended inside it and has no final response."""
    if family == "gptoss":
        return split_channels(text)
    if not thinking:
        return Split(reasoning=None, final=text.strip(), reasoning_closed=True)
    opening, close = REASONING[family]
    body = text.split(opening, 1)[-1] if opening else text
    reasoning, closed, final = body.partition(close)
    return Split(reasoning=reasoning.strip(), final=final.strip(), reasoning_closed=bool(closed))


def split_channels(text: str) -> Split:
    """A gpt-oss output: the analysis channel is the reasoning, the final channel up to its end token the final
    response. An output without an analysis channel has no reasoning."""
    if ANALYSIS in text:
        reasoning, ended, rest = text.split(ANALYSIS, 1)[1].partition("<|end|>")
        reasoning, closed = reasoning.strip(), bool(ended)
    else:
        reasoning, closed, rest = None, True, text
    final = rest.split(FINAL, 1)[1] if FINAL in rest else ""
    for end in ("<|return|>", "<|end|>", "<|call|>"):
        final = final.split(end, 1)[0]
    return Split(reasoning=reasoning, final=final.strip(), reasoning_closed=closed)


class Adapter(ABC):
    name: str

    def __init__(self, repo: str, revision: str):
        self.repo = repo
        files = model_files(repo, revision, allow_patterns=TOKENIZER_FILES)
        self.tokenizer = AutoTokenizer.from_pretrained(files)

    # ---- rendering -------------------------------------------------------------------------------
    @abstractmethod
    def render(
        self, messages: list[dict[str, Any]], *, thinking: bool, template_kwargs: dict[str, Any]
    ) -> list[int]:
        """Messages are {role, content[, reasoning]}; an assistant message with `reasoning` must be rendered in the
        model's native reasoning slot or raise UnsupportedPlacement (never silently dropped)."""

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=False)

    def _apply(self, messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False, **kwargs
        )
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids)

    # ---- output ----------------------------------------------------------------------------------
    def split_output(self, text: str, *, thinking: bool) -> Split:
        return split_output(self.name, text, thinking)

    def stop_token_ids(self) -> list[int]:
        return []


# ---- Qwen3.5 and Gemma 4 -------------------------------------------------------------------------------------------
class SwitchAdapter(Adapter):
    """These templates turn thinking on and off, and drop the reasoning of an earlier assistant turn."""

    def render(self, messages, *, thinking, template_kwargs):
        if any(m["role"] == "assistant" and m.get("reasoning") is not None for m in messages):
            raise UnsupportedPlacement(f"the template of {self.repo} drops the reasoning of an earlier turn")
        plain = [{"role": m["role"], "content": m["content"]} for m in messages]
        return self._apply(plain, **{"enable_thinking": thinking, **template_kwargs})


class Qwen35Adapter(SwitchAdapter):
    name = "qwen35"


class Gemma4Adapter(SwitchAdapter):
    name = "gemma4"


# ---- gpt-oss -------------------------------------------------------------------------------------------------------
EFFORT = {"low": ReasoningEffort.LOW, "medium": ReasoningEffort.MEDIUM, "high": ReasoningEffort.HIGH}


class GptOssAdapter(Adapter):
    name = "gptoss"

    def __init__(self, repo: str, revision: str):
        super().__init__(repo, revision)
        self.enc = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)

    def render(self, messages, *, thinking, template_kwargs):
        effort = EFFORT[str(template_kwargs.get("reasoning_effort", "high")).lower()]
        sys_content = SystemContent.new().with_reasoning_effort(effort)
        convo: list[Message] = [Message.from_role_and_content(Role.SYSTEM, sys_content)]
        for m in messages:
            if m["role"] == "system":
                convo.append(
                    Message.from_role_and_content(
                        Role.DEVELOPER, DeveloperContent.new().with_instructions(m["content"])
                    )
                )
            elif m["role"] == "user":
                convo.append(Message.from_role_and_content(Role.USER, m["content"]))
            elif m["role"] == "assistant":
                if m.get("reasoning") is not None:
                    convo.append(
                        Message.from_role_and_content(Role.ASSISTANT, m["reasoning"]).with_channel("analysis")
                    )
                convo.append(
                    Message.from_role_and_content(Role.ASSISTANT, m["content"]).with_channel("final")
                )
        cfg = RenderConversationConfig(auto_drop_analysis=False)
        return list(
            self.enc.render_conversation_for_completion(
                Conversation.from_messages(convo), Role.ASSISTANT, config=cfg
            )
        )

    def stop_token_ids(self):
        return list(self.enc.stop_tokens_for_assistant_actions())


# ---- Olmo 3 --------------------------------------------------------------------------------------------------------
class Olmo3Adapter(Adapter):
    name = "olmo3"

    def __init__(self, repo: str, revision: str, think_model: bool):
        super().__init__(repo, revision)
        self.think_model = think_model

    def render(self, messages, *, thinking, template_kwargs):
        if thinking != self.think_model:
            raise ValueError(
                f"{self.repo}: thinking={thinking} but think_model={self.think_model} (no switch)"
            )
        msgs = []
        for m in messages:
            if m["role"] == "assistant" and m.get("reasoning") is not None:
                msgs.append(
                    {"role": "assistant", "content": f"<think>\n{m['reasoning']}\n</think>\n\n{m['content']}"}
                )
            else:
                msgs.append({"role": m["role"], "content": m["content"]})
        return self._apply(msgs, **template_kwargs)

    def stop_token_ids(self):
        # the template closes the last assistant turn with <|endoftext|>; also stop at <|im_end|>
        return [
            tid
            for tid in (self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
            if tid is not None
        ]


# ---- the template of a model ---------------------------------------------------------------------------------------
FAMILIES = {"qwen35": Qwen35Adapter, "gemma4": Gemma4Adapter, "gptoss": GptOssAdapter, "olmo3": Olmo3Adapter}
_loaded: dict = {}


def get_adapter(name: str, repo: str, revision: str, **kwargs) -> Adapter:
    """The template of the family `name` for a model at a revision; kept, because loading a tokenizer is slow."""
    key = (name, repo, revision, tuple(sorted(kwargs.items())))
    if key not in _loaded:
        _loaded[key] = FAMILIES[name](repo, revision, **kwargs)
    return _loaded[key]
