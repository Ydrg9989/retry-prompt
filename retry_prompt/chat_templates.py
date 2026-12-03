"""Chat templates per model family (paper Appendix A.2): messages to token ids, and an output to its reasoning and
final response.

Each family (Qwen3.5, Gemma 4, gpt-oss, Olmo 3) is rendered with the chat template that ships with the model at its
pinned revision. A template keeps or drops the reasoning of an earlier assistant turn in its own way; settings.py
builds on these classes where a condition keeps it.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from huggingface_hub import snapshot_download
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
HistoryPolicy = Literal["drops_reasoning", "inline_think", "reasoning_content", "harmony_analysis"]

TOKENIZER_FILES = ["*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken"]


def resolve_snapshot(repo: str, revision: str) -> str:
    """Local snapshot dir for a pinned revision. Offline-first (the weights are cached with pinned SHAs);
    falls back to fetching only the tokenizer/template files when online."""
    try:
        return snapshot_download(repo, revision=revision, local_files_only=True)
    except Exception:  # noqa: BLE001 - any cache miss falls through to the network path
        return snapshot_download(repo, revision=revision, allow_patterns=TOKENIZER_FILES)


def validate_model_weights(path: str | Path) -> None:
    """Fail before engine startup when a tokenizer-only cache lacks checkpoint files."""
    root = Path(path)
    indices = [root / "model.safetensors.index.json", root / "pytorch_model.bin.index.json"]
    missing = []
    for index in indices:
        if index.is_file():
            weight_map = json.loads(index.read_text())["weight_map"]
            missing = sorted(
                {
                    name
                    for name in weight_map.values()
                    if not (root / name).is_file() or not (root / name).stat().st_size
                }
            )
            if weight_map and not missing:
                return
            break
    else:
        if any(
            p.is_file() and p.stat().st_size for p in (root / "model.safetensors", root / "pytorch_model.bin")
        ):
            return
    detail = f" Missing shards: {', '.join(missing[:3])}." if missing else ""
    raise FileNotFoundError(
        f"Model weights are incomplete at {root}.{detail} Prepare the pinned checkpoint explicitly with "
        "the model's pinned revision (configs/models/) before generating."
    )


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
    history_policy: HistoryPolicy

    def __init__(self, repo: str, revision: str, **kwargs: Any):
        self.repo = repo
        self.revision = revision
        self.path = resolve_snapshot(repo, revision)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)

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


# ---- Qwen3.5 -------------------------------------------------------------------------------------------------------


class Qwen35Adapter(Adapter):
    name = "qwen35"
    history_policy = "drops_reasoning"  # Qwen3.5 templates drop reasoning from every non-final assistant turn

    def __init__(self, repo: str, revision: str, preserve_thinking: bool | None = None, **kwargs: Any):
        super().__init__(repo, revision)
        # Qwen3.8 keeps `reasoning_content` when preserve_thinking is unset/True; Qwen3.5 has no such kwarg.
        self.preserve_thinking = preserve_thinking
        if preserve_thinking:
            self.history_policy = "reasoning_content"

    def render(self, messages, *, thinking, template_kwargs):
        msgs = []
        for m in messages:
            if m["role"] == "assistant" and m.get("reasoning") is not None:
                if self.history_policy != "reasoning_content":
                    raise UnsupportedPlacement(f"{self.repo} template drops prior-turn reasoning")
                msgs.append(
                    {"role": "assistant", "content": m["content"], "reasoning_content": m["reasoning"]}
                )
            else:
                msgs.append({"role": m["role"], "content": m["content"]})
        kw = {"enable_thinking": thinking, **template_kwargs}
        if self.preserve_thinking is not None:
            kw.setdefault("preserve_thinking", self.preserve_thinking)
        return self._apply(msgs, **kw)


# ---- Gemma 4 -------------------------------------------------------------------------------------------------------


class Gemma4Adapter(Adapter):
    name = "gemma4"
    history_policy = "drops_reasoning"

    def render(self, messages, *, thinking, template_kwargs):
        msgs = []
        for m in messages:
            if m["role"] == "assistant" and m.get("reasoning") is not None:
                raise UnsupportedPlacement("Gemma 4 template drops prior-turn thoughts")
            msgs.append({"role": m["role"], "content": m["content"]})
        return self._apply(msgs, **{"enable_thinking": thinking, **template_kwargs})


# ---- gpt-oss -------------------------------------------------------------------------------------------------------
EFFORT = {"low": ReasoningEffort.LOW, "medium": ReasoningEffort.MEDIUM, "high": ReasoningEffort.HIGH}


class GptOssAdapter(Adapter):
    name = "gptoss"
    history_policy = "harmony_analysis"

    def __init__(self, repo: str, revision: str, **kwargs: Any):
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
SYSTEM_SUFFIX = " You do not currently have access to any functions. <functions></functions>"


class Olmo3Adapter(Adapter):
    name = "olmo3"
    history_policy = "inline_think"

    def __init__(self, repo: str, revision: str, think_model: bool = True, **kwargs: Any):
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
