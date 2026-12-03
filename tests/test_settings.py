"""How a setting renders a chat whose earlier assistant turns keep their reasoning as the model writes it
(retry_prompt.settings), on templates without a tokenizer."""

import pytest

from tests.conftest import CharTemplate

KEPT = [
    {"role": "user", "content": "Q"},
    {"role": "assistant", "content": "F1", "reasoning_as_written": "T1"},
    {"role": "user", "content": "again"},
]


class Turns(CharTemplate):
    """Writes each turn as the template of `name`'s family does (only what Setting.render relies on)."""

    forms = {
        "qwen35": "<|im_start|>{role}\n{content}<|im_end|>\n",
        "gemma4": "<|turn>{role}\n{content}<turn|>\n",
        "olmo3": "<{role}>{content}",
    }

    def __init__(self, name):
        self.name = name

    def render(self, messages, *, thinking, template_kwargs):
        if self.name == "gptoss":
            return super().render(messages, thinking=thinking, template_kwargs=template_kwargs)
        roles = {"assistant": "model"} if self.name == "gemma4" else {}
        turns = [
            self.forms[self.name].format(role=roles.get(m["role"], m["role"]), content=m["content"])
            for m in messages
        ]
        return [ord(c) for c in "".join(turns)]


def rendered(make_setting, family, messages=KEPT):
    setting = make_setting(template=Turns(family))
    return "".join(map(chr, setting.render(messages)))


def test_a_chat_without_kept_reasoning_goes_to_the_template(make_setting):
    plain = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "F", "reasoning": "T"}]
    assert rendered(make_setting, "gptoss", plain) == "<user>Q<assistant>[T]F"


def test_reasoning_kept_as_each_family_writes_it(make_setting):
    # gpt-oss: handed to its template as the turn's reasoning (the test template shows it in brackets)
    assert rendered(make_setting, "gptoss") == "<user>Q<assistant>[T1]F1<user>again"
    # Olmo 3: in the turn's content, the reasoning right after "<think>"
    assert rendered(make_setting, "olmo3") == "<user>Q<assistant><think>T1\n</think>\n\nF1<user>again"
    # Qwen3.5 and Gemma 4: put back into the rendered prompt
    assert rendered(make_setting, "qwen35") == (
        "<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\nT1\n</think>\n\nF1<|im_end|>\n"
        "<|im_start|>user\nagain<|im_end|>\n"
    )
    assert rendered(make_setting, "gemma4") == (
        "<|turn>user\nQ<turn|>\n<|turn>model\n<|channel>thought\nT1<channel|>F1<turn|>\n<|turn>user\nagain<turn|>\n"
    )


def test_several_earlier_turns_keep_their_own_reasoning(make_setting):
    two = [
        *KEPT,
        {"role": "assistant", "content": "F2", "reasoning_as_written": "T2"},
        {"role": "user", "content": "again"},
    ]
    assert rendered(make_setting, "olmo3", two) == (
        "<user>Q<assistant><think>T1\n</think>\n\nF1<user>again<assistant><think>T2\n</think>\n\nF2<user>again"
    )
    assert (
        rendered(make_setting, "gptoss", two)
        == "<user>Q<assistant>[T1]F1<user>again<assistant>[T2]F2<user>again"
    )
    assert rendered(make_setting, "qwen35", two).count("<think>\nT1\n</think>\n\nF1<|im_end|>") == 1
    assert rendered(make_setting, "qwen35", two).count("<think>\nT2\n</think>\n\nF2<|im_end|>") == 1
    # two turns with the same final response: the first keeps the first reasoning, the second the second
    same = [
        *KEPT,
        {"role": "assistant", "content": "F1", "reasoning_as_written": "T2"},
        {"role": "user", "content": "again"},
    ]
    text = rendered(make_setting, "qwen35", same)
    assert text.index("<think>\nT1\n</think>\n\nF1") < text.index("<think>\nT2\n</think>\n\nF1")
    assert text.count("<|im_start|>assistant\nF1<|im_end|>") == 0


def test_a_turn_that_cannot_be_found_once_stops_the_run(make_setting):
    # the user turn repeats the earlier turn as the template writes it
    quoting = [{"role": "user", "content": "<|im_start|>assistant\nF1<|im_end|>"}, *KEPT[1:]]
    with pytest.raises(ValueError, match="test.think: an earlier turn is 2 times in the prompt, not 1"):
        rendered(make_setting, "qwen35", quoting)

    class Lossy(Turns):
        def decode(self, ids):
            return super().decode(ids).replace("Q", "q")

    setting = make_setting(template=Lossy("qwen35"))
    with pytest.raises(
        ValueError, match="test.think: the rendered prompt does not survive decoding and encoding"
    ):
        setting.render(KEPT)


def test_every_assistant_turn_keeps_its_reasoning_or_none_does(make_setting):
    mixed = [*KEPT, {"role": "assistant", "content": "F2"}]
    for family in ("gptoss", "olmo3"):
        with pytest.raises(ValueError):
            rendered(make_setting, family, mixed)


def test_a_family_without_a_written_form_cannot_keep_reasoning(make_setting):
    with pytest.raises(KeyError, match="test"):
        make_setting().render(KEPT)  # the template of tests/conftest.py is of no family


def test_count_tokens_counts_the_text_only(make_setting):
    assert make_setting().count_tokens("abc") == 3


def test_the_text_that_closes_the_reasoning_and_the_tokens_that_end_a_turn(make_setting):
    from tests.test_continuation import CLOSE, Closing

    setting = make_setting(template=Closing())
    assert setting.reasoning_close() == ([ord(c) for c in CLOSE], CLOSE)
    # the template's stop token 7, the tokenizer's end token 0 and the one family end token it knows, 2
    assert setting.turn_ends() == {0, 2, 7}

    class NoEndToken(type(Closing.tokenizer)):
        eos_token_id = None

    class Bare(Closing):
        tokenizer = NoEndToken()

    assert make_setting(template=Bare()).turn_ends() == {2, 7}

    class Unread(Closing):  # a template that reads no final response after the closing text
        def split_output(self, text, *, thinking):
            return super().split_output(text.replace(CLOSE, ""), thinking=thinking)

    class Garbled(Closing):  # a tokenizer that does not give the closing text back
        def decode(self, ids):
            return super().decode(ids).strip()

    class OtherFinal(Closing):
        def split_output(self, text, *, thinking):
            return super().split_output(text + ".", thinking=thinking)

    for template in (Unread(), Garbled(), OtherFinal()):
        with pytest.raises(
            ValueError, match="test.think: '\\\\n</think>\\\\n\\\\n' does not close the reasoning"
        ):
            make_setting(template=template).reasoning_close()
