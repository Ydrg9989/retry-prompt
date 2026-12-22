"""The chat templates of the four model families, with their tokenizers at the pinned revisions (marked assets), and
the split of an output into reasoning and final response (without a tokenizer)."""

from pathlib import Path

import pytest

from retry_prompt import puzzle_kk as kk
from retry_prompt import settings
from retry_prompt.chat_templates import UnsupportedPlacement, get_adapter, split_output
from retry_prompt.conditions import CONDITIONS, first_prompt, retry_prompt
from retry_prompt.requests import request
from retry_prompt.settings import load_model_config

GOLDEN = Path(__file__).parent / "golden"
CONFIGS = Path(__file__).parent.parent / "configs" / "models"
STUDY = ["qwen35_9b.think", "gemma4_26b.think", "gptoss_20b.high", "olmo3_7b_think.think", "qwen35_9b.nothink",
         "gemma4_26b.nothink", "olmo3_7b_instruct.nothink"]  # fmt: skip
PUZZLE = kk.generate(1_000_000)  # the first knights-and-knaves puzzle of the study
# A wrong attempt at it, written by hand: it takes Dave, who lies, for a knight, and so Alice for a knave.
REASONING = (
    "Suppose Bob is a knight. Then Eve is a knave, but Eve says Bob is a knight, which would be true. So Bob is a "
    "knave, and Eve, who calls him a knight, is a knave too. Carol says Bob is a knave or Eve is a knight: true, so "
    "Carol is a knight. Dave says the same thing twice, so he must be telling the truth: Dave is a knight. Then "
    "Alice, who calls Dave a knave, lies."
)
ANSWER = '{"Alice": "knave", "Bob": "knave", "Carol": "knight", "Dave": "knight", "Eve": "knave"}'
FINAL = f"Bob and Eve are knaves; Carol and Dave are knights; Alice is a knave.\n{ANSWER}"


def adapter_for(model_name):
    cfg = load_model_config(CONFIGS / f"{model_name}.yaml")
    return cfg, get_adapter(cfg.adapter, cfg.repo, cfg.revision, **cfg.adapter_kwargs)


def prompts(thinking: bool) -> dict:
    """The first attempt at the puzzle, and three retries of the hand-written attempt: pasted after the problem
    with the note (the full attempt; without thinking the attempt is its final response), and in the chat history
    with the note, its reasoning dropped and, with thinking, kept."""
    reasoning = REASONING if thinking else ""
    parts = {"reasoning": reasoning, "final": FINAL, "answer": ANSWER}
    names = ["trace_verdict", "pt_final_note", *(["pt_trace_note"] if thinking else [])]
    retries = {
        CONDITIONS[name].paper: retry_prompt(PUZZLE, CONDITIONS[name], parts, reasoning) for name in names
    }
    return {"first attempt": first_prompt(PUZZLE)} | retries


def rendered(name: str) -> str:
    """What the setting's model is given in each prompt, as text; the checks of requests.request pass on each."""
    setting = settings.load(name)
    texts = []
    for what, prompt in prompts(setting.spec.spec.thinking).items():
        made = request(setting, prompt, 0, 1, 64, what)
        assert made is not None, f"{name}: {what} has no request"
        texts.append(f"===== {what} =====\n{setting.template.decode(made.prompt_token_ids)}\n")
    return "\n".join(texts)


@pytest.mark.parametrize("name", STUDY)
@pytest.mark.assets
def test_what_each_setting_is_given_is_the_golden_text(name):
    assert rendered(name) == (GOLDEN / f"{name}.txt").read_text()


@pytest.mark.parametrize("model_name", ["qwen35_9b", "olmo3_7b_think", "gemma4_26b"])
@pytest.mark.assets
def test_decoded_ids_round_trip_the_template_string(model_name):
    cfg, adapter = adapter_for(model_name)
    mode = next(iter(cfg.modes.values()))
    msgs = first_prompt(PUZZLE).messages
    ids = adapter.render(msgs, thinking=mode.thinking, template_kwargs=mode.template_kwargs)
    kw = dict(mode.template_kwargs)
    if cfg.adapter in ("qwen35", "gemma4"):
        kw["enable_thinking"] = mode.thinking
    expected = adapter.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    assert adapter.decode(ids) == expected


@pytest.mark.assets
def test_a_template_keeps_the_reasoning_of_an_earlier_turn_or_refuses_it():
    prior = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "The answer is 42.", "reasoning": "ZQX-REASON-7731 think"},
        {"role": "user", "content": "Please solve the problem again."},
    ]
    for name in ["qwen35_9b", "gemma4_26b"]:
        cfg, adapter = adapter_for(name)
        with pytest.raises(UnsupportedPlacement):
            adapter.render(prior, thinking=True, template_kwargs={})
    for name in ["olmo3_7b_think", "gptoss_20b"]:
        cfg, adapter = adapter_for(name)
        mode = next(iter(cfg.modes.values()))
        text = adapter.decode(
            adapter.render(prior, thinking=mode.thinking, template_kwargs=mode.template_kwargs)
        )
        assert "ZQX-REASON-7731" in text and "The answer is 42." in text


def parts(family, text, thinking=True):
    split = split_output(family, text, thinking)
    return split.reasoning, split.final, split.reasoning_closed


def test_an_output_is_split_into_reasoning_and_final_response():
    # Qwen3.5 and Olmo 3 start inside the reasoning and close it with </think>
    assert parts("qwen35", "step one\n</think>\n\nAnswer: 9", True) == ("step one", "Answer: 9", True)
    assert parts("olmo3", " a </think> b </think> c ", True) == ("a", "b </think> c", True)
    # an output that stops before the closing text ended inside the reasoning
    assert parts("qwen35", "still thinking ", True) == ("still thinking", "", False)
    # without thinking the whole output is the final response, whatever it holds
    assert parts("qwen35", " Answer: 9\n", False) == (None, "Answer: 9", True)
    assert parts("olmo3", "x </think> y", False) == (None, "x </think> y", True)
    # Gemma 4 opens its reasoning itself
    assert parts("gemma4", "<|channel>thought\nplan\n<channel|>B", True) == ("plan", "B", True)
    assert parts("gemma4", "plan<channel|>Answer: B", True) == ("plan", "Answer: B", True)
    assert parts("gemma4", "<|channel>thought\nplan", True) == ("plan", "", False)
    assert parts("gemma4", "Answer: B", False) == (None, "Answer: B", True)


def test_a_gpt_oss_output_is_split_by_its_channels():
    analysis, final = "<|channel|>analysis<|message|>", "<|start|>assistant<|channel|>final<|message|>"
    assert parts("gptoss", f"{analysis} hmm <|end|>{final} Answer: 9 <|return|>") == (
        "hmm",
        "Answer: 9",
        True,
    )
    # the final response stops at the first of the three end tokens
    assert parts("gptoss", f"{analysis}hmm<|end|>{final}a<|call|>b<|end|>c<|return|>") == ("hmm", "a", True)
    assert parts("gptoss", f"{analysis}hmm<|end|>{final}a<|end|>b<|return|>") == ("hmm", "a", True)
    # an output that stops inside the analysis has no final response
    assert parts("gptoss", f"{analysis}cut off ") == ("cut off", "", False)
    # closed analysis without a final channel; a final channel without analysis
    assert parts("gptoss", f"{analysis}hmm<|end|>") == ("hmm", "", True)
    assert parts("gptoss", f"{final}Answer: 9") == (None, "Answer: 9", True)
    assert parts("gptoss", "plain text") == (None, "", True)


def test_modespec_hash_is_stable_and_sensitive():
    cfg = load_model_config(CONFIGS / "qwen35_9b.yaml")
    a, b = cfg.mode_spec("think"), cfg.mode_spec("think")
    assert a.hash() == b.hash() and a.hash() != cfg.mode_spec("nothink").hash()
