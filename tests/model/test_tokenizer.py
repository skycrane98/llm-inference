"""Compares our tokenizer with Hugging Face's, for the test model and the target model."""

import pytest
from conftest import SAMPLE_TEXT
from transformers import AutoTokenizer

from llm_inference.model.tokenizer import ChatTokenizer

pytestmark = pytest.mark.model


@pytest.fixture(scope="module", params=["Qwen3.5-0.8B", "Qwen3.8-27B"])
def tokenizers(request, models_dir):
    folder = models_dir / request.param
    return ChatTokenizer(folder), AutoTokenizer.from_pretrained(folder)


@pytest.mark.parametrize(
    "text",
    [
        SAMPLE_TEXT,
        "",
        " ",
        "\n\n\n",
        "<|im_start|>user\nHi<|im_end|>\n",
        "e\u0301 and \u00e9",  # the same letter written in two ways
    ],
)
def test_encoding_matches(tokenizers, text):
    ours, reference = tokenizers
    tokens = ours.encode(text)
    assert tokens == reference.encode(text)
    for skip in (False, True):
        assert ours.decode(tokens, skip) == reference.decode(tokens, skip_special_tokens=skip)


CHATS = {
    "one question": [{"role": "user", "content": "What is 2 + 2?"}],
    "several turns": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi <b>there</b>"},
        {"role": "assistant", "content": "Hello!", "reasoning_content": "A greeting."},
        {"role": "user", "content": "你好"},
    ],
    "tool call": [
        {"role": "user", "content": "Weather in Köln?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "weather", "arguments": {"city": ["Köln"]}}}],
        },
        {"role": "tool", "content": "Rain & wind"},
    ],
}


@pytest.mark.parametrize("chat", CHATS.values(), ids=CHATS.keys())
@pytest.mark.parametrize("options", [{}, {"enable_thinking": False}, {"enable_thinking": True}])
def test_chat_format_matches(tokenizers, chat, options):
    ours, reference = tokenizers
    expected = reference.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, **options
    )
    assert ours.format_chat(chat, **options) == expected


def test_stop_tokens_are_the_same_for_all_models(tokenizers):
    ours, reference = tokenizers
    names = ["<|im_end|>", "<|endoftext|>"]
    assert ours.stop_tokens == set(reference.convert_tokens_to_ids(names))
