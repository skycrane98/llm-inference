"""Tests for reading config.json. No downloads needed."""

import copy

import pytest
from conftest import QWEN_27B

from llm_inference.model.config import FULL_ATTENTION, LINEAR_ATTENTION, parse_config


def test_reads_the_27b_settings():
    config = parse_config(QWEN_27B)
    assert config.num_layers == 64
    assert config.layer_types.count(FULL_ATTENTION) == 16
    assert config.layer_types[:4] == (LINEAR_ATTENTION,) * 3 + (FULL_ATTENTION,)
    assert (config.num_heads, config.num_kv_heads, config.head_dim) == (24, 4, 256)
    assert (config.rope_dim, config.rope_theta) == (64, 1e7)
    assert config.rms_norm_eps == 1e-6
    assert not config.tie_embeddings


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("model_type", "llama"),
        ("hidden_act", "gelu"),
        ("attention_bias", True),
        ("attn_output_gate", False),
        ("output_gate_type", "sigmoid"),
        ("layer_types", ["sliding_attention"] * 64),
        ("num_hidden_layers", 63),
        ("num_key_value_heads", 5),
    ],
)
def test_unsupported_settings_are_rejected(name, value):
    raw = copy.deepcopy(QWEN_27B)
    raw["text_config"][name] = value
    with pytest.raises(ValueError):
        parse_config(raw)
