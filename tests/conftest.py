"""Shared by all tests."""

import os
from pathlib import Path

import pytest

from llm_inference.model.config import FULL_ATTENTION, LINEAR_ATTENTION

# Mixed on purpose: prose, code, other scripts, emoji, numbers and odd spacing.
SAMPLE_TEXT = """A recurrent state cannot be cut back to an earlier point, so we save copies of it.

def add(a, b):
    return a + b  # 1,000 numbers need 4 blocks of 256 threads

Größe, naïve café, 你好世界, привет мир, مرحبا بالعالم, 👩‍🚀🚀
\tTabs,   several   spaces, and a price of $1,234.56 on 2026-12-23.

Memory bandwidth limits how fast a language model can write. Every new token needs almost all of
the weights once, so a model with 14 GB of weights on a GPU that reads 896 GB per second cannot
write more than about 60 tokens per second, however fast the GPU can multiply. This is why the
size of the weights matters more than the number of calculations.
"""

# The settings of Qwen3.8-27B that the engine reads, copied from its config.json.
QWEN_27B = {
    "tie_word_embeddings": False,
    "text_config": {
        "model_type": "qwen3_5_text",
        "attention_bias": False,
        "attn_output_gate": True,
        "output_gate_type": "swish",
        "hidden_act": "silu",
        "vocab_size": 248320,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_hidden_layers": 64,
        "layer_types": ([LINEAR_ATTENTION] * 3 + [FULL_ATTENTION]) * 16,
        "rms_norm_eps": 1e-06,
        "max_position_embeddings": 262144,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
    },
}


@pytest.fixture(scope="session")
def models_dir() -> Path:
    folder = os.environ.get("ENGINE_MODELS_DIR")
    if not folder:
        pytest.fail("Set ENGINE_MODELS_DIR to the folder with the downloaded models.")
    return Path(folder)
