"""Compares our Gated DeltaNet with Hugging Face's: the output, and what the layer remembers.

To see the measured errors:

    uv run pytest tests/reference -s
"""

import pytest
import torch
from comparison import CONV_INPUTS_LIMIT, DELTANET_LIMIT, hf_deltanet_state
from conftest import QWEN_27B
from test_layers import check, random_input, random_module
from transformers import DynamicCache
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from llm_inference.model.config import parse_config
from llm_inference.reference.deltanet import (
    DeltaNetState,
    GatedDeltaNet,
    l2_normalize,
    update_and_read,
)


def run(layer: GatedDeltaNet, x: torch.Tensor, state: DeltaNetState, prompt: int) -> torch.Tensor:
    """Process a prompt at once, then the remaining tokens one by one, as in real use."""
    outputs = [layer(x[:prompt], state)]
    for i in range(prompt, x.shape[0]):
        outputs.append(layer(x[i : i + 1], state))
    return torch.cat(outputs)


def test_writing_and_reading_one_fact():
    """The example from the guide, small enough to check by hand."""
    memory = torch.zeros(1, 2, 2)
    key, no_decay = torch.tensor([[1.0, 0.0]]), torch.tensor([1.0])

    def step(value, beta, decay=no_decay):
        return update_and_read(
            memory, key, key, torch.tensor([value]), torch.tensor([beta]), decay
        ).tolist()

    assert step([10.0, 20.0], beta=1.0) == [[10.0, 20.0]]
    # Half of the way from (10, 20) to (30, 20). Ordinary linear attention would add them up.
    assert step([30.0, 20.0], beta=0.5) == [[20.0, 20.0]]
    # Nothing written, half forgotten.
    assert step([99.0, 99.0], beta=0.0, decay=torch.tensor([0.5])) == [[10.0, 10.0]]


def test_l2_norm_equals_hugging_face():
    # The error limits are too wide to notice a wrong epsilon. Short vectors make it visible.
    x = torch.randn(8, 16, generator=torch.Generator().manual_seed(0)) * 1e-3
    assert torch.equal(l2_normalize(x), hf.l2norm(x))


# --- The target model's exact sizes, with random weights. No downloads needed. ---


@pytest.fixture(scope="module")
def hf_config_27b():
    return Qwen3_5TextConfig(**QWEN_27B["text_config"])


@pytest.mark.parametrize("prompt", [24, 12], ids=["whole text", "token by token"])
def test_deltanet_at_27b_size(hf_config_27b, prompt):
    reference = random_module(lambda: hf.Qwen3_5GatedDeltaNet(hf_config_27b, layer_idx=0))
    x = random_input(hf_config_27b.hidden_size)
    cache = DynamicCache(config=hf_config_27b)
    expected = reference(x[None], cache=cache)[0]
    memory, conv_inputs = hf_deltanet_state(cache, layer=0)

    layer = GatedDeltaNet(parse_config(QWEN_27B), reference.get_parameter)
    state = DeltaNetState(layer.config, x.dtype, "cpu")
    check("DeltaNet, 27B size", [(run(layer, x, state, prompt), expected)], DELTANET_LIMIT)
    check("DeltaNet memory, 27B size", [(state.memory, memory)], DELTANET_LIMIT)
    check("DeltaNet conv inputs, 27B size", [(state.conv_inputs, conv_inputs)], CONV_INPUTS_LIMIT)


def test_weights_stored_in_fp32_are_rounded_to_bf16():
    # Some published models store these two in FP32. Forgetting to round them gives an error just
    # below the limit, so it needs its own test.
    stored = torch.tensor([1.001, 2.003])
    assert not torch.equal(stored.bfloat16().float(), stored)

    def weights(name: str) -> torch.Tensor:
        in_fp32 = name in ("norm.weight", "dt_bias")
        return stored if in_fp32 else torch.ones(2, 2, dtype=torch.bfloat16)

    layer = GatedDeltaNet(parse_config(QWEN_27B), weights)
    for rounded in (layer.norm.weight, layer.dt_bias):
        assert rounded.dtype == torch.bfloat16
        assert torch.equal(rounded, stored.bfloat16())
