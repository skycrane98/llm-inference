"""Compares our Gated DeltaNet with Hugging Face's: the output, and what the layer remembers.

To see the measured errors:

    uv run pytest tests/reference -s
"""

import pytest
import torch
from comparison import (
    CONV_INPUTS_LIMIT,
    DELTANET_LIMIT,
    MODEL,
    Recording,
    hf_deltanet_state,
    load_hugging_face,
    read_texts,
)
from conftest import QWEN_27B
from test_layers import check, random_input, random_module
from transformers import DynamicCache
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from llm_inference.model.config import LINEAR_ATTENTION, load_config, parse_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.model.weights import Checkpoint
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
#
# In the 0.8B model every value head has its own key head, in the 27B three share one. Testing only
# the small model would miss a mistake in the sharing.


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


# --- Every DeltaNet layer of the real 0.8B model, on inputs from real text. ---


@pytest.fixture(scope="module")
def checkpoint(models_dir):
    return Checkpoint(models_dir / MODEL, load_config(models_dir / MODEL))


@pytest.fixture(scope="module", params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def recording(request, models_dir):
    model = load_hugging_face(models_dir / MODEL, request.param)
    return Recording(model, read_texts(ChatTokenizer(models_dir / MODEL))["mixed"])


def layer_from(checkpoint, index: int, device) -> GatedDeltaNet:
    return GatedDeltaNet(
        checkpoint.config,
        lambda name: checkpoint.tensor(f"layers.{index}.linear_attn.{name}", device),
    )


@pytest.mark.model
@pytest.mark.parametrize("cached", [False, True], ids=["whole text", "token by token"])
def test_deltanet_layers(recording, checkpoint, cached):
    outputs, memories, conv_inputs = [], [], []
    for index, layer_type in enumerate(checkpoint.config.layer_types):
        if layer_type == LINEAR_ATTENTION:
            x, reference = recording.parts[f"layers.{index}.linear_attn"]
            layer = layer_from(checkpoint, index, x.device)
            state = DeltaNetState(checkpoint.config, x.dtype, x.device)
            ours = run(layer, x, state, prompt=len(x) // 2 if cached else len(x))
            memory, conv = recording.deltanet_state(index)
            outputs.append((ours, reference))
            memories.append((state.memory, memory))
            conv_inputs.append((state.conv_inputs, conv))
    assert len(outputs) == 18
    how = f"{'token by token' if cached else 'whole text'}, 0.8B on {x.device.type}"
    check(f"DeltaNet {how}", outputs, DELTANET_LIMIT)
    check(f"DeltaNet memory {how}", memories, DELTANET_LIMIT)
    check(f"DeltaNet conv inputs {how}", conv_inputs, CONV_INPUTS_LIMIT)


@pytest.mark.model
def test_weights_stored_in_fp32_are_rounded_to_bf16(checkpoint):
    # Forgetting this gives an error of 0.0045, just below the limit, so it needs its own test.
    name = "layers.0.linear_attn.norm.weight"
    stored = checkpoint.tensor(name)
    assert stored.dtype == torch.float32
    layer = layer_from(checkpoint, 0, "cpu")
    assert torch.equal(layer.norm.weight, stored.bfloat16())
    assert layer.dt_bias.dtype == torch.bfloat16
