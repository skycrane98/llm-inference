"""Compares the chunked form of DeltaNet with one token after the other, and with Hugging Face."""

import pytest
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as hugging_face

from llm_inference.reference.deltanet import l2_normalize, update_and_read
from llm_inference.reference.deltanet_chunked import update_and_read_chunks

HEADS, KEY_DIM, VALUE_DIM = 3, 32, 16


def random_inputs(tokens: int, speed: float) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(tokens)

    def random(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float64)

    return {
        "query": l2_normalize(random(HEADS, tokens, KEY_DIM)) * KEY_DIM**-0.5,
        "key": l2_normalize(random(HEADS, tokens, KEY_DIM)),
        "value": random(HEADS, tokens, VALUE_DIM),
        "beta": random(HEADS, tokens).sigmoid(),
        "decay_log": -speed * random(HEADS, tokens).abs(),
    }


# From tables that hardly fade to tables that are nearly empty after a few tokens.
@pytest.mark.parametrize("speed", [0.001, 0.1, 30.0])
@pytest.mark.parametrize("tokens", [1, 2, 63, 64, 65, 150])
def test_chunks_equal_one_token_after_the_other(tokens, speed):
    inputs = random_inputs(tokens, speed)
    start = torch.ones(HEADS, KEY_DIM, VALUE_DIM, dtype=torch.float64)
    expected_memory, expected = start.clone(), []
    for t in range(tokens):
        now = {name: tensor[:, t] for name, tensor in inputs.items()}
        now["decay"] = now.pop("decay_log").exp()
        expected.append(update_and_read(expected_memory, **now))
    memory = start.clone()
    found = update_and_read_chunks(memory, **inputs)
    torch.testing.assert_close(found, torch.stack(expected, dim=1), rtol=0, atol=1e-12)
    torch.testing.assert_close(memory, expected_memory, rtol=0, atol=1e-12)


def test_slow_forgetting_after_very_fast_forgetting():
    """In FP32. Subtracting two long sums of logarithms would lose the digits of the slow ones."""
    inputs = random_inputs(64, 0.0)
    inputs["decay_log"][:, :32], inputs["decay_log"][:, 32:] = -1000, -0.0013
    start = torch.ones(HEADS, KEY_DIM, VALUE_DIM, dtype=torch.float64)
    expected_memory, memory = start.clone(), start.float()
    expected = []
    for t in range(64):
        now = {name: tensor[:, t] for name, tensor in inputs.items()}
        now["decay"] = now.pop("decay_log").exp()
        expected.append(update_and_read(expected_memory, **now))
    found = update_and_read_chunks(memory, **{name: x.float() for name, x in inputs.items()})
    torch.testing.assert_close(found.double(), torch.stack(expected, dim=1), rtol=0, atol=1e-6)
    torch.testing.assert_close(memory.double(), expected_memory, rtol=0, atol=2e-6)


@pytest.mark.parametrize("tokens", [64, 150])
def test_chunks_equal_hugging_face(tokens):
    inputs = {name: tensor.float() for name, tensor in random_inputs(tokens, 0.1).items()}
    start = torch.ones(HEADS, KEY_DIM, VALUE_DIM)
    memory = start.clone()
    found = update_and_read_chunks(memory, **inputs)

    # Hugging Face scales the queries itself, and has the heads behind the tokens.
    query, key, value, beta, decay_log = (x.transpose(0, 1)[None] for x in inputs.values())
    expected, expected_memory = hugging_face.torch_chunk_gated_delta_rule(
        query * KEY_DIM**0.5, key, value, decay_log, beta,
        initial_state=start[None], output_final_state=True,
    )  # fmt: skip
    torch.testing.assert_close(found, expected[0].transpose(0, 1), rtol=0, atol=1e-5)
    torch.testing.assert_close(memory, expected_memory[0], rtol=0, atol=1e-5)
