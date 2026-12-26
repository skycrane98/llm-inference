"""Prepares a model for the CUDA engine: which weights it has, where they go, and loading them.

Print the memory budget of a model, without loading it:
    uv run python -m llm_inference.runtime Qwen3.8-27B --format int4 --context 32768

Only the model's config.json is needed for that. This module needs the compiled CUDA code.
"""

import argparse
import os
from pathlib import Path

import torch

from llm_inference import _native
from llm_inference.model.config import FULL_ATTENTION, ModelConfig, load_config
from llm_inference.model.weights import EMBEDDING, expected_shapes
from llm_inference.quant.checkpoint import Int4Checkpoint
from llm_inference.quant.int4 import Int4Matrix

BF16 = _native.WeightFormat.BF16
INT4 = _native.WeightFormat.INT4

# Results that live only while one token is calculated. The largest is the list of scores, one FP32
# number per vocabulary entry: 1 MB for the 27B. All others are vectors of at most 35 KB. The rest
# leaves room for handling several prompt tokens at once, and is only 0.3% of the GPU memory.
SCRATCH_BYTES = 256 << 20


def model_shape(config: ModelConfig) -> _native.ModelShape:
    c = config
    shape = _native.ModelShape()
    shape.layers = [
        _native.LayerType.ATTENTION if kind == FULL_ATTENTION else _native.LayerType.DELTANET
        for kind in c.layer_types
    ]
    shape.kv_heads = c.num_kv_heads
    shape.head_dim = c.head_dim
    shape.value_heads = c.linear_num_value_heads
    shape.key_dim = c.linear_key_head_dim
    shape.value_dim = c.linear_value_head_dim
    shape.conv_channels = (
        2 * c.linear_num_key_heads * c.linear_key_head_dim
        + c.linear_num_value_heads * c.linear_value_head_dim
    )
    shape.conv_history = c.linear_conv_width - 1
    return shape


def weight_specs(
    config: ModelConfig, matrix_format: _native.WeightFormat
) -> list[_native.WeightSpec]:
    """List all weights in the order of the model.

    `matrix_format` applies to the matrices. Norms, convolutions and other small weights are always
    BF16. The embedding table is a matrix too, but it is only looked up and never multiplied. It
    stays in CPU memory, unless it is also the output layer.
    """
    specs = []
    for name, shape in expected_shapes(config).items():
        on_gpu = name != EMBEDDING or config.tie_embeddings
        weight_format = matrix_format if len(shape) == 2 else BF16
        specs.append(_native.WeightSpec(name, shape, weight_format, on_gpu))
    return specs


def bf16_bits(tensor: torch.Tensor):
    """The tensor as a NumPy array. NumPy has no BF16, so the bits are passed as uint16."""
    return tensor.to("cpu", torch.bfloat16).contiguous().view(torch.uint16).numpy()


def from_bf16_bits(array) -> torch.Tensor:
    return torch.from_numpy(array).view(torch.bfloat16)


def load_int4(model_dir: Path, max_context: int) -> _native.ModelMemory:
    """Make room for a converted model and copy all its weights to the GPU."""
    config = load_config(model_dir)
    checkpoint = Int4Checkpoint(model_dir, config)
    specs = weight_specs(config, INT4)
    # Before reading any weights, so that a model that does not fit fails at once.
    memory = _native.ModelMemory(model_shape(config), specs, max_context, SCRATCH_BYTES)
    for name in (spec.name for spec in specs):
        weight = checkpoint.tensor(name)
        if isinstance(weight, Int4Matrix):
            memory.upload(name, weight.codes.numpy(), weight.scales.numpy())
        else:
            # The files store these in FP32. They come from a BF16 model, so nothing is lost.
            memory.upload(name, bf16_bits(weight))
    if missing := memory.missing_weights():
        raise RuntimeError(f"weights were not loaded: {missing[:5]}")
    return memory


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the memory budget of a model.")
    parser.add_argument("model", help="folder name inside ENGINE_MODELS_DIR")
    parser.add_argument("--format", choices=["bf16", "int4"], required=True)
    parser.add_argument("--context", type=int, required=True, help="number of tokens")
    args = parser.parse_args()
    if "ENGINE_MODELS_DIR" not in os.environ:
        parser.error("set ENGINE_MODELS_DIR to the folder with the downloaded models")

    config = load_config(Path(os.environ["ENGINE_MODELS_DIR"]) / args.model)
    specs = weight_specs(config, INT4 if args.format == "int4" else BF16)
    plan = _native.plan_memory(model_shape(config), specs, args.context, SCRATCH_BYTES)
    free = _native.free_gpu_memory()
    print(_native.describe_plan(plan, free), end="")
    print("This fits." if plan.gpu_total <= free else "This does NOT fit.")


if __name__ == "__main__":
    main()
