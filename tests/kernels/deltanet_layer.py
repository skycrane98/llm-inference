"""A whole DeltaNet layer made of CUDA kernels, and its comparison with PyTorch on the CPU.

Shared by the tests and by measure_drift.py.
"""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from conftest import SAMPLE_TEXT
from kernel_testing import relative_error, run_kernel

from llm_inference.model.config import ModelConfig
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.model.weights import EMBEDDING
from llm_inference.quant.checkpoint import Int4Checkpoint
from llm_inference.quant.int4 import Int4Matrix
from llm_inference.reference.deltanet import DeltaNetState, GatedDeltaNet
from llm_inference.reference.model import DecoderLayer

# The limit for every part except attention. docs/steps/06-int4-weights.md explains it.
LIMIT = 0.00005
L2_EPS = 1e-6  # written into Hugging Face's code, not in config.json


class DeltaNetOnTheGpu:
    """One DeltaNet layer. Every kernel gets the result of the one before it."""

    def __init__(self, config: ModelConfig, reference: GatedDeltaNet, weights, fused: bool) -> None:
        self.config, self.layer, self.fused = config, reference, fused
        # The small weights are BF16 on the GPU, as runtime.load_int4 uploads them.
        self.conv_weight = weights("conv1d.weight").bfloat16()
        self.a_log = weights("A_log").bfloat16()
        self.dt_bias = weights("dt_bias").bfloat16()
        self.norm_weight = weights("norm.weight").bfloat16()
        empty = DeltaNetState(config, torch.float32, "cpu")
        self.memory, self.conv_inputs = empty.memory, empty.conv_inputs
        self.times: dict[str, list[float]] = defaultdict(list)

    def run(self, kernel: str, numbers=None, label=None, *, out=None, **inputs):
        """Returns what the kernel changed: one tensor, or several by name."""
        tensors = dict(inputs)
        if out is not None:
            tensors["out"] = torch.full(out, torch.nan)
        changed, seconds = run_kernel(kernel, "simple", tensors, numbers)
        self.times[label or kernel].append(seconds)
        return next(iter(changed.values())) if len(changed) == 1 else changed

    def product(self, name: str, x: torch.Tensor) -> torch.Tensor:
        matrix: Int4Matrix = getattr(self.layer, name).weight
        rows, label = (matrix.shape[0],), f"int4_matvec {name}"
        return self.run(
            "int4_matvec", None, label, x=x, codes=matrix.codes, scales=matrix.scales, out=rows
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Process one token, [hidden_size], and update the state."""
        c = self.config
        key_heads = (c.linear_num_key_heads, c.linear_key_head_dim)
        value_heads = (c.linear_num_value_heads, c.linear_value_head_dim)
        keys_size = key_heads[0] * key_heads[1]

        projected = self.product("in_proj_qkv", x)
        if self.fused:
            return self.product("out_proj", self.fused_kernels(x, projected).flatten())
        mixed = self.run(
            "conv_step",
            x=projected,
            weight=self.conv_weight,
            history=self.conv_inputs,
            out=projected.shape,
        )
        self.conv_inputs = mixed["history"]
        active = self.run("silu", x=mixed["out"], out=projected.shape)
        query, key, value = active.split([keys_size, keys_size, value_heads[0] * value_heads[1]])

        to_unit = {"eps": L2_EPS, "scale": 1}
        to_query = {"eps": L2_EPS, "scale": key_heads[1] ** -0.5}
        query = self.run("l2_norm", to_query, x=query.view(key_heads), out=key_heads)
        key = self.run("l2_norm", to_unit, x=key.view(key_heads), out=key_heads)
        value = value.view(value_heads)
        beta = self.product("in_proj_b", x)
        beta = self.run("sigmoid", x=beta, out=beta.shape)
        decay = self.product("in_proj_a", x)
        decay = self.run(
            "decay_factor", x=decay, a_log=self.a_log, dt_bias=self.dt_bias, out=decay.shape
        )

        # The order matters: forget, correct, and only then read.
        memory = self.run("state_decay", memory=self.memory, decay=decay)
        remembered = self.run("state_read", memory=memory, vector=key, out=value_heads)
        self.memory = self.run(
            "state_update", memory=memory, key=key, value=value, remembered=remembered, beta=beta
        )
        found = self.run("state_read", memory=self.memory, vector=query, out=value_heads)

        eps = {"eps": c.rms_norm_eps}
        normed = self.run("head_norm", eps, x=found, weight=self.norm_weight, out=value_heads)
        gate = self.product("in_proj_z", x).view(value_heads)
        gated = self.run("silu_gate", gate=gate, up=normed, out=value_heads)
        return self.product("out_proj", gated.flatten())

    def fused_kernels(self, x: torch.Tensor, projected: torch.Tensor) -> torch.Tensor:
        """The same as in __call__, with two kernels for everything between the matrices."""
        c = self.config
        key_heads = (c.linear_num_key_heads, c.linear_key_head_dim)
        value_heads = (c.linear_num_value_heads, c.linear_value_head_dim)
        keys_size = key_heads[0] * key_heads[1]
        mixed = self.run(
            "conv_silu",
            x=projected,
            weight=self.conv_weight,
            history=self.conv_inputs,
            out=projected.shape,
        )
        self.conv_inputs = mixed["history"]
        query, key, value = mixed["out"].split(
            [keys_size, keys_size, projected.numel() - 2 * keys_size]
        )
        step = self.run(
            "state_step",
            {"l2_eps": L2_EPS, "norm_eps": c.rms_norm_eps},
            memory=self.memory,
            query=query.view(key_heads),
            key=key.view(key_heads),
            value=value.view(value_heads),
            a=self.product("in_proj_a", x),
            b=self.product("in_proj_b", x),
            a_log=self.a_log,
            dt_bias=self.dt_bias,
            norm_weight=self.norm_weight,
            gate=self.product("in_proj_z", x).view(value_heads),
            out=value_heads,
        )
        self.memory = step["memory"]
        return step["out"]


@dataclass(frozen=True)
class Errors:
    """How far the kernels are from PyTorch after some tokens."""

    tokens: int
    memory: float
    conv_inputs: float
    outputs: list[float]  # of each token since the last comparison


def open_layer(
    checkpoint: Int4Checkpoint, index: int, fused: bool = False
) -> tuple[DecoderLayer, DeltaNetOnTheGpu]:
    layer = DecoderLayer(checkpoint.config, checkpoint, index, "cpu")

    def weights(name: str) -> torch.Tensor:
        return checkpoint.tensor(f"layers.{index}.linear_attn.{name}")

    return layer, DeltaNetOnTheGpu(checkpoint.config, layer.mixer, weights, fused)


@torch.no_grad()
def compare(
    layer: DecoderLayer, ours: DeltaNetOnTheGpu, x: torch.Tensor, every: int
) -> Iterator[Errors]:
    """Give both versions the same tokens, [tokens, hidden_size], one after the other.

    Neither ever sees the other's state, so an error made early can grow. The state is compared
    after `every` tokens.
    """
    state, tokens = DeltaNetState(ours.config, torch.float32, "cpu"), 0
    for part in layer.input_norm(x).split(every):
        expected = layer.mixer(part, state)
        outputs = [
            relative_error(ours(token), right) for token, right in zip(part, expected, strict=True)
        ]
        tokens += len(part)
        yield Errors(
            tokens=tokens,
            memory=relative_error(ours.memory, state.memory),
            conv_inputs=relative_error(ours.conv_inputs, state.conv_inputs),
            outputs=outputs,
        )


def real_text(checkpoint: Int4Checkpoint, folder: Path) -> torch.Tensor:
    """The input of layer 0 for a text of over 1,000 tokens: simply their embeddings."""
    paths = sorted((Path(__file__).parents[1] / "reference" / "texts").glob("*.txt"))
    texts = [SAMPLE_TEXT, *(path.read_text(encoding="utf-8") for path in paths)]
    tokens = ChatTokenizer(folder).encode("\n".join(texts))
    return checkpoint.tensor(EMBEDDING)[torch.tensor(tokens)]
