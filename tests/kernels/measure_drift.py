"""Measures how the error in a DeltaNet layer's memory grows with the text, and draws it.

    uv run python tests/kernels/measure_drift.py

It uses layer 0 of the 27B, whose input is simply the embedding of each token:

1. The CUDA kernels against PyTorch on the CPU, for the 1,074 tokens of the fixed texts.
2. PyTorch in FP32 against the same formula in FP64, for 32,768 tokens of WikiText-2. FP64 has 9
   more digits, so it counts as exact. A second FP32 version forgets in a more exact way.

The chart goes to docs/steps/11-drift.svg. Results: docs/steps/11-kernels-deltanet.md
"""

import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for conftest and kernel_testing

from deltanet_layer import LIMIT, compare, open_layer, real_text
from kernel_testing import relative_error

from llm_inference.bench.chart import STYLE
from llm_inference.model.config import load_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.model.weights import EMBEDDING
from llm_inference.quant.checkpoint import Int4Checkpoint
from llm_inference.reference.deltanet import (
    DeltaNetState,
    GatedDeltaNet,
    l2_normalize,
    update_and_read,
)
from llm_inference.reference.golden import MODEL
from llm_inference.reference.model import DecoderLayer

CHART = Path(__file__).resolve().parents[2] / "docs" / "steps" / "11-drift.svg"
TEXT = "wikitext-2/wikitext-2-raw/wiki.test.raw"
LONG = 32_768
EVERY = 64

Line = list[tuple[int, float]]  # tokens, error


class OtherPrecision:
    """The formula of GatedDeltaNet up to its memory, in FP64, or with another way to forget."""

    def __init__(self, layer: GatedDeltaNet, dtype: torch.dtype, forget_directly: bool) -> None:
        self.layer, self.dtype, self.forget_directly = layer, dtype, forget_directly
        config, device = layer.config, layer.conv_weight.device
        state = DeltaNetState(config, dtype, device)
        self.memory, self.conv_inputs = state.memory.to(dtype), state.conv_inputs

    def _product(self, linear, x: torch.Tensor) -> torch.Tensor:
        return x.to(self.dtype) @ linear.weight[slice(None)].to(self.dtype).T

    def add(self, x: torch.Tensor) -> None:
        g, c, count = self.layer, self.layer.config, len(x)
        inputs = torch.cat((self.conv_inputs, self._product(g.in_proj_qkv, x)))
        self.conv_inputs = inputs[count:]
        weight = g.conv_weight[:, 0].to(self.dtype)
        width = weight.shape[1]
        mixed = F.silu(sum(inputs[i : i + count] * weight[:, i] for i in range(width)))
        key_dim = c.linear_num_key_heads * c.linear_key_head_dim
        _, keys, values = mixed.split([key_dim, key_dim, mixed.shape[1] - 2 * key_dim], dim=-1)
        keys = l2_normalize(keys.reshape(count, c.linear_num_key_heads, -1))
        keys = keys.repeat_interleave(c.linear_num_value_heads // c.linear_num_key_heads, dim=1)
        values = values.reshape(count, c.linear_num_value_heads, -1)
        beta = self._product(g.in_proj_b, x).sigmoid()
        exponent = -g.decay_speed.to(self.dtype) * F.softplus(
            self._product(g.in_proj_a, x) + g.dt_bias.to(self.dtype)
        )
        decay = torch.ones_like(exponent) if self.forget_directly else exponent.exp()
        for i in range(count):
            if self.forget_directly:
                # expm1(e) is exp(e) - 1: the part to remove. It is small, so FP32 stores it well.
                self.memory += self.memory * exponent[i].expm1()[:, None, None]
            # The query only matters for reading. The memory does not depend on it.
            update_and_read(self.memory, keys[i], keys[i], values[i], beta[i], decay[i])


@torch.no_grad()
def measure_kernels(checkpoint: Int4Checkpoint, folder: Path) -> tuple[Line, Line]:
    """Errors of the kernels' memory, and of their worst output since the last entry."""
    layer, ours = open_layer(checkpoint, 0)
    x = real_text(checkpoint, folder)
    exact = OtherPrecision(layer.mixer, torch.float64, forget_directly=False)
    parts = layer.input_norm(x).split(EVERY)
    memory, output = [], []
    print(
        f"CUDA kernels, {len(x)} tokens\n{'tokens':>8}{'memory':>12}{'output':>12}{'to exact':>12}"
    )
    for part, errors in zip(parts, compare(layer, ours, x, EVERY), strict=True):
        exact.add(part)
        worst, to_exact = max(errors.outputs), relative_error(ours.memory, exact.memory)
        memory.append((errors.tokens, errors.memory))
        output.append((errors.tokens, worst))
        print(f"{errors.tokens:8}{errors.memory:12.7f}{worst:12.7f}{to_exact:12.7f}", flush=True)
    return memory, output


@torch.no_grad()
def measure_pytorch(checkpoint: Int4Checkpoint, models_dir: Path) -> Line:
    """Error of PyTorch's memory in FP32 against FP64, on the GPU because it is 32,768 tokens."""
    text = (models_dir / TEXT).read_text(encoding="utf-8")[: LONG * 8]
    tokens = ChatTokenizer(models_dir / MODEL).encode(text)[:LONG]
    assert len(tokens) == LONG
    layer = DecoderLayer(checkpoint.config, checkpoint, 0, "cuda")
    x = layer.input_norm(checkpoint.tensor(EMBEDDING, "cuda")[torch.tensor(tokens).cuda()])
    ours = DeltaNetState(checkpoint.config, torch.float32, "cuda")
    direct = OtherPrecision(layer.mixer, torch.float32, forget_directly=True)
    exact = OtherPrecision(layer.mixer, torch.float64, forget_directly=False)
    line = []
    print(f"\nPyTorch, {LONG} tokens\n{'tokens':>8}{'official':>12}{'direct':>12}")
    ends = [2**i for i in range(6, 16)]  # 64 to 32,768
    for start, end in zip([0, *ends], ends, strict=False):
        for part in x[start:end].split(2048):
            layer.mixer(part, ours)
            direct.add(part)
            exact.add(part)
        error, direct_error = (
            relative_error(m, exact.memory) for m in (ours.memory, direct.memory)
        )
        line.append((end, error))
        print(f"{end:8}{error:12.7f}{direct_error:12.7f}", flush=True)
    return line


def draw(lines: dict[str, Line]) -> str:
    """Both axes are logarithmic: a step to the right doubles the text."""
    width, height, left, right, top, bottom = 720, 400, 84, 696, 124, 352
    low, high = 1e-7, 1e-4

    def x_of(tokens: float) -> float:
        return left + (right - left) * math.log2(tokens / 64) / math.log2(LONG / 64)

    def y_of(error: float) -> float:
        return bottom - (bottom - top) * math.log10(error / low) / math.log10(high / low)

    colors = {1: ("#257de0", "#338ced"), 2: ("#f47230", "#e76624"), 3: ("#00b894", "#00a888")}
    light = "".join(f".s{i}{{stroke:{c[0]}}}.d{i}{{fill:{c[0]}}}" for i, c in colors.items())
    dark = "".join(f".s{i}{{stroke:{c[1]}}}.d{i}{{fill:{c[1]}}}" for i, c in colors.items())
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" aria-label="Error of a DeltaNet layer by length of text">',
        f"<style>{STYLE}{light}"
        ".line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}"
        ".ring{stroke:#ffffff;stroke-width:2}.limit{stroke:#666666;stroke-width:1.5;"
        "stroke-dasharray:6 4}@media (prefers-color-scheme:dark){"
        f"{dark}.ring{{stroke:#191919}}.limit{{stroke:#9c9c9c}}}}</style>",
        f'<rect class="surface" width="{width}" height="{height}"/>',
        '<text class="title" x="16" y="26">Rounding errors in DeltaNet, by length of the text'
        "</text>",
        '<text x="16" y="46">Relative error in layer 0 of the 27B. Both axes are logarithmic.'
        "</text>",
    ]
    for row, name in enumerate(lines):
        y = 66 + 17 * row
        svg += [
            f'<line class="line s{row + 1}" x1="16" x2="36" y1="{y}" y2="{y}"/>',
            f'<text x="44" y="{y + 4.5}">{name}</text>',
        ]
    for power in range(-7, -3):
        y = y_of(10.0**power)
        label = f"{10.0**power:.{-power}f}"
        svg += [
            f'<line class="axis" x1="{left}" x2="{right}" y1="{y:.1f}" y2="{y:.1f}"/>',
            f'<text x="{left - 8}" y="{y + 4.5:.1f}" text-anchor="end">{label}</text>',
        ]
    for power in range(6, 16):
        svg.append(
            f'<text x="{x_of(2**power):.1f}" y="{bottom + 20}" text-anchor="middle">'
            f"{2**power:,}</text>"
        )
    y = y_of(LIMIT)
    svg += [
        f'<text x="{(left + right) / 2}" y="{bottom + 40}" text-anchor="middle">Tokens</text>',
        f'<line class="limit" x1="{left}" x2="{right}" y1="{y:.1f}" y2="{y:.1f}"/>',
        f'<text x="{left + 4}" y="{y - 6:.1f}">Limit {LIMIT:.5f}</text>',
    ]
    for row, (name, line) in enumerate(lines.items(), start=1):
        points = [(x_of(tokens), y_of(error)) for tokens, error in line]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        end_x, end_y = points[-1]
        svg += [
            f'<polyline class="line s{row}" points="{path}"/>',
            f'<circle class="ring d{row}" cx="{end_x:.1f}" cy="{end_y:.1f}" r="5">'
            f"<title>{name}: {line[-1][1]:.7f} after {line[-1][0]:,} tokens</title></circle>",
        ]
    return "\n".join([*svg, "</svg>"]) + "\n"


def main() -> None:
    if "ENGINE_MODELS_DIR" not in os.environ:
        sys.exit("set ENGINE_MODELS_DIR to the folder with the downloaded models")
    models_dir = Path(os.environ["ENGINE_MODELS_DIR"])
    folder = models_dir / MODEL
    checkpoint = Int4Checkpoint(folder, load_config(folder))
    memory, output = measure_kernels(checkpoint, folder)
    pytorch = measure_pytorch(checkpoint, models_dir)
    lines = {
        "PyTorch against the exact memory (WikiText-2)": pytorch,
        "CUDA kernels against PyTorch: memory": memory,
        "CUDA kernels against PyTorch: output, worst of 64 tokens": output,
    }
    CHART.write_text(draw(lines), encoding="utf-8")
    print(f"\nChart: {CHART.name}")


if __name__ == "__main__":
    main()
