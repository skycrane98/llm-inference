"""Measures the numbers behind the error limits. Results: docs/steps/05-reference-deltanet.md

    uv run python tests/reference/measure_errors.py rounding --device cpu
    uv run python tests/reference/measure_errors.py rounding --device cuda
    uv run python tests/reference/measure_errors.py mistakes
    uv run python tests/reference/measure_errors.py products

"rounding" shows how far two correct versions can be apart. A limit must be above that.
"mistakes" shows what wrong versions cause. A limit should be below that.
"products" shows how exact PyTorch's own matrix products are.

    error = length(ours - reference) / length(reference)
    length(v) = square root of the sum of all squared values

The reference is Hugging Face's model in BF16, with the weights of Qwen3.5-0.8B. Every layer gets
the input that Hugging Face's layer got. For a type of layer, the script reports the worst layer.
"""

import argparse
import os
import sys
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for conftest

from comparison import MODEL, Recording, load_hugging_face, read_texts
from conftest import QWEN_27B
from test_layers import attend, random_input, random_module, relative_error
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from llm_inference.model.config import load_config, parse_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.model.weights import Checkpoint
from llm_inference.reference import deltanet
from llm_inference.reference.deltanet import DeltaNetState, GatedDeltaNet
from llm_inference.reference.layers import KVCache, rope_tables
from llm_inference.reference.model import Model


class OtherOrder(TorchFunctionMode):
    """Runs our layers with every sum added in another order, as a CUDA kernel would.

    The precision stays the same: sums in FP32, and the result rounded to BF16 once. Matrix
    products, convolutions and the sums inside DeltaNet are shuffled and split into 8 parts. The
    means inside the norms are added one number after the other, which is the least exact order.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.linear:
            return self._product(args[0], args[1].T)
        if func is torch.Tensor.__matmul__:
            return self._product(*args)
        if func is F.conv1d:
            return self._convolution(*args)
        if func is torch.Tensor.sum and "dim" in kwargs:
            return self._sum(args[0], **kwargs)
        if func is torch.Tensor.mean:
            return self._mean(args[0])
        return func(*args, **kwargs)

    def __init__(self) -> None:
        super().__init__()
        self._known_orders: dict[tuple[int, torch.device], torch.Tensor] = {}

    def _order(self, count: int, device: torch.device) -> torch.Tensor:
        key = (count, device)
        if key not in self._known_orders:
            order = torch.randperm(count, generator=torch.Generator().manual_seed(0))
            self._known_orders[key] = order.to(device)
        return self._known_orders[key]

    def _product(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        parts = self._order(a.shape[-1], a.device).tensor_split(8)
        return sum(a[..., p].float() @ b[..., p, :].float() for p in parts).to(a.dtype)

    def _sum(self, x: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
        dim = dim % x.dim()
        shuffled = x.index_select(dim, self._order(x.shape[dim], x.device))
        return shuffled.unflatten(dim, (8, -1)).sum(dim + 1).sum(dim, keepdim=keepdim)

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        # NumPy's accumulate really adds one after the other, in FP32. PyTorch's sum does not.
        running_total = np.add.accumulate(x.cpu().numpy(), axis=-1)
        return torch.from_numpy(running_total[..., -1:]).to(x.device) / x.shape[-1]

    def _convolution(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        width = weight.shape[-1]
        windows = x.float().unfold(-1, width, 1) * weight[:, 0, None].float()
        return sum(windows[..., i] for i in reversed(range(width))).to(x.dtype)


def deltanet_errors(model: Model, recording: Recording) -> dict[str, list[float]]:
    """Compare the output and the final state of every DeltaNet layer."""
    errors: dict[str, list[float]] = {
        "DeltaNet output": [],
        "DeltaNet memory": [],
        "DeltaNet conv inputs": [],
    }
    for name, (x, reference) in recording.parts.items():
        if name.endswith("linear_attn"):
            index = int(name.split(".")[1])
            state = DeltaNetState(model.config, x.dtype, x.device)
            output = model.layers[index].mixer(x, state)
            memory, conv_inputs = recording.deltanet_state(index)
            errors["DeltaNet output"].append(relative_error(output, reference))
            errors["DeltaNet memory"].append(relative_error(state.memory, memory))
            errors["DeltaNet conv inputs"].append(relative_error(state.conv_inputs, conv_inputs))
    return errors


def other_layer_errors(model: Model, recording: Recording) -> dict[str, list[float]]:
    """Compare the layers of step 04."""
    errors: dict[str, list[float]] = {"RMSNorm": [], "MLP": [], "Attention": []}
    for name, (x, reference) in recording.parts.items():
        layer = model.layers[int(name.split(".")[1])]
        if name.endswith("input_layernorm"):
            errors["RMSNorm"].append(relative_error(layer.input_norm(x), reference))
        elif name.endswith("post_attention_layernorm"):
            errors["RMSNorm"].append(relative_error(layer.mlp_norm(x), reference))
        elif name.endswith("mlp"):
            errors["MLP"].append(relative_error(layer.mlp(x), reference))
        elif name.endswith("self_attn"):
            tokens = len(x)
            cos, sin = rope_tables(model.config, torch.arange(tokens, device=x.device), x.dtype)
            cache = KVCache(model.config, tokens, x.dtype, x.device)
            output = attend(layer.mixer, x, cos, sin, cache, prompt=tokens)
            errors["Attention"].append(relative_error(output, reference))
    return errors


def logits_of(model: Model, tokens: list[int]) -> torch.Tensor:
    return model.output(model(tokens, 0, model.new_state(len(tokens))))


def measure_rounding(folder: Path, device: str) -> None:
    config = load_config(folder)
    texts = read_texts(ChatTokenizer(folder))
    reference = load_hugging_face(folder, device)
    other_device = load_hugging_face(folder, "cpu") if device == "cuda" else None
    model = Model(Checkpoint(folder, config), device)

    names = list(texts)
    print(f"{device}, tokens per text: " + ", ".join(f"{n} {len(t)}" for n, t in texts.items()))
    print(f"{'':44}" + "".join(f"{name:>10}" for name in names) + f"{'worst':>10}")
    table: dict[str, list[float]] = {}
    for tokens in texts.values():
        recording = Recording(reference, tokens)
        for order, mode in (("our order", nullcontext()), ("other order", OtherOrder())):
            with mode:
                errors = other_layer_errors(model, recording) | deltanet_errors(model, recording)
                logits = logits_of(model, tokens)
            errors["Final scores"] = [relative_error(logits, recording.logits)]
            for what, values in errors.items():
                table.setdefault(f"{what}, {order}", []).append(max(values))
        if other_device:
            on_cpu = other_device(torch.tensor([tokens])).logits[0].to(device)
            error = relative_error(on_cpu, recording.logits)
            table.setdefault("Final scores, Hugging Face CPU and GPU", []).append(error)
    for what, values in table.items():
        print(f"{what:44}" + "".join(f"{v:10.6f}" for v in values) + f"{max(values):10.6f}")


# --- Deliberate mistakes ---


def update_with(mistake: str) -> Callable[..., torch.Tensor]:
    """Return a version of update_and_read with one step changed."""

    def update(memory, query, key, value, beta, decay):
        key, query, decay = key[:, :, None], query[:, :, None], decay[:, None, None]
        if mistake != "decay last":
            memory *= decay
        early_result = (memory * query).sum(dim=1)
        remembered = (memory * key).sum(dim=1)
        if mistake == "nothing subtracted":
            remembered = 0
        memory += key * ((value - remembered) * beta[:, None])[:, None, :]
        if mistake == "decay last":
            memory *= decay
        if mistake == "memory in BF16":
            memory.copy_(memory.bfloat16())
        if mistake == "keys and values exchanged":
            return (memory.transpose(1, 2) * query).sum(dim=1)
        return early_result if mistake == "read before update" else (memory * query).sum(dim=1)

    return update


def silu_before_convolution(self, x: torch.Tensor, state: DeltaNetState) -> torch.Tensor:
    inputs = torch.cat((state.conv_inputs, F.silu(x)))
    state.conv_inputs.copy_(inputs[x.shape[0] :])
    return F.conv1d(inputs.T[None], self.conv_weight, groups=x.shape[1])[0].T


def reverse_convolution(layer: GatedDeltaNet) -> None:
    layer.conv_weight = layer.conv_weight.flip(-1)


def exchange_beta_and_decay(layer: GatedDeltaNet) -> None:
    layer.in_proj_a, layer.in_proj_b = layer.in_proj_b, layer.in_proj_a


def leave_out_dt_bias(layer: GatedDeltaNet) -> None:
    layer.dt_bias = torch.zeros_like(layer.dt_bias)


def norm_with_one_plus_weight(layer: GatedDeltaNet) -> None:
    layer.norm.weight = 1 + layer.norm.weight


def larger_norm_epsilon(layer: GatedDeltaNet) -> None:
    layer.norm.eps = 1e-5


def readable(error: float) -> str:
    # Some mistakes make the memory grow without end. The exact number then means nothing.
    return f"{error:10.5f}" if error < 1000 else f"{'overflow':>10}"


def measure_mistakes(folder: Path) -> None:
    config = load_config(folder)
    checkpoint = Checkpoint(folder, config)
    tokens = read_texts(ChatTokenizer(folder))["mixed"]
    recording = Recording(load_hugging_face(folder, "cuda"), tokens)

    def keep_fp32_weights(layers: list[GatedDeltaNet]) -> None:
        indices = [i for i, kind in enumerate(config.layer_types) if kind == "linear_attention"]
        for i, layer in zip(indices, layers, strict=True):
            layer.norm.weight = checkpoint.tensor(f"layers.{i}.linear_attn.norm.weight", "cuda")

    def edit(change: Callable[[GatedDeltaNet], None]):
        return lambda layers: [change(layer) for layer in layers]

    def replace_update(mistake: str):
        return patch.object(deltanet, "update_and_read", update_with(mistake))

    # name -> (change to the layers, replaced code)
    mistakes = {
        "none": (None, None),
        "read before update": (None, replace_update("read before update")),
        "decay last": (None, replace_update("decay last")),
        "nothing subtracted": (None, replace_update("nothing subtracted")),
        "keys and values exchanged": (None, replace_update("keys and values exchanged")),
        "memory in BF16": (None, replace_update("memory in BF16")),
        "norm with 1 + weight": (edit(norm_with_one_plus_weight), None),
        "norm weights kept in FP32": (keep_fp32_weights, None),
        "convolution reversed": (edit(reverse_convolution), None),
        "SiLU before the convolution": (
            None,
            patch.object(GatedDeltaNet, "_convolve", silu_before_convolution),
        ),
        "beta and decay exchanged": (edit(exchange_beta_and_decay), None),
        "dt_bias left out": (edit(leave_out_dt_bias), None),
        "no l2 norm": (None, patch.object(deltanet, "l2_normalize", lambda x: x)),
        "norm epsilon 1e-5": (edit(larger_norm_epsilon), None),
        "l2 norm epsilon 1e-5": (None, patch.object(deltanet, "_L2_NORM_EPS", 1e-5)),
    }
    print(f"{'mistake':32}{'output':>10}{'memory':>10}{'scores':>10}")
    for name, (change, replacement) in mistakes.items():
        with replacement or nullcontext():
            model = Model(checkpoint, "cuda")
            if change:
                change([la.mixer for la in model.layers if isinstance(la.mixer, GatedDeltaNet)])
            errors = deltanet_errors(model, recording)
            scores = relative_error(logits_of(model, tokens), recording.logits)
        output, memory = max(errors["DeltaNet output"]), max(errors["DeltaNet memory"])
        print(f"{name:32}" + "".join(readable(error) for error in (output, memory, scores)))

    # In the 0.8B every value head has its own key head. Only the 27B's sizes show this mistake.
    hf_config = Qwen3_5TextConfig(**QWEN_27B["text_config"])
    reference = random_module(lambda: hf.Qwen3_5GatedDeltaNet(hf_config, layer_idx=0))
    x = random_input(hf_config.hidden_size)
    layer = GatedDeltaNet(parse_config(QWEN_27B), reference.get_parameter)
    in_blocks = patch.object(
        torch.Tensor, "repeat_interleave", lambda t, n, dim: torch.cat([t] * n, dim)
    )
    with in_blocks:
        output = layer(x, DeltaNetState(layer.config, x.dtype, "cpu"))
    error = relative_error(output, reference(x[None])[0])
    print(f"{'heads shared in blocks, 27B size':32}{error:10.5f}{'-':>10}{'-':>10}")


def measure_products() -> None:
    """Compare BF16 matrix products of random numbers with the exact result.

    "best" is the exact result rounded to BF16 once. No BF16 product can be closer.
    """
    row_counts = (1, 16, 128, 256)
    generator = torch.Generator().manual_seed(0)
    print(f"{'rows at once:':32}{'best':>10}" + "".join(f"{count:10}" for count in row_counts))
    # beta and decay of the 0.8B, the two shapes of its MLP, and beta and decay of the 27B
    for inputs, outputs in ((1024, 16), (1024, 3584), (3584, 1024), (5120, 48)):
        x = torch.randn(256, inputs, generator=generator).bfloat16()
        weight = torch.randn(outputs, inputs, generator=generator).bfloat16()
        exact = x.double() @ weight.double().T
        for device in ("cpu", "cuda"):
            errors = [relative_error(exact.bfloat16(), exact)]
            for count in row_counts:
                parts = [F.linear(part, weight.to(device)) for part in x.to(device).split(count)]
                errors.append(relative_error(torch.cat(parts).cpu(), exact))
            name = f"{inputs} to {outputs}, {device}"
            print(f"{name:32}" + "".join(f"{error:10.6f}" for error in errors))


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the numbers behind the error limits.")
    parser.add_argument("what", choices=["rounding", "mistakes", "products"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda", help="for rounding")
    args = parser.parse_args()
    if "ENGINE_MODELS_DIR" not in os.environ:
        parser.error("set ENGINE_MODELS_DIR to the folder with the downloaded models")
    torch.set_num_threads(8)  # more is not faster here, and leaves no room for a second run
    folder = Path(os.environ["ENGINE_MODELS_DIR"]) / MODEL
    if args.what == "products":
        measure_products()
    elif args.what == "rounding":
        measure_rounding(folder, args.device)
    else:
        measure_mistakes(folder)


if __name__ == "__main__":
    main()
