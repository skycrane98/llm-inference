"""Converts a GGUF file of llama.cpp to our INT4 format.

    uv run python -m llm_inference.quant.convert GGUF_FILE ORIGINAL_FOLDER NEW_FOLDER

All three are inside ENGINE_MODELS_DIR. ORIGINAL_FOLDER has the published config.json and tokenizer.

The INT4 numbers are only moved, never calculated again, so that llama.cpp and this engine use
exactly the same weights. llama.cpp's own converter changed five things, which are undone here:

1. The names.
2. Norms are stored as (1 + weight). Only the norm inside DeltaNet is not.
3. A_log is stored as -exp(A_log).
4. The convolution weights have one dimension less.
5. The value heads of DeltaNet are in another order, see `value_head_order`.
"""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from llm_inference.model.config import ModelConfig, load_config
from llm_inference.model.weights import EMBEDDING, OUTPUT_LAYER, expected_shapes
from llm_inference.quant.checkpoint import FORMAT, INDEX_FILE
from llm_inference.quant.gguf import FP32, Q4_0, GgufTensor, read_gguf
from llm_inference.quant.int4 import GROUP

_NAMES = {
    "token_embd.weight": EMBEDDING,
    "output_norm.weight": "norm.weight",
    "output.weight": OUTPUT_LAYER,
}
_LAYER_NAMES = {
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "ssm_a": "linear_attn.A_log",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_norm.weight": "linear_attn.norm.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
}
_COPIED_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",  # the small models do not have this one
)


def our_name(name: str, config: ModelConfig) -> str | None:
    """Translate a name. None: the layer for speculative decoding, which is not used yet."""
    if not name.startswith("blk."):
        return _NAMES[name]
    _, index, rest = name.split(".", 2)
    if int(index) >= config.num_layers:
        return None
    return f"layers.{index}.{_LAYER_NAMES[rest]}"


def split_blocks(tensor: GgufTensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return codes, uint8 [rows, groups, 16], and scales, FP16 [rows, groups].

    A Q4_0 block is a scale followed by 16 bytes. Byte i holds weight i in its low 4 bits and weight
    16 + i in the high ones. In our format, neighbouring weights share a byte.
    """
    rows, columns = tensor.shape
    blocks = torch.from_numpy(tensor.data.copy()).view(rows, columns // GROUP, 18)
    scales = blocks[..., :2].contiguous().view(torch.float16)[..., 0]
    packed = blocks[..., 2:]
    codes = torch.cat((packed & 15, packed >> 4), dim=-1)  # one per byte, weights 0 to 31
    return codes[..., ::2] | codes[..., 1::2] << 4, scales


def value_head_order(config: ModelConfig) -> torch.Tensor:
    """For each of our value heads, its position in llama.cpp's file.

    With 2 key heads and 3 value heads for each, we store the value heads by key head: 0 0 0 1 1 1.
    llama.cpp stores them as 0 1 0 1 0 1. So our heads 0, 1, 2 are its heads 0, 2, 4.
    """
    key_heads = config.linear_num_key_heads
    return torch.arange(config.linear_num_value_heads).view(-1, key_heads).T.flatten()


def reorder(tensor: torch.Tensor, heads: torch.Tensor, dim: int = 0, start: int = 0):
    """Put the value heads into our order. They take up `dim` from `start` to its end."""
    size = (tensor.shape[dim] - start) // len(heads)  # of one head
    moved = (heads[:, None] * size + torch.arange(size)).flatten() + start
    return tensor.index_select(dim, torch.cat((torch.arange(start), moved)))


def convert_tensor(name: str, tensor: GgufTensor, config: ModelConfig) -> dict[str, torch.Tensor]:
    """Return what our file stores for this tensor. `name` is ours."""
    if tensor.type == FP32:
        parts = {name: torch.from_numpy(tensor.data.copy()).view(torch.float32).view(tensor.shape)}
        if name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight"):
            parts[name] = parts[name] - 1
        elif name.endswith("A_log"):
            parts[name] = torch.log(-parts[name])
        elif name.endswith("conv1d.weight"):
            parts[name] = parts[name][:, None]
    else:
        codes, scales = split_blocks(tensor)
        parts = {f"{name}.codes": codes, f"{name}.scales": scales}

    heads = value_head_order(config)
    if name.endswith((".in_proj_qkv.weight", ".conv1d.weight")):
        queries_and_keys = 2 * config.linear_num_key_heads * config.linear_key_head_dim
        parts = {n: reorder(t, heads, start=queries_and_keys) for n, t in parts.items()}
    elif name.endswith((".in_proj_z.weight", ".in_proj_a.weight", ".in_proj_b.weight")) or (
        name.endswith((".A_log", ".dt_bias"))
    ):
        parts = {n: reorder(t, heads) for n, t in parts.items()}
    elif name.endswith("linear_attn.out_proj.weight"):
        # The heads are columns here. This moves whole groups: a head has 128 values, 4 groups.
        if config.linear_value_head_dim % GROUP:
            raise ValueError("a value head must consist of whole groups")
        parts = {n: reorder(t, heads, dim=1) for n, t in parts.items()}
    return {n: (t.flatten(1) if n.endswith(".codes") else t) for n, t in parts.items()}


def check_tensors(tensors: dict[str, GgufTensor], config: ModelConfig) -> None:
    """Compare names, shapes and types with what the model needs. `tensors` has our names."""
    # The file leaves out the convolution's dimension of size 1.
    expected = {
        name: (tuple(size for size in shape if size != 1), Q4_0 if len(shape) == 2 else FP32)
        for name, shape in expected_shapes(config).items()
    }
    found = {name: (tensor.shape, tensor.type) for name, tensor in tensors.items()}
    wrong = [n for n in expected.keys() | found.keys() if expected.get(n) != found.get(n)]
    if wrong:
        details = [f"{n}: {found.get(n)}, expected {expected.get(n)}" for n in sorted(wrong)]
        raise ValueError(f"the GGUF file does not fit config.json (shape, type): {details[:5]}")


def convert(gguf: Path, original: Path, target: Path) -> None:
    config = load_config(original)
    tensors = {
        name: tensor
        for gguf_name, tensor in read_gguf(gguf).items()
        if (name := our_name(gguf_name, config))
    }
    check_tensors(tensors, config)  # before writing anything: the 27B has 14 GB
    target.mkdir()  # an error if it exists, so that nothing is overwritten
    for file in _COPIED_FILES:
        if (original / file).exists():
            shutil.copyfile(original / file, target / file)

    # One file per layer, so that only one layer at a time is in memory.
    files: dict[str, dict[str, GgufTensor]] = {}
    for name, tensor in tensors.items():
        part = "-".join(name.split(".")[:2]).removesuffix("-weight")  # for example layers-0
        files.setdefault(f"{part}.safetensors", {})[name] = tensor
    weight_map = {}
    for file, content in files.items():
        parts = {}
        for name, tensor in content.items():
            parts |= convert_tensor(name, tensor, config)
        save_file({name: part.contiguous() for name, part in parts.items()}, target / file)
        weight_map |= dict.fromkeys(parts, file)

    with gguf.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    index = {
        "metadata": {"format": FORMAT, "source": gguf.name, "source_sha256": checksum},
        "weight_map": weight_map,
    }
    # Written last: a folder without it was not finished.
    (target / INDEX_FILE).write_text(json.dumps(index, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a GGUF file to our INT4 format.")
    parser.add_argument("gguf", help="for example Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-all-INT4.gguf")
    parser.add_argument("original", help="folder with config.json and the tokenizer")
    parser.add_argument("target", help="folder to create")
    args = parser.parse_args()
    if "ENGINE_MODELS_DIR" not in os.environ:
        parser.error("set ENGINE_MODELS_DIR to the folder with the downloaded models")
    models = Path(os.environ["ENGINE_MODELS_DIR"])
    convert(models / args.gguf, models / args.original, models / args.target)
    size = sum(path.stat().st_size for path in (models / args.target).glob("*.safetensors"))
    print(f"Wrote {models / args.target}, {size / 2**20:,.1f} MiB of weights")


if __name__ == "__main__":
    main()
