"""Reads model weights from safetensors files, one tensor at a time."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from llm_inference.model.config import FULL_ATTENTION, ModelConfig

# Tensors of the text model start with this. We leave it out of our own names.
_TEXT_PREFIX = "model.language_model."
# The image encoder, and the extra layer for speculative decoding. Neither is used yet.
_SKIPPED_PREFIXES = ("model.visual.", "mtp.")

EMBEDDING = "embed_tokens.weight"
OUTPUT_LAYER = "lm_head.weight"


def expected_shapes(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    """List every tensor that a model with this configuration must have."""
    c = config
    shapes: dict[str, tuple[int, ...]] = {
        EMBEDDING: (c.vocab_size, c.hidden_size),
        "norm.weight": (c.hidden_size,),
    }
    if not c.tie_embeddings:
        shapes[OUTPUT_LAYER] = (c.vocab_size, c.hidden_size)

    query_dim = c.num_heads * c.head_dim
    kv_dim = c.num_kv_heads * c.head_dim
    attention = {
        "q_proj.weight": (2 * query_dim, c.hidden_size),  # queries and output gate together
        "k_proj.weight": (kv_dim, c.hidden_size),
        "v_proj.weight": (kv_dim, c.hidden_size),
        "o_proj.weight": (c.hidden_size, query_dim),
        "q_norm.weight": (c.head_dim,),
        "k_norm.weight": (c.head_dim,),
    }

    value_heads = c.linear_num_value_heads
    value_dim = value_heads * c.linear_value_head_dim
    qkv_dim = 2 * c.linear_num_key_heads * c.linear_key_head_dim + value_dim
    deltanet = {
        "in_proj_qkv.weight": (qkv_dim, c.hidden_size),
        "in_proj_z.weight": (value_dim, c.hidden_size),
        "in_proj_a.weight": (value_heads, c.hidden_size),
        "in_proj_b.weight": (value_heads, c.hidden_size),
        "conv1d.weight": (qkv_dim, 1, c.linear_conv_width),
        "A_log": (value_heads,),
        "dt_bias": (value_heads,),
        "norm.weight": (c.linear_value_head_dim,),
        "out_proj.weight": (c.hidden_size, value_dim),
    }

    for i, layer_type in enumerate(c.layer_types):
        layer = f"layers.{i}."
        shapes[layer + "input_layernorm.weight"] = (c.hidden_size,)
        shapes[layer + "post_attention_layernorm.weight"] = (c.hidden_size,)
        shapes[layer + "mlp.gate_proj.weight"] = (c.intermediate_size, c.hidden_size)
        shapes[layer + "mlp.up_proj.weight"] = (c.intermediate_size, c.hidden_size)
        shapes[layer + "mlp.down_proj.weight"] = (c.hidden_size, c.intermediate_size)
        is_attention = layer_type == FULL_ATTENTION
        prefix = layer + ("self_attn." if is_attention else "linear_attn.")
        for name, shape in (attention if is_attention else deltanet).items():
            shapes[prefix + name] = shape
    return shapes


class Checkpoint:
    """The weight files of one model.

    Opening a checkpoint compares all names and shapes with the configuration, but reads no
    weights. `tensor` then reads one at a time, so a model larger than the free memory can be
    processed piece by piece.
    """

    def __init__(self, model_dir: Path, config: ModelConfig) -> None:
        self.config = config
        index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        # Our name -> (file, name in the file)
        self._locations: dict[str, tuple[Path, str]] = {}
        for full_name, file_name in index["weight_map"].items():
            if not full_name.startswith(_SKIPPED_PREFIXES):
                self._locations[full_name.removeprefix(_TEXT_PREFIX)] = (
                    model_dir / file_name,
                    full_name,
                )
        self._check()

    def names(self) -> list[str]:
        """Names of the stored tensors. A tied output layer is not stored, so not listed."""
        return list(self._locations)

    def tensor(self, name: str, device: str | torch.device = "cpu") -> torch.Tensor:
        """Read one tensor, in the precision in which it is stored."""
        if name == OUTPUT_LAYER and self.config.tie_embeddings:
            name = EMBEDDING
        path, full_name = self._locations[name]
        with safe_open(path, framework="pt") as file:
            # Always copy. The tensor from get_tensor points into the file, and Windows reserves
            # memory for the whole file as long as it exists. Keeping many would use up all memory.
            return file.get_tensor(full_name).to(device, copy=True)

    def _check(self) -> None:
        expected = expected_shapes(self.config)
        if missing := expected.keys() - self._locations.keys():
            raise ValueError(f"tensors missing from the model files: {sorted(missing)[:5]}")
        if extra := self._locations.keys() - expected.keys():
            raise ValueError(f"unexpected tensors in the model files: {sorted(extra)[:5]}")

        names_by_file: dict[Path, list[str]] = {}
        for name, (path, _) in self._locations.items():
            names_by_file.setdefault(path, []).append(name)
        for path, names in names_by_file.items():
            with safe_open(path, framework="pt") as file:
                for name in names:
                    shape = tuple(file.get_slice(self._locations[name][1]).get_shape())
                    if shape != expected[name]:
                        raise ValueError(f"{name} has shape {shape}, expected {expected[name]}")
