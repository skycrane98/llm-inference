"""Reads the sizes and settings of a Qwen3.5-family model from its config.json."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LINEAR_ATTENTION = "linear_attention"  # Gated DeltaNet
FULL_ATTENTION = "full_attention"


@dataclass(frozen=True)
class ModelConfig:
    """Everything the engine needs to know about a model's shape."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int  # width inside the MLP
    layer_types: tuple[str, ...]  # one entry per layer: LINEAR_ATTENTION or FULL_ATTENTION
    rms_norm_eps: float
    max_position: int  # longest context the model was trained for
    tie_embeddings: bool  # True: the output layer reuses the embedding table

    # Full attention
    num_heads: int
    num_kv_heads: int  # each key/value head serves num_heads / num_kv_heads query heads
    head_dim: int
    rope_theta: float
    rope_dim: int  # only this many dimensions of each head are rotated

    # Gated DeltaNet
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_width: int

    @property
    def num_layers(self) -> int:
        return len(self.layer_types)


def load_config(model_dir: Path) -> ModelConfig:
    path = model_dir / "config.json"
    return parse_config(json.loads(path.read_text(encoding="utf-8")))


def parse_config(raw: dict[str, Any]) -> ModelConfig:
    """Convert the contents of config.json.

    Raises ValueError for a setting this engine does not implement. Ignoring it could produce a
    model that writes fluent text but is subtly wrong.
    """
    # The published models also contain a vision part. We only use the text part.
    text = raw.get("text_config", raw)
    rope = text["rope_parameters"]

    _require(text, "model_type", {"qwen3_5_text"})
    _require(text, "hidden_act", {"silu"})
    _require(text, "attention_bias", {False, None})
    _require(text, "attn_output_gate", {True, None})
    # Activation of the DeltaNet output gate. "swish" is another name for SiLU.
    _require(text, "output_gate_type", {"silu", "swish", None})
    _require(rope, "rope_type", {"default"})

    layer_types = tuple(text["layer_types"])
    if len(layer_types) != text["num_hidden_layers"]:
        raise ValueError("layer_types must have one entry per layer")
    if unknown := set(layer_types) - {LINEAR_ATTENTION, FULL_ATTENTION}:
        raise ValueError(f"unsupported layer types: {sorted(unknown)}")
    if text["num_attention_heads"] % text["num_key_value_heads"] != 0:
        raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
    if text["linear_num_value_heads"] % text["linear_num_key_heads"] != 0:
        raise ValueError("linear_num_value_heads must be a multiple of linear_num_key_heads")

    return ModelConfig(
        vocab_size=text["vocab_size"],
        hidden_size=text["hidden_size"],
        intermediate_size=text["intermediate_size"],
        layer_types=layer_types,
        rms_norm_eps=text["rms_norm_eps"],
        max_position=text["max_position_embeddings"],
        tie_embeddings=raw.get("tie_word_embeddings", text.get("tie_word_embeddings", False)),
        num_heads=text["num_attention_heads"],
        num_kv_heads=text["num_key_value_heads"],
        head_dim=text["head_dim"],
        rope_theta=float(rope["rope_theta"]),
        rope_dim=int(text["head_dim"] * rope["partial_rotary_factor"]),
        linear_num_key_heads=text["linear_num_key_heads"],
        linear_num_value_heads=text["linear_num_value_heads"],
        linear_key_head_dim=text["linear_key_head_dim"],
        linear_value_head_dim=text["linear_value_head_dim"],
        linear_conv_width=text["linear_conv_kernel_dim"],
    )


def _require(settings: dict[str, Any], name: str, supported: set[Any]) -> None:
    if settings.get(name) not in supported:
        raise ValueError(f"unsupported {name}: {settings.get(name)!r}")
