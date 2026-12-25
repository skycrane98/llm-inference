"""Shared by the INT4 tests and measure_int4.py: which files are compared, and how."""

import json
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import torch
from hugging_face_int4 import HuggingFaceInt4, text_config
from test_deltanet import run as run_deltanet
from test_layers import attend, relative_error

from llm_inference.model.config import FULL_ATTENTION, load_config
from llm_inference.quant.checkpoint import Int4Checkpoint
from llm_inference.reference.deltanet import DeltaNetState
from llm_inference.reference.layers import KVCache, rope_tables
from llm_inference.reference.model import DecoderLayer, Model

# Largest accepted relative errors. docs/steps/06-int4-weights.md explains how they were chosen.
LIMITS = {
    "Norm": 0.00005,
    "MLP": 0.00005,
    "DeltaNet": 0.00005,
    "DeltaNet memory": 0.00005,
    "DeltaNet conv inputs": 0.00005,
    "Attention": 0.0015,  # higher because of the FP16 KV cache
}
SCORES_LIMIT = 0.0012  # all scores of a text together, after all layers

# Our folder, and the GGUF file that it was converted from.
MODELS = {
    "0.8B": ("Qwen3.5-0.8B-INT4", "Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-all-INT4.gguf"),
    "27B": ("Qwen3.8-27B-INT4", "Qwen3.8-27B-GGUF/Qwen3.8-27B-all-INT4.gguf"),
}


def open_pair(models_dir: Path, name: str, device: str) -> tuple[Int4Checkpoint, HuggingFaceInt4]:
    folder, gguf = (models_dir / part for part in MODELS[name])
    settings = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    checkpoint = Int4Checkpoint(folder, load_config(folder))
    return checkpoint, HuggingFaceInt4(gguf, text_config(settings), device)


def compare_layers(
    checkpoint: Int4Checkpoint,
    reference: HuggingFaceInt4,
    tokens: list[int],
    one_by_one: int = 0,
    kv_dtype: torch.dtype = torch.float16,
    change: Callable[[], AbstractContextManager] = nullcontext,
) -> tuple[dict[str, list[float]], torch.Tensor]:
    """Give each of our layers the input of Hugging Face's layer.

    Returns the errors of all layers for each kind of part, and Hugging Face's final scores. The
    last `one_by_one` tokens go through attention and DeltaNet one at a time. `change` can replace
    parts of our code while our layers run.
    """
    config, device = checkpoint.config, reference.device
    prompt = len(tokens) - one_by_one
    errors: dict[str, list[float]] = {}

    def add(kind: str, ours: torch.Tensor, theirs: torch.Tensor) -> None:
        errors.setdefault(kind, []).append(relative_error(ours, theirs))

    def on_layer(index: int, parts, cache) -> None:
        layer = DecoderLayer(config, checkpoint, index, device)
        for name, part in (
            ("input_layernorm", layer.input_norm),
            ("post_attention_layernorm", layer.mlp_norm),
            ("mlp", layer.mlp),
        ):
            x, theirs = parts[name]
            add("MLP" if name == "mlp" else "Norm", part(x), theirs)
        if config.layer_types[index] == FULL_ATTENTION:
            x, theirs = parts["self_attn"]
            cos, sin = rope_tables(config, torch.arange(len(x), device=device), x.dtype)
            kv = KVCache(config, len(x), kv_dtype, device)
            add("Attention", attend(layer.mixer, x, cos, sin, kv, prompt), theirs)
        else:
            x, theirs = parts["linear_attn"]
            state = DeltaNetState(config, x.dtype, device)
            add("DeltaNet", run_deltanet(layer.mixer, x, state, prompt), theirs)
            memory = cache.layers[index].recurrent_states[0][0]
            conv_inputs = cache.layers[index].conv_states[0][0][:, 1:].T
            add("DeltaNet memory", state.memory, memory)
            add("DeltaNet conv inputs", state.conv_inputs, conv_inputs)

    def on_layer_changed(*args) -> None:
        with change():
            on_layer(*args)

    return errors, reference.run(tokens, on_layer_changed)


def our_scores(model: Model, tokens: list[int]) -> torch.Tensor:
    return model.output(model(tokens, 0, model.new_state(len(tokens))))
