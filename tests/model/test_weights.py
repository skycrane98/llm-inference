"""Tests for the weight loader, using tiny made-up model files. No downloads needed."""

import dataclasses
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from llm_inference.model.config import FULL_ATTENTION, LINEAR_ATTENTION, ModelConfig
from llm_inference.model.weights import Checkpoint, expected_shapes

TINY = ModelConfig(
    vocab_size=11,
    hidden_size=6,
    intermediate_size=10,
    layer_types=(LINEAR_ATTENTION, FULL_ATTENTION),
    rms_norm_eps=1e-6,
    max_position=32,
    tie_embeddings=False,
    num_heads=4,
    num_kv_heads=2,
    head_dim=8,
    rope_theta=1e4,
    rope_dim=4,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=3,
    linear_value_head_dim=5,
    linear_conv_width=4,
)
TIED = dataclasses.replace(TINY, tie_embeddings=True)


def make_tensors(config: ModelConfig) -> dict[str, torch.Tensor]:
    """Random tensors, named as in the published files."""
    tensors = {
        name if name == "lm_head.weight" else f"model.language_model.{name}": torch.rand(shape)
        for name, shape in expected_shapes(config).items()
    }
    tensors["model.visual.blocks.0.weight"] = torch.rand(2)
    tensors["mtp.norm.weight"] = torch.rand(2)
    return tensors


def write(folder: Path, tensors: dict[str, torch.Tensor]) -> Path:
    """Spread the tensors over two files, as large models do."""
    names = sorted(tensors)
    files = {"a.safetensors": names[::2], "b.safetensors": names[1::2]}
    for file, part in files.items():
        save_file({name: tensors[name] for name in part}, folder / file)
    index = {"weight_map": {name: file for file, part in files.items() for name in part}}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    return folder


def test_reads_tensors_from_several_files(tmp_path):
    tensors = make_tensors(TINY)
    checkpoint = Checkpoint(write(tmp_path, tensors), TINY)
    for name in (
        "embed_tokens.weight",
        "layers.0.linear_attn.A_log",
        "layers.1.mlp.up_proj.weight",
    ):
        assert torch.equal(checkpoint.tensor(name), tensors[f"model.language_model.{name}"])
    assert torch.equal(checkpoint.tensor("lm_head.weight"), tensors["lm_head.weight"])


def test_a_tensor_does_not_point_into_its_file(tmp_path):
    # Such a tensor would reserve memory for the whole file, and loading a whole model would crash.
    # Windows refuses to shorten a file that is still in use, so emptying the files detects it.
    tensors = make_tensors(TINY)
    checkpoint = Checkpoint(write(tmp_path, tensors), TINY)
    tensor = checkpoint.tensor("embed_tokens.weight")
    for path in tmp_path.glob("*.safetensors"):
        with path.open("r+b") as file:
            file.truncate(0)
    assert torch.equal(tensor, tensors["model.language_model.embed_tokens.weight"])


def test_vision_and_mtp_tensors_are_skipped(tmp_path):
    checkpoint = Checkpoint(write(tmp_path, make_tensors(TINY)), TINY)
    assert set(checkpoint.names()) == set(expected_shapes(TINY))


def test_tied_output_layer_is_the_embedding_table(tmp_path):
    checkpoint = Checkpoint(write(tmp_path, make_tensors(TIED)), TIED)
    assert "lm_head.weight" not in checkpoint.names()
    embedding = checkpoint.tensor("embed_tokens.weight")
    assert torch.equal(checkpoint.tensor("lm_head.weight"), embedding)


def test_missing_and_unexpected_tensors_are_errors(tmp_path):
    with pytest.raises(ValueError, match=r"missing.*lm_head"):
        Checkpoint(write(tmp_path, make_tensors(TIED)), TINY)
    with pytest.raises(ValueError, match=r"unexpected.*lm_head"):
        Checkpoint(write(tmp_path, make_tensors(TINY)), TIED)


def test_wrong_shape_is_an_error(tmp_path):
    tensors = make_tensors(TINY)
    tensors["model.language_model.norm.weight"] = torch.rand(7)
    with pytest.raises(ValueError, match=r"norm.weight has shape \(7,\), expected \(6,\)"):
        Checkpoint(write(tmp_path, tensors), TINY)
