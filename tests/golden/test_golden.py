"""Tests saving, loading and comparing the reference outputs.

To see the measured errors of the 27B:

    uv run pytest tests/golden -s
"""

import gc
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))

from test_int4_model import small_files  # noqa: F401  a made-up model with 4 layers

from llm_inference.model.config import load_config
from llm_inference.quant.checkpoint import open_checkpoint
from llm_inference.quant.convert import convert
from llm_inference.reference import golden
from llm_inference.reference.model import Model

PROMPT = [i * 7 % 50 for i in range(12)]

# --- A small made-up model. No downloads needed. ---


@pytest.fixture
def small(small_files, tmp_path):  # noqa: F811
    gguf, original = small_files
    folder = tmp_path / "converted"
    convert(gguf, original, folder)
    return folder, Model(open_checkpoint(folder, load_config(folder)), "cpu")


@pytest.fixture
def saved(small, tmp_path):
    folder, model = small
    outputs = golden.calculate(model, PROMPT, 5)
    target, summary = tmp_path / "golden" / "small.safetensors", tmp_path / "small.json"
    golden.save(outputs, folder, target, summary, "a CPU")
    return outputs, target, summary


def test_every_result_is_there(small):
    _, model = small
    outputs = golden.calculate(model, PROMPT, 5)
    c = model.config
    expected = {"prompt_scores": (12, c.vocab_size), "last_scores": (c.vocab_size,)}
    for i in range(3):
        expected[f"layers.{i}.memory"] = (6, 32, 32)
        expected[f"layers.{i}.conv_inputs"] = (3, 2 * 2 * 32 + 6 * 32)
    expected |= {"layers.3.keys": (2, 12, 16), "layers.3.values": (2, 12, 16)}
    expected |= {f"layers.{i}.output": (12, c.hidden_size) for i in range(4)}
    assert {name: tuple(t.shape) for name, t in outputs.tensors.items()} == expected


def test_results_belong_together(small):
    """Continue by hand from the saved numbers, and end at the saved numbers."""
    _, model = small
    outputs = golden.calculate(model, PROMPT, 5)
    last_layer = outputs.tensors["layers.3.output"]
    assert torch.equal(model.output(model.norm(last_layer)), outputs.tensors["prompt_scores"])

    # One token at a time instead of the prompt at once: another way to the same scores.
    state = model.new_state(17)
    for position, token in enumerate(PROMPT + outputs.generated):
        scores = model.output(model([token], position, state))[0]
    error = golden.worst_errors({"s": scores}, {"s": outputs.tensors["last_scores"]})
    assert error["s"] < 0.0012

    best, second = outputs.tensors["prompt_scores"][-1].topk(2).values.tolist()
    assert outputs.leads[0] == best - second
    assert outputs.generated[0] == outputs.tensors["prompt_scores"][-1].argmax()


def test_recording_leaves_the_model_as_it_was(small):
    _, model = small
    layers = list(model.layers)
    golden.calculate(model, PROMPT, 1)
    assert model.layers == layers


def test_loading_gives_the_same_numbers(small, saved):
    folder, _ = small
    outputs, target, summary = saved
    loaded, info = golden.load(target, summary)
    assert (loaded.prompt, loaded.generated) == (outputs.prompt, outputs.generated)
    assert info.weights_sha256 == golden.weights_sha256(folder)
    assert set(golden.worst_errors(loaded.tensors, outputs.tensors).values()) == {0.0}


def test_files_are_not_replaced(small, saved):
    folder, _ = small
    outputs, target, summary = saved
    with pytest.raises(FileExistsError):
        golden.save(outputs, folder, target, summary, "a CPU")


def test_a_changed_file_is_an_error(saved):
    _, target, summary = saved
    data = bytearray(target.read_bytes())
    data[-1] ^= 1
    target.write_bytes(data)
    with pytest.raises(ValueError, match="checksum"):
        golden.load(target, summary)


def test_changed_weights_have_another_checksum(small):
    folder, _ = small
    before = golden.weights_sha256(folder)
    path = sorted(folder.glob("*.safetensors"))[0]
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    assert golden.weights_sha256(folder) != before


def test_errors_are_reported_for_the_worst_layer():
    saved = {"layers.0.output": torch.tensor([3.0, 4.0]), "layers.1.output": torch.ones(4)}
    ours = {"layers.0.output": torch.tensor([3.0, 4.5]), "layers.1.output": torch.ones(4)}
    assert golden.worst_errors(ours, saved) == {"output": pytest.approx(0.1)}
    for broken in saved:  # the first layer too: a later good one must not hide it
        with_nan = ours | {broken: torch.full_like(saved[broken], torch.nan)}
        assert golden.worst_errors(with_nan, saved) == {"output": torch.inf}
    with pytest.raises(ValueError, match="different results"):
        golden.worst_errors({}, saved)


# --- The 27B ---


@pytest.mark.gpu
@pytest.mark.model
def test_the_27b_still_calculates_the_saved_outputs(models_dir):
    target, summary = golden.outputs_path(models_dir), golden.summary_path()
    if not target.exists():
        pytest.skip(f"{target} not found, see docs/steps/07-start-speed.md")
    saved, info = golden.load(target, summary)
    folder = models_dir / info.model
    model = Model(open_checkpoint(folder, load_config(folder)), "cuda")
    # 8 tokens instead of 32 keep this short. "last_scores" belongs to all 32, so leave it out.
    ours = golden.calculate(model, saved.prompt, 8)
    del model, ours.tensors["last_scores"], saved.tensors["last_scores"]
    gc.collect()
    torch.cuda.empty_cache()  # the CUDA tests need the memory
    assert ours.generated == saved.generated[:8]
    for kind, error in golden.worst_errors(ours.tensors, saved.tensors).items():
        print(f"\n27B, {kind}: worst error {error:.7f}, limit {golden.LIMIT}")
        assert error <= golden.LIMIT


def test_the_summary_in_git_is_complete():
    info = golden.Summary(**json.loads(golden.summary_path().read_text(encoding="utf-8")))
    assert len(info.prompt) == golden.PROMPT_TOKENS
    assert len(info.generated) == len(info.leads) == golden.GENERATED_TOKENS
    assert all(lead >= 0 for lead in info.leads)
    assert len(info.weights_sha256) == len(info.outputs_sha256) == 64
