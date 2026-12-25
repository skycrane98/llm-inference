"""Compares our INT4 model with Hugging Face's, from the same GGUF file.

To see the measured errors:

    uv run pytest tests/reference/test_int4_model.py -s
"""

import gc
import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from comparison import read_texts
from hugging_face_int4 import GgufWeights, HuggingFaceInt4, text_config
from int4_comparison import LIMITS, MODELS, SCORES_LIMIT, compare_layers, open_pair, our_scores
from test_layers import relative_error

from llm_inference.model.config import parse_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.model.weights import EMBEDDING, OUTPUT_LAYER, expected_shapes
from llm_inference.quant.checkpoint import Int4Checkpoint
from llm_inference.quant.convert import convert, our_name
from llm_inference.quant.int4 import Int4Matrix
from llm_inference.reference.model import Model

# --- Conversion, with a small made-up file. No downloads needed. ---
#
# As in the 27B, 3 value heads share a key head. In the 0.8B every value head has its own, so that
# model cannot show a mistake in the order of the value heads.

SMALL = {
    "tie_word_embeddings": False,
    "text_config": {
        "model_type": "qwen3_5_text",
        "hidden_act": "silu",
        "vocab_size": 50,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 6,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4,
    },
}
LAYER_TENSORS = {
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}
MIXERS = {
    "linear_attention": {
        "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight": "linear_attn.in_proj_z.weight",
        "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
        "ssm_beta.weight": "linear_attn.in_proj_b.weight",
        "ssm_conv1d.weight": "linear_attn.conv1d.weight",
        "ssm_a": "linear_attn.A_log",
        "ssm_dt.bias": "linear_attn.dt_bias",
        "ssm_norm.weight": "linear_attn.norm.weight",
        "ssm_out.weight": "linear_attn.out_proj.weight",
    },
    "full_attention": {
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
    },
}


def gguf_names() -> dict[str, str]:
    """Every tensor of the small model: the name in the GGUF file, and ours."""
    names = {
        "token_embd.weight": EMBEDDING,
        "output_norm.weight": "norm.weight",
        "output.weight": OUTPUT_LAYER,
    }
    for index, layer_type in enumerate(SMALL["text_config"]["layer_types"]):
        for theirs, ours in (LAYER_TENSORS | MIXERS[layer_type]).items():
            names[f"blk.{index}.{theirs}"] = f"layers.{index}.{ours}"
    return names


def write_gguf(path: Path) -> None:
    """Fill every tensor with random numbers, and add a layer for speculative decoding."""
    generator = np.random.default_rng(0)
    shapes = expected_shapes(parse_config(SMALL))
    tensors = {theirs: shapes[ours] for theirs, ours in gguf_names().items()}
    tensors["blk.4.attn_norm.weight"] = (64,)
    table, data = b"", b""
    for name, shape in tensors.items():
        count = int(np.prod(shape))
        if len(shape) == 2:
            blocks = generator.integers(0, 256, (count // 32, 18), dtype=np.uint8)
            scales = generator.normal(0, 0.02, size=count // 32).astype(np.float16)
            blocks[:, :2] = scales.view(np.uint8).reshape(-1, 2)
            content, kind = blocks.tobytes(), 2
        else:
            values = generator.uniform(0.1, 2, count).astype(np.float32)
            content, kind = (-values if name.endswith("ssm_a") else values).tobytes(), 0
        shape = [size for i, size in enumerate(shape) if not (len(shape) == 3 and i == 1)]
        table += struct.pack("<Q", len(name)) + name.encode()
        table += struct.pack(f"<I{len(shape)}Q", len(shape), *reversed(shape))
        table += struct.pack("<IQ", kind, len(data))
        data += content.ljust(-(-len(content) // 32) * 32, b"\0")

    def text(value: str) -> bytes:
        return struct.pack("<Q", len(value)) + value.encode()

    settings = text("general.architecture") + struct.pack("<I", 8) + text("qwen35")
    settings += text("some.list") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("b")
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2) + settings + table
    path.write_bytes(header.ljust(-(-len(header) // 32) * 32, b"\0") + data)


def assert_same_weights(checkpoint: Int4Checkpoint, reference: GgufWeights, device: str) -> None:
    """Every number must be exactly the same."""
    names = expected_shapes(checkpoint.config)
    assert {f"model.{name}" if name != OUTPUT_LAYER else name for name in names} == set(
        reference.names()
    ) - ({OUTPUT_LAYER} if checkpoint.config.tie_embeddings else set())
    for name, shape in names.items():
        # A_log is the only number that is calculated, with a logarithm. The converter does that on
        # the CPU, and the GPU can give another last bit. So compare small tensors on the CPU.
        place = device if len(shape) == 2 else "cpu"
        ours = checkpoint.tensor(name, place)
        theirs = reference.tensor(name if name == OUTPUT_LAYER else f"model.{name}", place)
        if isinstance(ours, Int4Matrix):
            assert ours.shape == theirs.shape, name
            rows = 8192  # the 27B's largest matrices do not fit twice
            assert all(
                torch.equal(ours[i : i + rows], theirs[i : i + rows])
                for i in range(0, len(theirs), rows)
            ), name
        else:
            assert torch.equal(ours, theirs), name


@pytest.fixture
def small_files(tmp_path) -> tuple[Path, Path]:
    write_gguf(tmp_path / "small.gguf")
    original = tmp_path / "original"
    original.mkdir()
    (original / "config.json").write_text(json.dumps(SMALL), encoding="utf-8")
    return tmp_path / "small.gguf", original


def test_conversion_equals_hugging_face(small_files, tmp_path):
    gguf, original = small_files
    convert(gguf, original, tmp_path / "converted")
    checkpoint = Int4Checkpoint(tmp_path / "converted", parse_config(SMALL))
    assert_same_weights(checkpoint, GgufWeights(gguf, text_config(SMALL)), "cpu")


def test_small_model_equals_hugging_face(small_files, tmp_path):
    gguf, original = small_files
    convert(gguf, original, tmp_path / "converted")
    checkpoint = Int4Checkpoint(tmp_path / "converted", parse_config(SMALL))
    reference = HuggingFaceInt4(gguf, text_config(SMALL), "cpu")
    tokens = [i * 7 % 50 for i in range(24)]
    errors, expected = compare_layers(checkpoint, reference, tokens, one_by_one=8)
    for kind, limit in LIMITS.items():
        assert max(errors[kind]) <= limit, kind

    model = Model(checkpoint, "cpu")
    assert relative_error(our_scores(model, tokens), expected) <= SCORES_LIMIT
    # In two parts, as in a conversation.
    state = model.new_state(len(tokens))
    parts = [model(tokens[:10], 0, state), model(tokens[10:], 10, state)]
    assert relative_error(model.output(torch.cat(parts)), expected) <= SCORES_LIMIT


def test_conversion_does_not_overwrite(small_files, tmp_path):
    gguf, original = small_files
    with pytest.raises(FileExistsError):
        convert(gguf, original, original)


def test_a_file_that_does_not_fit_is_not_converted(small_files, tmp_path, monkeypatch):
    gguf, original = small_files
    names = gguf_names()
    del names["blk.1.ffn_up.weight"]
    monkeypatch.setitem(globals(), "gguf_names", lambda: names)
    write_gguf(gguf)
    with pytest.raises(ValueError, match=r"layers\.1\.mlp\.up_proj\.weight: None"):
        convert(gguf, original, tmp_path / "converted")
    assert not (tmp_path / "converted").exists()


def test_layer_for_speculative_decoding_is_skipped():
    assert our_name("blk.4.attn_norm.weight", parse_config(SMALL)) is None


def test_a_missing_tensor_is_an_error(small_files, tmp_path):
    gguf, original = small_files
    convert(gguf, original, tmp_path / "converted")
    index = tmp_path / "converted" / "model.safetensors.index.json"
    content = json.loads(index.read_text(encoding="utf-8"))
    (tmp_path / "converted" / content["weight_map"].pop("norm.weight")).unlink()
    index.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match=r"norm\.weight"):
        Int4Checkpoint(tmp_path / "converted", parse_config(SMALL))


# --- The real models ---


@pytest.fixture(
    scope="module",
    params=[pytest.param(name, marks=[pytest.mark.model, pytest.mark.gpu]) for name in MODELS],
)
def pair(request, models_dir):
    if missing := [part for part in MODELS[request.param] if not (models_dir / part).exists()]:
        pytest.skip(f"{missing} not found, see docs/steps/06-int4-weights.md")
    checkpoint, reference = open_pair(models_dir, request.param, "cuda")
    folder = models_dir / MODELS[request.param][0]
    yield request.param, checkpoint, reference, read_texts(ChatTokenizer(folder))
    # PyTorch keeps freed memory reserved. After the 27B, nothing would be left for the CUDA tests.
    gc.collect()
    torch.cuda.empty_cache()


def test_weights_of_the_real_model(pair):
    _, checkpoint, reference, _ = pair
    assert_same_weights(checkpoint, reference.weights, "cuda")


def test_layers_and_scores_of_the_real_model(pair):
    """Every layer on the inputs of Hugging Face's layer, then the scores of the whole model."""
    name, checkpoint, reference, texts = pair
    # The 27B needs its memory for one text at a time, and a text takes much longer.
    chosen = ["all"] if name == "27B" else list(texts)
    expected = {}
    for text in chosen:
        errors, scores = compare_layers(checkpoint, reference, texts[text], one_by_one=8)
        expected[text] = scores.cpu()
        del scores
        for kind, limit in LIMITS.items():
            print(f"\n{name}, {text}, {kind}: worst error {max(errors[kind]):.7f}, limit {limit}")
            assert max(errors[kind]) <= limit
        assert len(errors["Norm"]) == 2 * len(errors["MLP"]) == 2 * checkpoint.config.num_layers
        assert len(errors["Attention"]) + len(errors["DeltaNet"]) == checkpoint.config.num_layers
    torch.cuda.empty_cache()
    model = Model(checkpoint, "cuda")
    for text in chosen:
        ours = our_scores(model, texts[text]).cpu()
        error = relative_error(ours, expected[text])
        print(f"\n{name}, {text}, final scores: error {error:.7f}, limit {SCORES_LIMIT}")
        assert error <= SCORES_LIMIT
