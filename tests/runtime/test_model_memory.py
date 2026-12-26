"""Tests for the memory plan, uploading weights, and the state of the model."""

import re
from copy import deepcopy

import numpy as np
import pytest
from conftest import QWEN_27B

from llm_inference.model.config import ModelConfig, load_config, parse_config
from llm_inference.model.weights import EMBEDDING, OUTPUT_LAYER, expected_shapes
from llm_inference.quant.checkpoint import Int4Checkpoint
from llm_inference.quant.int4 import Int4Matrix

pytestmark = pytest.mark.gpu

MIB = 1 << 20


@pytest.fixture
def native():
    # Imported here, not at the top: CPU-only runs collect this file without a compiled module.
    from llm_inference import _native

    return _native


@pytest.fixture
def runtime():
    from llm_inference import runtime

    return runtime


def small_config(**changes) -> ModelConfig:
    """The structure of the 27B with 8 layers and small matrices."""
    raw = deepcopy(QWEN_27B)
    raw["text_config"] |= {
        "vocab_size": 1000,
        "hidden_size": 96,
        "intermediate_size": 160,
        "num_hidden_layers": 8,
        "layer_types": raw["text_config"]["layer_types"][:8],
        "head_dim": 32,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
    }
    return parse_config(raw | changes)


def create(runtime, native, config, weight_format, max_context=100):
    specs = runtime.weight_specs(config, weight_format)
    memory = native.ModelMemory(
        runtime.model_shape(config), specs, max_context, runtime.SCRATCH_BYTES
    )
    return memory, specs


def random_bits(rng, spec, native) -> list[np.ndarray]:
    """Every bit pattern, including NaN and infinity: uploading must not interpret the numbers."""
    if spec.format == native.WeightFormat.BF16:
        return [rng.integers(0, 1 << 16, spec.shape, dtype=np.uint16)]
    rows, columns = spec.shape
    codes = rng.integers(0, 256, (rows, columns // 2), dtype=np.uint8)
    scales = rng.integers(0, 1 << 16, (rows, columns // 32), dtype=np.uint16).view(np.float16)
    return [codes, scales]


def assert_same_bits(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected, strict=True):
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("weight_format", ["BF16", "INT4"])
def test_weights_read_back_identical(runtime, native, weight_format):
    memory, specs = create(
        runtime, native, small_config(), getattr(native.WeightFormat, weight_format)
    )
    assert memory.missing_weights() == [spec.name for spec in specs]
    rng = np.random.default_rng(seed=0)
    uploaded = {spec.name: random_bits(rng, spec, native) for spec in specs}
    for name, arrays in uploaded.items():
        memory.upload(name, *arrays)
    # Only now, after all uploads: otherwise weights that overlap would not be noticed.
    for name, arrays in uploaded.items():
        assert_same_bits(memory.read_back(name), arrays)
    assert memory.missing_weights() == []


def test_embedding_stays_in_cpu_memory_unless_it_is_the_output_layer(runtime, native):
    for tied in (False, True):
        specs = {
            spec.name: spec
            for spec in runtime.weight_specs(
                small_config(tie_word_embeddings=tied), native.WeightFormat.INT4
            )
        }
        assert specs[EMBEDDING].on_gpu == tied
        assert (OUTPUT_LAYER in specs) == (not tied)
        assert all(spec.on_gpu for name, spec in specs.items() if name != EMBEDDING)


def test_wrong_arrays_are_rejected(runtime, native):
    memory, _ = create(runtime, native, small_config(), native.WeightFormat.INT4)
    matrix = "layers.0.mlp.up_proj.weight"  # [160, 96]
    codes, scales = np.zeros((160, 48), np.uint8), np.zeros((160, 3), np.float16)
    with pytest.raises(ValueError, match=re.escape("cannot copy uint8 [160, 47]")):
        memory.upload(matrix, codes[:, :47].copy(), scales)
    with pytest.raises(TypeError, match="expected an array of float16"):
        memory.upload(matrix, codes, scales.astype(np.float32))
    with pytest.raises(ValueError, match="expected 2 array"):
        memory.upload(matrix, codes)
    with pytest.raises(ValueError, match="no weight"):
        memory.upload("layers.99.mlp.up_proj.weight", codes, scales)
    assert matrix in memory.missing_weights()


def test_int4_needs_groups_of_32(runtime, native):
    spec = native.WeightSpec("w", (4, 40), native.WeightFormat.INT4)
    with pytest.raises(ValueError, match="multiple of 32"):
        native.plan_memory(native.ModelShape(), [spec], 1, 0)


def test_state_of_each_layer_is_separate_and_can_be_cleared(runtime, native):
    config = small_config()
    memory, _ = create(runtime, native, config, native.WeightFormat.BF16, max_context=7)
    rng = np.random.default_rng(seed=0)
    written = []
    for layer, kind in enumerate(config.layer_types):
        if kind == "full_attention":
            shapes = [((4, 7, 32), np.float16), ((4, 7, 32), np.float16)]
        else:  # 2 * 16 * 8 + 48 * 8 = 640 channels
            shapes = [((48, 8, 8), np.float32), ((3, 640), np.float32)]
            assert not any(array.any() for array in memory.read_state(layer))  # starts empty
        arrays = [(rng.random(shape) * 1000).astype(dtype) for shape, dtype in shapes]
        memory.write_state(layer, *arrays)
        written.append(arrays)
    for layer, arrays in enumerate(written):
        assert_same_bits(memory.read_state(layer), arrays)

    memory.reset_state()
    for layer, kind in enumerate(config.layer_types):
        if kind == "linear_attention":
            assert not any(array.any() for array in memory.read_state(layer))
    with pytest.raises(ValueError, match="no layer 8"):
        memory.read_state(8)


def test_plan_of_the_27b(runtime, native):
    config = parse_config(QWEN_27B)
    specs = runtime.weight_specs(config, native.WeightFormat.INT4)
    plan = native.plan_memory(runtime.model_shape(config), specs, 32768, runtime.SCRATCH_BYTES)
    # 16 layers x (keys + values) x 4 heads x 256 numbers x 2 bytes = 64 KiB for each token
    assert plan.kv_cache == 32768 * 64 * 1024
    # 48 layers x 48 heads x 128 x 128 numbers x 4 bytes
    assert plan.recurrent_state == 150_994_944
    # 48 layers x 3 tokens x 10240 channels x 4 bytes
    assert plan.conv_state == 5_898_240
    # One row of the embedding table is 5120 numbers x 4.5 bits
    assert plan.cpu_weights == 248320 * 2880
    assert plan.gpu_weights / 1e9 == pytest.approx(14.4, abs=0.05)  # the size used for all ceilings


def test_too_much_context_fails_early_and_shows_the_budget(runtime, native):
    config = parse_config(QWEN_27B)
    free = native.free_gpu_memory()
    with pytest.raises(RuntimeError) as error:
        create(runtime, native, config, native.WeightFormat.INT4, max_context=1_000_000)
    message = str(error.value)
    assert "1000000 tokens of context do not fit" in message
    assert "KV cache" in message
    assert native.free_gpu_memory() == free  # nothing was allocated


def test_recommended_context_is_the_longest_that_fits(runtime, native):
    config = parse_config(QWEN_27B)
    # A fixed size, not the real free memory: PyTorch keeps memory from earlier tests reserved, and
    # then the 27B may not fit at all.
    free = 23 << 30

    def plan(max_context: int):
        specs = runtime.weight_specs(config, native.WeightFormat.INT4)
        return native.plan_memory(
            runtime.model_shape(config), specs, max_context, runtime.SCRATCH_BYTES
        )

    table = native.describe_plan(plan(1_000_000), free)
    longest = int(re.search(r"memory allows: (\d+) tokens", table).group(1))
    assert longest > 100_000
    native.require_fit(plan(longest), free)
    with pytest.raises(RuntimeError, match="do not fit"):
        native.require_fit(plan(longest + 1), free)


def test_loading_and_unloading_does_not_leak(runtime, native):
    """Uses the free memory of the whole GPU, so nothing else may use the GPU meanwhile."""
    config = small_config()

    def load_and_unload():
        memory, specs = create(
            runtime, native, config, native.WeightFormat.BF16, max_context=100_000
        )
        memory.upload(specs[0].name, np.zeros(specs[0].shape, np.uint16))
        return memory.plan.gpu_total

    load_and_unload()  # the first one also sets up CUDA itself
    before = native.free_gpu_memory()
    for _ in range(50):
        size = load_and_unload()
        with pytest.raises(RuntimeError):  # a load that fails must not leak either
            create(runtime, native, config, native.WeightFormat.BF16, max_context=10**9)
    # 50 leaks of this size would be impossible to miss.
    assert size > 100 * MIB
    assert native.free_gpu_memory() == before


@pytest.mark.model
def test_the_27b_reads_back_identical(runtime, models_dir):
    folder = models_dir / "Qwen3.8-27B-INT4"
    if not folder.exists():
        pytest.skip(f"{folder} not found, see docs/steps/06-int4-weights.md")
    memory = runtime.load_int4(folder, max_context=4096)
    config = load_config(folder)
    checkpoint = Int4Checkpoint(folder, config)
    for name in expected_shapes(config):
        weight, arrays = checkpoint.tensor(name), memory.read_back(name)
        if isinstance(weight, Int4Matrix):
            assert_same_bits(arrays, [weight.codes.numpy(), weight.scales.numpy()])
        else:
            loaded = runtime.from_bf16_bits(arrays[0]).float()
            # The converter calculates A_log with a logarithm, which rounds. The model only uses
            # exp(A_log), which a difference of 0.000001 changes by one part in a million.
            tolerance = 1e-6 if name.endswith("A_log") else 0
            assert (loaded - weight).abs().max() <= tolerance, name
