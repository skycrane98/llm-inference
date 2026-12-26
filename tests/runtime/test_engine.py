"""Compares the complete CUDA engine with the PyTorch model, and tests its interface.

To see the measured errors:

    uv run pytest tests/runtime/test_engine.py -s
"""

import _thread
import ctypes
import dataclasses
import gc
import json
import math
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))

from test_int4_model import SMALL, write_gguf

from llm_inference.api import FakeEngine, SamplingParams, StopReason
from llm_inference.model.config import FULL_ATTENTION, load_config
from llm_inference.model.weights import EMBEDDING, expected_shapes
from llm_inference.quant.checkpoint import open_checkpoint
from llm_inference.quant.convert import convert
from llm_inference.quant.int4 import Int4Matrix
from llm_inference.reference import golden
from llm_inference.reference.model import Model, choose_token, token_probabilities

pytestmark = pytest.mark.gpu

VOCABULARY = SMALL["text_config"]["vocab_size"]
PROMPT = [i * 7 % VOCABULARY for i in range(12)]
GREEDY = SamplingParams(ignore_stop_tokens=True)
RANDOM = SamplingParams(temperature=1.5, top_k=40, top_p=0.95, seed=3, ignore_stop_tokens=True)
# Largest accepted relative error of the scores. Rounding differences stay below it (at most 0.003
# in docs/steps/07-start-speed.md). It may be raised if a change explains a larger error.
SCORE_LIMIT = 0.005
# For prompts whose matrix inputs are rounded to INT8, with the saved prompt of 64 tokens. The error
# comes from the rounding and not from the kernels: see
# test_rounded_prompts_equal_pytorch_with_the_same_rounding. In longer texts, it is above this limit
# at some places, without making the predictions worse: see docs/steps/19-prefill-batched.md.
ROUNDED_SCORE_LIMIT = 0.03


KERNEL_VARIANTS = [
    "simple",
    "int4-split",
    "int4-wide",
    "rms-norm",
    "merged-matrices",
    "fused-deltanet",
    "fused-attention",
    "graph",
    "gpu-sampling",
    "batched-prompt-fp32",
    "batched-prompt",
    "tiled-attention",
    "chunked-deltanet",
]


# The versions that round the inputs of a prompt's matrices to INT8.
ROUNDED_VARIANTS = ["batched-prompt", "tiled-attention", "chunked-deltanet"]


@pytest.fixture
def without_rounding(monkeypatch) -> list[str]:
    """The newest kernels for prompts in FP32. Rounding would hide small mistakes in them."""
    from llm_inference import cuda

    names = []
    for variant in ("tiled-attention", "chunked-deltanet"):
        exact = dataclasses.replace(cuda.KERNEL_VARIANTS[variant], round_prompt_inputs=False)
        names.append(f"{variant}-fp32")
        monkeypatch.setitem(cuda.KERNEL_VARIANTS, names[-1], exact)
    return names


def calculate(engine, prompt: list[int], count: int) -> golden.Outputs:
    """The same results as `golden.calculate`, but from the CUDA engine."""
    engine.reset()
    outputs, scores = [], []
    for token in prompt:
        engine.prefill([token])
        outputs.append(engine.layer_outputs())
        scores.append(engine.logits())
    tensors = {"prompt_scores": torch.from_numpy(np.stack(scores))}
    layers = torch.from_numpy(np.stack(outputs, axis=1)).contiguous()  # [layers, tokens, size]
    for index, kind in enumerate(load_config(engine._model_dir).layer_types):
        tensors[f"layers.{index}.output"] = layers[index]
        first, second = map(torch.from_numpy, engine.layer_state(index))
        if kind == FULL_ATTENTION:
            tensors[f"layers.{index}.keys"] = first[:, : len(prompt)]
            tensors[f"layers.{index}.values"] = second[:, : len(prompt)]
        else:
            tensors[f"layers.{index}.memory"] = first
            tensors[f"layers.{index}.conv_inputs"] = second
    generated = generate(engine, count)
    tensors["last_scores"] = torch.from_numpy(engine.logits())
    return golden.Outputs(list(prompt), generated, [], tensors)


def generate(engine, max_tokens: int, sampling: SamplingParams = GREEDY) -> list[int]:
    tokens: list[int] = []
    engine.decode(max_tokens, sampling, lambda token: tokens.append(token) or True)
    return tokens


def relative_error(ours: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(ours - expected) / np.linalg.norm(expected))


def check_scores(ours: golden.Outputs, expected: golden.Outputs, what: str) -> None:
    """Only the scores count. If they are wrong, the message also shows the layers and the state."""
    errors = golden.worst_errors(ours.tensors, expected.tensors)
    same = ours.generated == expected.generated
    # After another token, the last scores belong to another text and cannot be compared.
    error = max(errors["prompt_scores"], errors["last_scores"] if same else 0)
    print(f"\n{what}: error of the scores {error:.7f}, limit {SCORE_LIMIT}", end="")
    print(f"\n{what}: generated tokens {'the same' if same else 'DIFFERENT'}", end="")
    assert error <= SCORE_LIMIT, errors


# --- A small made-up model: 3 DeltaNet layers and 1 attention layer, random weights ---


@pytest.fixture(scope="module")
def small_model(tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("small")
    original = folder / "original"
    original.mkdir()
    (original / "config.json").write_text(json.dumps(SMALL), encoding="utf-8")
    write_gguf(folder / "small.gguf")
    converted = folder / "converted"
    convert(folder / "small.gguf", original, converted)
    words = {str(i): i for i in range(VOCABULARY)}
    Tokenizer(WordLevel(words, unk_token="0")).save(str(converted / "tokenizer.json"))
    (converted / "chat_template.jinja").write_text("", encoding="utf-8")
    (converted / "generation_config.json").write_text('{"eos_token_id": 0}', encoding="utf-8")
    return converted


@pytest.fixture(params=["graph", KERNEL_VARIANTS[-1]])  # "graph" chooses tokens on the CPU
def engine(small_model, request):
    from llm_inference.cuda import CudaEngine  # not at the top: CPU-only runs have no CUDA code

    engine = CudaEngine(request.param)
    engine.load(small_model, max_context=20)
    return engine


def pytorch_model(folder: Path) -> Model:
    checkpoint = open_checkpoint(folder, load_config(folder))
    read = checkpoint.tensor

    def as_uploaded(name, device="cpu"):
        # The engine stores norms and other small weights in BF16. The 27B's fit exactly, but these
        # are random FP32 numbers, so PyTorch must get the rounded ones too.
        weight = read(name, device)
        return weight if isinstance(weight, Int4Matrix) else weight.bfloat16().float()

    checkpoint.tensor = as_uploaded
    return Model(checkpoint, "cpu")


@pytest.mark.parametrize("variant", KERNEL_VARIANTS)
def test_small_model_equals_pytorch(small_model, variant):
    from llm_inference import cuda

    assert list(cuda.KERNEL_VARIANTS) == KERNEL_VARIANTS  # a new one must be added here too
    engine = cuda.CudaEngine(variant)
    engine.load(small_model, max_context=20)
    # 12 + 8 tokens fill the context completely.
    expected = golden.calculate(pytorch_model(small_model), PROMPT, 8)
    ours = calculate(engine, PROMPT, 8)  # adds one token at a time
    check_scores(ours, expected, f"small model, {variant}")
    assert ours.generated == expected.generated
    if variant == "batched-prompt-fp32":  # the others round, and have a test of their own
        engine.reset()
        engine.prefill(PROMPT)
        error = relative_error(engine.logits(), expected.tensors["prompt_scores"][-1].numpy())
        print(f"\nprompt at once: error of the scores {error:.7f}, limit {SCORE_LIMIT}", end="")
        assert error <= SCORE_LIMIT
        assert generate(engine, 8) == expected.generated


@pytest.mark.parametrize(
    "variant",
    [
        "graph",
        "gpu-sampling",
        "batched-prompt-fp32",
        "tiled-attention-fp32",
        "chunked-deltanet-fp32",
    ],
)
@pytest.mark.parametrize("tokens", [12, 1100])  # 1100: more than fit into one batch
def test_a_prompt_at_once_equals_one_token_at_a_time(
    small_model, without_rounding, variant, tokens
):
    from llm_inference.cuda import CudaEngine

    prompt = [i * i % VOCABULARY for i in range(tokens)]
    engine = CudaEngine(variant)
    engine.load(small_model, max_context=1200)
    for token in prompt:
        engine.prefill([token])
    expected, reply = engine.logits(), generate(engine, 8)
    # Also in parts, so that batches start in the middle of the context.
    # Fewer than 10 tokens are processed one at a time.
    for ends in ([tokens], [1, tokens - 10, tokens], [tokens // 2 + 5, tokens]):
        engine.reset()
        for start, end in zip([0, *ends], ends, strict=False):
            engine.prefill(prompt[start:end])
        assert engine.snapshot().position == tokens
        if variant.endswith("fp32"):
            assert relative_error(engine.logits(), expected) <= SCORE_LIMIT
        else:  # exactly the same kernels
            assert np.array_equal(engine.logits(), expected)
        assert generate(engine, 8) == reply


# Not "chunked-deltanet": its chunks begin at other tokens then, and the last digits differ.
@pytest.mark.parametrize("variant", ["batched-prompt", "tiled-attention"])
def test_rounded_prompts_do_not_depend_on_the_batches(small_model, variant):
    """Batches of other sizes, and at other positions, calculate the same for each token."""
    from llm_inference.cuda import CudaEngine

    prompt = [i * i % VOCABULARY for i in range(1100)]
    engine = CudaEngine(variant)
    engine.load(small_model, max_context=1200)
    results = []
    for ends in ([1100], [130, 1100], [10, 21, 400, 1090, 1100]):
        engine.reset()
        for start, end in zip([0, *ends], ends, strict=False):
            engine.prefill(prompt[start:end])
        results.append((engine.logits(), generate(engine, 8)))
    for scores, reply in results[1:]:
        assert np.array_equal(scores, results[0][0])
        assert reply == results[0][1]


@pytest.mark.parametrize("variant", ROUNDED_VARIANTS)
def test_rounded_prompts_equal_pytorch_with_the_same_rounding(small_model, monkeypatch, variant):
    """The matrix inputs are rounded to INT8 in PyTorch, too.

    In a model this small, one input that is rounded up instead of down can change the scores by
    more than 0.02. It happens by chance, where a number is almost exactly between two steps. A
    mistake in the engine would change the scores of every prompt, so it is enough if a third of
    them agree completely. (9 of 21 did when this was written.)
    """
    from llm_inference.cuda import CudaEngine

    model, multiply = pytorch_model(small_model), Int4Matrix.multiply

    def rounded_multiply(matrix, x):
        if matrix is not model.output.weight:  # its input is not rounded
            groups = x.float().unflatten(-1, (-1, 32))
            scale = groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-30) / 127
            x = ((groups / scale).round() * scale).flatten(-2)
        return multiply(matrix, x)

    monkeypatch.setattr(Int4Matrix, "multiply", rounded_multiply)
    engine = CudaEngine(variant)
    engine.load(small_model, max_context=20)
    errors = []
    for seed in range(21):
        prompt = torch.randint(VOCABULARY, (10,), generator=torch.Generator().manual_seed(seed))
        hidden = model(prompt.tolist(), 0, model.new_state(10))
        engine.reset()
        engine.prefill(prompt.tolist())
        errors.append(relative_error(engine.logits(), model.output(hidden[-1:])[0].numpy()))
    print("\nerrors with the same rounding:", *(f"{e:.6f}" for e in sorted(errors)), end="")
    assert sorted(errors)[6] <= 0.00005


@pytest.mark.parametrize("sampling", [GREEDY, RANDOM], ids=["greedy", "random"])
def test_two_short_decodes_equal_one_long_decode(engine, sampling):
    engine.prefill(PROMPT)
    long = generate(engine, 8, sampling)
    engine.reset()
    engine.prefill(PROMPT)
    assert generate(engine, 4, sampling) + generate(engine, 4, sampling) == long
    assert engine.snapshot().position == len(PROMPT) + 8


def test_reset_forgets_everything(engine):
    engine.prefill(PROMPT)
    first = engine.logits()
    engine.reset()
    assert (engine.stats().prompt_tokens, engine.snapshot().position) == (0, 0)
    engine.prefill([7, 7, 7])
    engine.reset()
    engine.prefill(PROMPT)
    assert np.array_equal(engine.logits(), first)


def test_a_restored_snapshot_continues_identically(engine):
    engine.prefill(PROMPT)
    snap = engine.snapshot()
    at_snapshot = engine.logits()
    expected = generate(engine, 6, RANDOM), engine.logits()
    for _ in range(2):  # the first continuation must not change the snapshot
        engine.reset()
        engine.prefill([5] * 20)  # overwrites the whole KV cache
        engine.restore(snap)
        assert np.array_equal(engine.logits(), at_snapshot)
        assert generate(engine, 6, RANDOM) == expected[0]
        assert np.array_equal(engine.logits(), expected[1])


def process_memory() -> int:
    """Bytes that only this process uses. Windows only, like the engine."""
    counters = (ctypes.c_size_t * 10)()  # PROCESS_MEMORY_COUNTERS_EX: two DWORDs, then nine sizes
    ctypes.cast(counters, ctypes.POINTER(ctypes.c_uint32))[0] = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    function = kernel32.K32GetProcessMemoryInfo
    function.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)
    assert function(kernel32.GetCurrentProcess(), counters, ctypes.sizeof(counters))
    return counters[9]


def test_a_graph_changes_nothing_in_a_long_reply(small_model):
    """Every token updates the graph. Neither the results nor the free memory may drift away."""
    from llm_inference import _native, cuda

    results = {}
    for variant in ("fused-attention", "graph"):
        engine = cuda.CudaEngine(variant)
        # Over 80 * 16 tokens: then the number of chunks in attention_chunks stops growing.
        engine.load(small_model, max_context=2000)
        engine.prefill(PROMPT)
        tokens = generate(engine, 100)
        before, process = _native.free_gpu_memory(), process_memory()
        tokens += generate(engine, 2000 - len(PROMPT) - 100)
        assert before - _native.free_gpu_memory() < 4 << 20, variant
        assert process_memory() - process < 1 << 20, variant
        results[variant] = tokens, engine.logits()
        # A step back: the graph is ready for another position than the one that comes now.
        engine.reset()
        engine.prefill(PROMPT)
        assert generate(engine, 20) == tokens[:20]
    (left, left_scores), (right, right_scores) = results.values()
    assert left == right
    assert np.array_equal(left_scores, right_scores)


def test_a_graph_needs_the_fused_attention(small_model, monkeypatch):
    from llm_inference import cuda

    wrong = cuda.Variant({}, merge_matrices=True, use_graph=True)
    monkeypatch.setitem(cuda.KERNEL_VARIANTS, "wrong", wrong)
    with pytest.raises(ValueError, match="fuse_attention"):
        cuda.CudaEngine("wrong").load(small_model, max_context=20)


@pytest.mark.parametrize("fused", ["fuse_deltanet", "fuse_attention"])
def test_fused_kernels_need_merged_matrices(small_model, monkeypatch, fused):
    from llm_inference import cuda

    monkeypatch.setitem(cuda.KERNEL_VARIANTS, "wrong", cuda.Variant({}, **{fused: True}))
    with pytest.raises(ValueError, match="merge_matrices"):
        cuda.CudaEngine("wrong").load(small_model, max_context=20)


def test_a_snapshot_fits_into_another_context_size(engine, small_model):
    """The cache is [heads, max context, size], so the rows are at other places then."""
    engine.prefill(PROMPT)
    snap = engine.snapshot()
    expected = generate(engine, 6), engine.logits()
    engine.load(small_model, max_context=33)
    engine.restore(snap)
    assert (generate(engine, 6), engine.logits().tolist()) == (expected[0], expected[1].tolist())
    engine.load(small_model, max_context=4)
    with pytest.raises(ValueError, match="does not fit"):
        engine.restore(snap)


def test_an_empty_snapshot(engine):
    snap = engine.snapshot()
    engine.prefill(PROMPT)
    expected = engine.logits()
    engine.restore(snap)
    with pytest.raises(RuntimeError, match="prefill"):
        engine.logits()
    engine.prefill(PROMPT)
    assert np.array_equal(engine.logits(), expected)


def test_stop_token_ends_the_reply_and_is_not_added(engine, monkeypatch):
    engine.prefill(PROMPT)
    snap = engine.snapshot()
    tokens = generate(engine, 6, RANDOM)
    end = next(i for i in range(1, 6) if tokens[i] not in tokens[:i])
    monkeypatch.setattr(engine, "_stop_tokens", frozenset([tokens[end]]))
    engine.restore(snap)
    seen: list[int] = []
    sampling = dataclasses.replace(RANDOM, ignore_stop_tokens=False)
    reason = engine.decode(6, sampling, lambda token: seen.append(token) or True)
    assert (reason, seen) == (StopReason.STOP_TOKEN, tokens[:end])
    assert engine.snapshot().position == len(PROMPT) + end


def test_other_reasons_to_stop(engine):
    engine.prefill(PROMPT)
    assert engine.decode(2, GREEDY, lambda token: True) is StopReason.MAX_TOKENS
    assert engine.decode(5, GREEDY, lambda token: False) is StopReason.CALLBACK
    assert engine.snapshot().position == len(PROMPT) + 3  # the reported token was added
    assert engine.decode(99, GREEDY, lambda token: True) is StopReason.CONTEXT_FULL
    assert engine.snapshot().position == 20
    stats = engine.stats()
    assert (stats.prompt_tokens, stats.generated_tokens) == (len(PROMPT), 8)
    assert min(stats.prefill_seconds, stats.decode_seconds) > 0


def test_an_error_in_the_callback_reaches_the_caller(engine):
    def fail(token: int) -> bool:
        raise KeyError("from the callback")

    engine.prefill(PROMPT)
    with pytest.raises(KeyError, match="from the callback"):
        engine.decode(5, GREEDY, fail)
    # The token was added before the callback got it, and the engine can continue.
    assert engine.stats().generated_tokens == 1
    assert len(generate(engine, 2)) == 2


def test_ctrl_c_interrupts_a_long_prompt(engine, small_model):
    engine.load(small_model, max_context=100_000)
    timer = threading.Timer(0.3, _thread.interrupt_main)  # the same as pressing Ctrl+C
    timer.start()
    with pytest.raises(KeyboardInterrupt):
        engine.prefill([1] * 100_000)
    done = engine.snapshot().position
    assert 0 < done < 100_000
    assert engine.stats().prompt_tokens == done
    with pytest.raises(RuntimeError, match="prefill"):  # there are no scores for this position
        engine.logits()


@pytest.mark.parametrize("bad", [[], [1] * 21, [VOCABULARY], [-1]])
def test_a_bad_prompt_changes_nothing(engine, bad):
    engine.prefill([1, 2])
    before = engine.logits()
    with pytest.raises(ValueError):
        engine.prefill(bad)
    assert engine.snapshot().position == 2
    assert np.array_equal(engine.logits(), before)


def test_wrong_use_is_an_error(engine, small_model):
    from llm_inference.cuda import CudaEngine

    with pytest.raises(RuntimeError, match="prefill"):
        generate(engine, 0)
    with pytest.raises(RuntimeError, match="load"):
        CudaEngine().prefill([1])
    with pytest.raises(ValueError, match="max_context"):
        engine.load(small_model, max_context=0)
    fake = FakeEngine()
    fake.load(small_model, max_context=4)
    with pytest.raises(TypeError, match="different backend"):
        engine.restore(fake.snapshot())
    with pytest.raises(ValueError, match="no variant magic: use simple"):
        CudaEngine(kernel_variant="magic")


# --- Choosing a token ---


@pytest.mark.parametrize(
    "sampling",
    [
        SamplingParams(),
        SamplingParams(temperature=1),
        SamplingParams(temperature=0.3),
        SamplingParams(temperature=1.5, top_k=5),
        SamplingParams(temperature=1, top_k=1),
        SamplingParams(temperature=1, top_p=0.5),
        SamplingParams(temperature=0.8, top_k=20, top_p=0.9),
    ],
    ids=str,
)
@pytest.mark.parametrize("function", ["choose_token", "choose_token_on_gpu"])
def test_sampling_equals_the_reference(sampling, function):
    from llm_inference import _native

    choose = getattr(_native, function)
    params = _native.SamplingParams(sampling.temperature, sampling.top_k, sampling.top_p, 0, False)
    scores = torch.randn(1000, generator=torch.Generator().manual_seed(0)) * 3
    scores[[10, 20]] = scores.max() + 1  # two equal ones, to show how ties are handled
    for random in np.linspace(0, 1, 500, endpoint=False):
        ours = choose(scores.numpy(), params, random)
        if sampling.temperature == 0:
            assert ours == choose_token(scores, sampling, 0)
            continue
        ends = token_probabilities(scores, sampling).double().cumsum(dim=-1)
        expected = int(torch.searchsorted(ends, random * ends[-1].item(), right=True))
        assert ours == expected, random


@pytest.mark.parametrize("n", [1, 511, 512, 513, 248_320])
@pytest.mark.parametrize("values", ["different", "many equal ones", "all the same"])
def test_sampling_on_the_gpu_equals_the_cpu(n, values):
    from llm_inference import _native

    scores = torch.randn(n, generator=torch.Generator().manual_seed(0)) * 4
    if values != "different":
        scores = scores.round() * (values == "many equal ones")
    for temperature, top_k, top_p in (
        (0, 0, 1),
        (1, 0, 1),
        (0.7, 20, 0.95),
        (0.7, 0, 0.95),
        (2, 700, 1),
        (1, 0, 0),
    ):
        params = _native.SamplingParams(temperature, top_k, top_p, 0, False)
        for random in (0, 0.123, 0.5, 0.77, 1 - 2**-53):
            ours = _native.choose_token_on_gpu(scores.numpy(), params, random)
            expected = _native.choose_token(scores.numpy(), params, random)
            assert ours == expected, (temperature, top_k, top_p, random)


def test_every_position_gets_its_own_random_number(engine):
    from llm_inference import _native

    params = _native.SamplingParams(RANDOM.temperature, RANDOM.top_k, RANDOM.top_p, 0, True)
    engine.prefill(PROMPT)
    for position in range(len(PROMPT), 20):
        random = _native.random_number(RANDOM.seed, position)
        expected = _native.choose_token(engine.logits(), params, random)
        assert generate(engine, 1, RANDOM) == [expected]


def test_random_numbers_are_spread_evenly():
    from llm_inference import _native

    for seeds, positions in (([7], range(20_000)), (range(20_000), [7])):
        numbers = np.array([_native.random_number(s, p) for s in seeds for p in positions])
        assert numbers.min() >= 0 and numbers.max() < 1
        # 2,000 per tenth are expected. By chance, 200 more or less is as good as impossible.
        assert np.abs(np.histogram(numbers, 10, (0, 1))[0] - 2000).max() < 200
        # Neighbours must not be similar. The correlation of 20,000 real random pairs is below 0.03.
        assert abs(np.corrcoef(numbers[:-1], numbers[1:])[0, 1]) < 0.03


# --- The real 27B ---


@pytest.mark.model
def test_the_27b_calculates_the_saved_scores(models_dir):
    from llm_inference.cuda import CudaEngine

    target, summary = golden.outputs_path(models_dir), golden.summary_path()
    if not target.exists():
        pytest.skip(f"{target} not found, see docs/steps/07-start-speed.md")
    saved, info = golden.load(target, summary)
    gc.collect()
    torch.cuda.empty_cache()  # PyTorch keeps memory from earlier tests reserved
    engine = CudaEngine()
    # More room than needed, as in real use: the rows of the cache are then not neighbours.
    engine.load(models_dir / info.model, max_context=1000)
    ours = calculate(engine, saved.prompt, len(saved.generated))
    stats = engine.stats()
    print(f"\n27B: {stats.decode_seconds / stats.generated_tokens * 1000:.1f} ms per token", end="")
    check_scores(ours, saved, "27B")

    # Counted here from the shapes alone: weights, memory twice, and the cache for 128 + 1 to 256.
    config = load_config(models_dir / info.model)
    bytes_per_token = 48 * 2 * (48 * 128 * 128 * 4) + 16 * 2 * 4 * 256 * 2 * (128 + 257 / 2)
    for name, shape in expected_shapes(config).items():
        if name != EMBEDDING:
            bytes_per_token += math.prod(shape) * (0.5625 if len(shape) == 2 else 2)
    assert engine.bytes_per_token(128, 256) == pytest.approx(bytes_per_token, rel=1e-4)
    # The cache is only 0.1% of that, so check it alone: 65,536 bytes for each token in it.
    assert engine.bytes_per_token(129, 256) - engine.bytes_per_token(128, 256) == 65_536
    assert engine.bytes_per_token(128, 258) - engine.bytes_per_token(128, 256) == 65_536


@pytest.mark.model
def test_the_27b_with_a_prompt_in_batches(models_dir, without_rounding):
    from llm_inference.cuda import CudaEngine

    target, summary = golden.outputs_path(models_dir), golden.summary_path()
    if not target.exists():
        pytest.skip(f"{target} not found, see docs/steps/07-start-speed.md")
    saved, info = golden.load(target, summary)
    long_prompt = (saved.prompt * 18)[:1100]  # more than two batches
    long_scores = None
    limits = dict.fromkeys(["batched-prompt-fp32", *without_rounding], SCORE_LIMIT)
    limits |= dict.fromkeys(ROUNDED_VARIANTS, ROUNDED_SCORE_LIMIT)
    for variant, limit in limits.items():
        gc.collect()
        torch.cuda.empty_cache()
        engine = CudaEngine(variant)
        engine.load(models_dir / info.model, max_context=1200)
        engine.prefill(saved.prompt)
        expected = saved.tensors["prompt_scores"][-1].numpy()
        error = relative_error(engine.logits(), expected)
        print(f"\n27B, {variant}, saved prompt: error {error:.7f}, limit {limit}", end="")
        assert error <= limit
        assert generate(engine, len(saved.generated)) == saved.generated

        if long_scores is None:
            engine.reset()
            for token in long_prompt:
                engine.prefill([token])
            long_scores = engine.logits()
        engine.reset()
        engine.prefill(long_prompt)
        error = relative_error(engine.logits(), long_scores)
        print(f"\n27B, {variant}, 1,100 tokens: error {error:.7f}", end="")
        assert engine.logits().argmax() == long_scores.argmax()
        if variant not in ROUNDED_VARIANTS:  # rounding has no limit here: see the guide of step 19
            assert error <= limit
        del engine
