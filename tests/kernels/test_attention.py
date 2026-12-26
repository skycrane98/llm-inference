"""Compares the attention kernels with PyTorch on the CPU.

To see the measured errors and the GPU times:

    uv run pytest tests/kernels/test_attention.py -s
"""

from collections import defaultdict
from pathlib import Path

import pytest
import torch
from conftest import QWEN_27B
from kernel_testing import check_kernel, relative_error, run_kernel
from safetensors import safe_open

from llm_inference.model.config import ModelConfig, load_config, parse_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.model.weights import EMBEDDING
from llm_inference.quant.checkpoint import Int4Checkpoint
from llm_inference.quant.int4 import Int4Matrix
from llm_inference.reference import golden
from llm_inference.reference.deltanet import DeltaNetState
from llm_inference.reference.layers import GatedAttention, KVCache, apply_rope, rope_tables
from llm_inference.reference.model import DecoderLayer

pytestmark = pytest.mark.gpu

# docs/steps/06-int4-weights.md explains both limits.
LIMIT = 0.00005
ATTENTION_LIMIT = 0.0015  # higher because of the FP16 KV cache

CONFIG = parse_config(QWEN_27B)
# [query heads, key/value heads, head size]. The first is the 27B. The others have a number of
# elements around the block size of 256, where an off-by-one error would show.
HEADS = [(24, 4, 256), (1, 1, 256), (3, 1, 85), (2, 2, 128), (1, 1, 257)]


def random(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def rope_frequencies(config: ModelConfig) -> torch.Tensor:
    """The same formula, in the same precision, as in `rope_tables`."""
    steps = torch.arange(0, config.rope_dim, 2, dtype=torch.float32)
    return 1.0 / (config.rope_theta ** (steps / config.rope_dim))


# --- Each kernel alone, with random numbers ---


@pytest.mark.parametrize(("heads", "_", "size"), HEADS)
def test_split_query_gate(heads, _, size):
    def reference(projected):
        queries, gate = projected.view(heads, 2 * size).chunk(2, dim=-1)
        return {"queries": queries, "gate": gate}

    empty = torch.empty(heads, size)
    check_kernel(
        "split_query_gate",
        "simple",
        inputs={"projected": random(heads * 2 * size)},
        outputs={"queries": empty, "gate": empty},
        reference=reference,
        limits={"queries": 0, "gate": 0},  # nothing is calculated
    )


@pytest.mark.parametrize("position", [0, 1, 300, 32_767, 262_143])
@pytest.mark.parametrize("heads", [1, 4, 24])
def test_rope(heads, position):
    def reference(x, frequencies, position):
        cos, sin = rope_tables(CONFIG, torch.tensor([position]), torch.float32)
        return {"out": apply_rope(x[:, None], cos, sin)[:, 0]}

    x = random(heads, CONFIG.head_dim)
    check_kernel(
        "rope",
        "simple",
        inputs={"x": x, "frequencies": rope_frequencies(CONFIG)},
        outputs={"out": torch.empty_like(x)},
        reference=reference,
        limits={"out": LIMIT},
        numbers={"position": position},
    )


@pytest.mark.parametrize("position", [0, 3, 6])
@pytest.mark.parametrize(("_", "heads", "size"), HEADS)
def test_kv_append(_, heads, size, position):
    def reference(x, cache, position):
        cache[:, position] = x.half()
        return {"cache": cache}

    # The rest of the cache is not empty, so that writing to a wrong place shows. The very large
    # and very small numbers become infinite and 0 in FP16.
    x = random(heads, size) * torch.logspace(-9, 3, size)
    check_kernel(
        "kv_append",
        "simple",
        inputs={"x": x, "cache": random(heads, 7, size, seed=1).half()},
        outputs={},
        reference=reference,
        limits={"cache": 0},
        numbers={"position": position},
    )


def test_a_full_context_is_an_error():
    # Four tokens fit into this cache, at the positions 0 to 3.
    tensors = {"x": random(2, 8), "cache": torch.zeros(2, 4, 8).half()}
    run_kernel("kv_append", "simple", tensors, {"position": 3})
    with pytest.raises(ValueError, match="context is full, it has room for 4 tokens"):
        run_kernel("kv_append", "simple", tensors, {"position": 4})
    assert not tensors["cache"].any()


def partly_filled(heads: int, tokens: int, size: int, seed: int) -> torch.Tensor:
    """A cache with room for 5 more tokens. They are NaN, so reading them spoils the result."""
    cache = torch.full((heads, tokens + 5, size), torch.nan, dtype=torch.float16)
    cache[:, :tokens] = random(heads, tokens, size, seed=seed)
    return cache


def shared(cache: torch.Tensor, heads: int, tokens: int) -> torch.Tensor:
    """The used part of the cache in FP32, repeated for every query head."""
    return cache[:, :tokens].float().repeat_interleave(heads // cache.shape[0], dim=0)


def scores_reference(queries, keys, tokens):
    keys = shared(keys, len(queries), tokens)
    return (queries[:, None] @ keys.transpose(1, 2))[:, 0] * queries.shape[1] ** -0.5


def mix_reference(attention, values):
    return (attention[:, None] @ shared(values, *attention.shape))[:, 0]


@pytest.mark.parametrize("tokens", [1, 11, 300])
@pytest.mark.parametrize(("heads", "kv_heads", "size"), HEADS)
def test_attention_scores(heads, kv_heads, size, tokens):
    check_kernel(
        "attention_scores",
        "simple",
        inputs={"queries": random(heads, size), "keys": partly_filled(kv_heads, tokens, size, 1)},
        outputs={"scores": torch.empty(heads, tokens)},
        reference=lambda queries, keys: {"scores": scores_reference(queries, keys, tokens)},
        limits={"scores": LIMIT},
    )


@pytest.mark.parametrize("tokens", [1, 255, 256, 257, 5000])
@pytest.mark.parametrize("heads", [1, 24, 257])
def test_softmax(heads, tokens):
    # Up to several hundred: exp() of that does not fit into FP32.
    scores = random(heads, tokens) * torch.logspace(-1, 2, heads)[:, None]
    check_kernel(
        "softmax",
        "simple",
        inputs={"scores": scores},
        outputs={"out": torch.empty_like(scores)},
        reference=lambda scores: {"out": scores.softmax(dim=-1)},
        limits={"out": LIMIT},
    )


@pytest.mark.parametrize("tokens", [1, 11, 300])
@pytest.mark.parametrize(("heads", "kv_heads", "size"), HEADS)
def test_attention_mix(heads, kv_heads, size, tokens):
    check_kernel(
        "attention_mix",
        "simple",
        inputs={
            "attention": random(heads, tokens).softmax(dim=-1),
            "values": partly_filled(kv_heads, tokens, size, 1),
        },
        outputs={"out": torch.empty(heads, size)},
        reference=lambda attention, values: {"out": mix_reference(attention, values)},
        limits={"out": LIMIT},
    )


@pytest.mark.parametrize("n", [1, 255, 256, 257, 6144])
def test_output_gate(n):
    # From -100 to 100: exp() of the largest one does not fit into FP32.
    check_kernel(
        "output_gate",
        "simple",
        inputs={"x": random(n), "gate": torch.linspace(-100, 100, n)},
        outputs={"out": torch.empty(n)},
        reference=lambda x, gate: {"out": x * gate.sigmoid()},
        limits={"out": LIMIT},
    )


@pytest.mark.parametrize(
    ("kernel", "sizes", "message"),
    [
        ("split_query_gate", {"projected": (15,), "queries": (2, 4), "gate": (2, 4)}, "a query"),
        ("split_query_gate", {"projected": (16,), "queries": (2, 4), "gate": (4, 2)}, "shape"),
        ("rope", {"x": (2, 8), "frequencies": (5,), "out": (2, 8)}, "frequencies"),
        ("rope", {"x": (2, 8), "frequencies": (4,), "out": (2, 7)}, "shape of x"),
        ("kv_append", {"x": (2, 7), "cache": (2, 4, 8)}, "of the cache"),
        ("attention_scores", {"queries": (3, 8), "keys": (2, 4, 8), "scores": (3, 4)}, "serve"),
        ("attention_scores", {"queries": (4, 8), "keys": (2, 4, 8), "scores": (4, 5)}, "more tok"),
        ("attention_scores", {"queries": (4, 7), "keys": (2, 4, 8), "scores": (4, 4)}, "head size"),
        ("softmax", {"scores": (2, 8), "out": (2, 7)}, "shape of scores"),
        ("attention_mix", {"attention": (4, 5), "values": (2, 4, 8), "out": (4, 8)}, "more tokens"),
        ("attention_mix", {"attention": (2, 4), "values": (2, 4, 8), "out": (4, 8)}, "tokens]"),
        ("output_gate", {"x": (8,), "gate": (7,), "out": (8,)}, "same size"),
    ],
)
def test_arrays_that_do_not_fit_are_an_error(kernel, sizes, message):
    half = {"cache", "keys", "values"}
    tensors = {
        name: torch.zeros(size, dtype=torch.float16 if name in half else torch.float32)
        for name, size in sizes.items()
    }
    numbers = {"position": 0} if kernel in ("rope", "kv_append") else None
    with pytest.raises(ValueError, match=message):
        run_kernel(kernel, "simple", tensors, numbers)


@pytest.mark.parametrize("tokens", [128, 4096, 32_768])
def test_long_context(tokens):
    """The three kernels that visit every earlier token, with the sizes of the 27B."""
    heads, size = CONFIG.num_heads, CONFIG.head_dim
    cache = random(CONFIG.num_kv_heads, tokens, size).half()
    queries = random(heads, size, seed=1)
    scores = scores_reference(queries, cache, tokens)
    attention = scores.softmax(dim=-1)
    print(f"\n{tokens} tokens in the cache")
    for kernel, inputs, output, expected in (
        ("attention_scores", {"queries": queries, "keys": cache}, "scores", scores),
        ("softmax", {"scores": scores}, "out", attention),
        (
            "attention_mix",
            {"attention": attention, "values": cache},
            "out",
            mix_reference(attention, cache),
        ),
    ):
        empty = {output: torch.full_like(expected, torch.nan)}
        runs = [run_kernel(kernel, "simple", inputs | empty) for _ in range(5)]
        error = relative_error(runs[-1][0][output], expected)
        time = torch.tensor([seconds for _, seconds in runs]).median() * 1e6
        print(f"  {kernel:18}{time:10.1f} us, error {error:.7f}, limit {LIMIT}")
        assert error <= LIMIT, kernel


# --- The three fused kernels ---

PREPARE = {
    "projected": (4 * 64,),
    "keys": (2, 32),
    "values": (2, 32),
    "q_norm": (32,),
    "k_norm": (32,),
    "frequencies": (8,),
    "key_cache": (2, 10, 32),
    "value_cache": (2, 10, 32),
    "queries": (4, 32),
}
CHUNKS = {
    "queries": (4, 32),
    "key_cache": (2, 10, 32),
    "value_cache": (2, 10, 32),
    "out": (3, 4, 34),
}
FINISH = {"chunks": (3, 4, 34), "projected": (4 * 64,), "out": (4, 32)}
CACHES_OF_48 = {"key_cache": (2, 10, 48), "value_cache": (2, 10, 48)}


@pytest.mark.parametrize(
    ("kernel", "wrong", "first_number", "message"),
    [
        ("attention_prepare", CACHES_OF_48, 0, "multiple of 32"),
        ("attention_prepare", {"value_cache": (2, 9, 32)}, 0, "both caches"),
        ("attention_prepare", {"queries": (4, 31)}, 0, "queries must"),
        ("attention_prepare", {"projected": (4 * 32,)}, 0, "a query and a gate"),
        ("attention_prepare", {"keys": (4, 32)}, 0, "keys and values"),
        ("attention_prepare", {"values": (2, 64)}, 0, "keys and values"),
        ("attention_prepare", {"k_norm": (31,)}, 0, "norm"),
        ("attention_prepare", {"frequencies": (17,)}, 0, "frequencies"),
        ("attention_prepare", {}, 10, "outside of the context"),
        ("attention_prepare", {}, -1, "outside of the context"),
        ("attention_chunks", CACHES_OF_48, 5, "multiple of 32"),
        ("attention_chunks", {"value_cache": (1, 10, 32)}, 5, "both caches"),
        ("attention_chunks", {"queries": (3, 32)}, 5, "1 to 8 query heads"),
        ("attention_chunks", {"queries": (18, 32), "out": (3, 18, 34)}, 5, "1 to 8 query heads"),
        ("attention_chunks", {}, 11, "size of the cache"),
        ("attention_chunks", {}, 0, "size of the cache"),
        ("attention_chunks", {}, 2, "at least one token"),
        ("attention_chunks", {"out": (3, 4, 32)}, 5, "out must"),
        ("attention_finish", {"chunks": (3, 4, 320), "out": (4, 318)}, None, "multiple of 32"),
        ("attention_finish", {"chunks": (3, 2, 34)}, None, "chunks must"),
        ("attention_finish", {"projected": (4 * 32,)}, None, "a query and a gate"),
    ],
)
def test_fused_kernels_reject_arrays_that_do_not_fit(kernel, wrong, first_number, message):
    sizes = {"attention_prepare": PREPARE, "attention_chunks": CHUNKS, "attention_finish": FINISH}
    types = {"key_cache": torch.float16, "value_cache": torch.float16}
    types |= {"q_norm": torch.bfloat16, "k_norm": torch.bfloat16}
    tensors = {
        name: torch.zeros(size, dtype=types.get(name, torch.float32))
        for name, size in (sizes[kernel] | wrong).items()
    }
    numbers = {
        "attention_prepare": {"position": first_number, "eps": 1e-6},
        "attention_chunks": {"tokens": first_number},
    }.get(kernel)
    with pytest.raises(ValueError, match=message):
        run_kernel(kernel, "simple", tensors, numbers)


# [query heads, key/value heads, head size]
FUSED_HEADS = [(24, 4, 256), (1, 1, 32), (6, 3, 64), (8, 1, 96), (2, 2, 256)]


@pytest.mark.parametrize("position", [0, 5, 6])
@pytest.mark.parametrize(("heads", "kv_heads", "size"), FUSED_HEADS)
def test_attention_prepare(heads, kv_heads, size, position):
    frequencies = random(size // 4, seed=9).abs()

    def reference(
        projected, keys, values, q_norm, k_norm, frequencies, key_cache, value_cache, position, eps
    ):
        def norm_and_rotate(x, weight):
            x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * (1 + weight.float())
            angles = torch.cat((frequencies, frequencies)) * position
            return apply_rope(x[:, None], angles.cos()[None], angles.sin()[None])[:, 0]

        key_cache[:, int(position)] = norm_and_rotate(keys, k_norm).half()
        value_cache[:, int(position)] = values.half()
        queries = projected.view(heads, 2 * size)[:, :size]
        return {
            "queries": norm_and_rotate(queries, q_norm),
            "key_cache": key_cache,
            "value_cache": value_cache,
        }

    check_kernel(
        "attention_prepare",
        "simple",
        inputs={
            "projected": random(heads * 2 * size),
            "keys": random(kv_heads, size, seed=1),
            "values": random(kv_heads, size, seed=2),
            "q_norm": random(size, seed=3).bfloat16(),
            "k_norm": random(size, seed=4).bfloat16(),
            "frequencies": frequencies,
            "key_cache": random(kv_heads, 7, size, seed=5).half(),
            "value_cache": random(kv_heads, 7, size, seed=6).half(),
        },
        outputs={"queries": torch.empty(heads, size)},
        numbers={"position": position, "eps": 1e-6},
        reference=reference,
        # The caches are FP16. A last digit that is rounded the other way is an error of 0.001.
        limits={"queries": LIMIT, "key_cache": 0.001, "value_cache": 0},
    )


def fused_attention(queries, keys, values, projected, tokens, chunks):
    """attention_chunks, then attention_finish. Returns the result and the time of both."""
    heads, size = queries.shape
    inputs = {"queries": queries, "key_cache": keys, "value_cache": values}
    empty = {"out": torch.full((chunks, heads, size + 2), torch.nan)}
    parts, first = run_kernel("attention_chunks", "simple", inputs | empty, {"tokens": tokens})
    inputs = {"chunks": parts["out"], "projected": projected}
    empty = {"out": torch.full((heads, size), torch.nan)}
    result, second = run_kernel("attention_finish", "simple", inputs | empty)
    return result["out"], first + second


# Large scores: then a few tokens get almost everything, and the largest score changes often.
@pytest.mark.parametrize("size_of_scores", [1, 30])
@pytest.mark.parametrize(
    ("tokens", "chunks"), [(1, 1), (7, 1), (9, 2), (64, 1), (300, 5), (300, 300), (1000, 7)]
)
@pytest.mark.parametrize(("heads", "kv_heads", "size"), FUSED_HEADS)
def test_attention_chunks_and_finish(heads, kv_heads, size, tokens, chunks, size_of_scores):
    queries = random(heads, size) * size_of_scores
    keys = partly_filled(kv_heads, tokens, size, seed=1)
    values = partly_filled(kv_heads, tokens, size, seed=2)
    projected = random(heads * 2 * size, seed=3)
    gate = projected.view(heads, 2, size)[:, 1]
    attention = scores_reference(queries, keys, tokens).softmax(dim=-1)
    expected = mix_reference(attention, values) * gate.sigmoid()
    result, _ = fused_attention(queries, keys, values, projected, tokens, chunks)
    assert relative_error(result, expected) <= LIMIT


@pytest.mark.parametrize("tokens", [128, 4096, 32_768])
def test_fused_attention_with_long_context(tokens):
    heads, size = CONFIG.num_heads, CONFIG.head_dim
    cache = random(CONFIG.num_kv_heads, tokens, size).half()
    queries, projected = random(heads, size, seed=1), random(heads * 2 * size, seed=3)
    attention = scores_reference(queries, cache, tokens).softmax(dim=-1)
    expected = mix_reference(attention, cache) * projected.view(heads, 2, size)[:, 1].sigmoid()
    chunks = min((tokens + 15) // 16, 80)  # as in engine.cpp
    runs = [fused_attention(queries, cache, cache, projected, tokens, chunks) for _ in range(5)]
    error = relative_error(runs[-1][0], expected)
    time = torch.tensor([seconds for _, seconds in runs]).median() * 1e6
    print(f"\n{tokens} tokens: {time:.1f} us, error {error:.7f}, limit {LIMIT}")
    assert error <= LIMIT


# --- The real 27B ---


class AttentionOnTheGpu:
    """One attention layer. Every kernel gets the result of the one before it."""

    def __init__(self, reference: GatedAttention, weights, max_context: int) -> None:
        self.layer, self.config = reference, reference.config
        self.q_norm = weights("q_norm.weight").bfloat16()
        self.k_norm = weights("k_norm.weight").bfloat16()
        self.frequencies = rope_frequencies(self.config)
        size = (self.config.num_kv_heads, max_context, self.config.head_dim)
        self.keys, self.values = torch.zeros(size).half(), torch.zeros(size).half()
        self.times: dict[str, list[float]] = defaultdict(list)

    def run(self, kernel: str, numbers=None, label=None, *, out=None, **inputs):
        tensors = dict(inputs)
        if out is not None:
            tensors["scores" if kernel == "attention_scores" else "out"] = torch.full(
                out, torch.nan
            )
        changed, seconds = run_kernel(kernel, "simple", tensors, numbers)
        self.times[label or kernel].append(seconds)
        return next(iter(changed.values())) if len(changed) == 1 else changed

    def product(self, name: str, matrix: Int4Matrix, x: torch.Tensor) -> torch.Tensor:
        rows = (matrix.shape[0],)
        label = f"int4_matvec {name}"
        return self.run(
            "int4_matvec", None, label, x=x, codes=matrix.codes, scales=matrix.scales, out=rows
        )

    def norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        eps = {"eps": self.config.rms_norm_eps}
        return self.run("rms_norm", eps, x=x, weight=weight, out=x.shape)

    def rope(self, x: torch.Tensor, at: dict[str, float]) -> torch.Tensor:
        return self.run("rope", at, x=x, frequencies=self.frequencies, out=x.shape)

    def __call__(self, x: torch.Tensor, position: int) -> torch.Tensor:
        c, layer, at = self.config, self.layer, {"position": position}
        heads, kv_heads = (c.num_heads, c.head_dim), (c.num_kv_heads, c.head_dim)

        projected = self.product("q_proj", layer.q_proj.weight, x)
        empty = torch.full(heads, torch.nan)
        split = self.run("split_query_gate", projected=projected, queries=empty, gate=empty.clone())
        keys = self.product("k_proj", layer.k_proj.weight, x).view(kv_heads)
        values = self.product("v_proj", layer.v_proj.weight, x).view(kv_heads)

        queries = self.rope(self.norm(split["queries"], self.q_norm), at)
        keys = self.rope(self.norm(keys, self.k_norm), at)
        self.keys = self.run("kv_append", at, x=keys, cache=self.keys)
        self.values = self.run("kv_append", at, x=values, cache=self.values)

        tokens = (c.num_heads, position + 1)
        scores = self.run("attention_scores", queries=queries, keys=self.keys, out=tokens)
        attention = self.run("softmax", scores=scores, out=tokens)
        mixed = self.run("attention_mix", attention=attention, values=self.values, out=heads)
        gated = self.run("output_gate", x=mixed, gate=split["gate"], out=heads)
        return self.product("o_proj", layer.o_proj.weight, gated.flatten())


@pytest.fixture(scope="module")
def checkpoint(models_dir):
    folder = models_dir / golden.MODEL
    if not folder.exists():
        pytest.skip(f"{folder} not found, see docs/steps/06-int4-weights.md")
    return Int4Checkpoint(folder, load_config(folder))


def real_text(checkpoint: Int4Checkpoint, folder: Path, tokens: int) -> torch.Tensor:
    """What layer 3, the first with attention, gets for a real text. Calculated by PyTorch."""
    config = checkpoint.config
    text = (Path(__file__).parents[1] / "reference/texts/prose.txt").read_text(encoding="utf-8")
    text += (Path(__file__).parents[1] / "reference/texts/code.txt").read_text(encoding="utf-8")
    ids = ChatTokenizer(folder).encode(text)[:tokens]
    assert len(ids) == tokens
    x = checkpoint.tensor(EMBEDDING)[torch.tensor(ids)]
    cos, sin = rope_tables(config, torch.arange(tokens), x.dtype)
    for index in range(3):
        layer = DecoderLayer(config, checkpoint, index, "cpu")
        x = layer(x, cos, sin, DeltaNetState(config, x.dtype, "cpu"))
    return x


@pytest.mark.model
@pytest.mark.parametrize(("index", "tokens"), [(3, 300), (31, 64), (63, 64)])
@torch.no_grad()
def test_attention_of_the_27b(checkpoint, models_dir, index, tokens):
    """One token after the other, until the cache is full."""
    if index == 3:
        x = real_text(checkpoint, models_dir / golden.MODEL, tokens)
    else:
        path = golden.outputs_path(models_dir)
        if not path.exists():
            pytest.skip(f"{path} not found, see docs/steps/07-start-speed.md")
        with safe_open(path, framework="pt") as file:
            x = file.get_tensor(f"layers.{index - 1}.output").float()
    config = checkpoint.config
    layer = DecoderLayer(config, checkpoint, index, "cpu")
    x = layer.input_norm(x)

    cos, sin = rope_tables(config, torch.arange(tokens), x.dtype)
    cache = KVCache(config, tokens, torch.float16, "cpu")
    expected = layer.mixer(x, cos, sin, cache)
    expected_keys, expected_values = cache.append(x.new_empty(4, 0, 256), x.new_empty(4, 0, 256))

    def weights(name):
        return checkpoint.tensor(f"layers.{index}.self_attn.{name}")

    ours = AttentionOnTheGpu(layer.mixer, weights, max_context=tokens)
    outputs = [ours(x[position], position) for position in range(tokens)]

    print(f"\n27B, layer {index}, {tokens} tokens")
    for kernel, times in ours.times.items():
        print(f"  {kernel:20}{torch.tensor(times).median() * 1e6:10.1f} us")
    different = (ours.keys != expected_keys).float().mean()
    print(f"  {different:.1%} of the keys in the cache are rounded to another FP16 number")
    worst = max(relative_error(a, b) for a, b in zip(outputs, expected, strict=True))
    for what, error, limit in (
        ("keys in the cache", relative_error(ours.keys, expected_keys), LIMIT),
        ("values in the cache", relative_error(ours.values, expected_values), LIMIT),
        ("output, all tokens", relative_error(torch.stack(outputs), expected), ATTENTION_LIMIT),
        ("output, worst token", worst, ATTENTION_LIMIT),
    ):
        print(f"  {what:20} error {error:.7f}, limit {limit}")
        assert error <= limit, what

    # The cache is full now. One more token must fail, and must not change it.
    before = ours.keys.clone()
    with pytest.raises(ValueError, match=f"room for {tokens} tokens"):
        ours(x[0], tokens)
    assert torch.equal(ours.keys, before)
