"""Tests the kernels that process many prompt tokens at once.

The matrix products are compared with PyTorch on the CPU. The others must return the same as the
kernels for one token, started once per token. Those are compared with PyTorch in the other files.

To see the measured errors:

    uv run pytest tests/kernels/test_prefill.py -s
"""

import pytest
import torch
import torch.nn.functional as F
from kernel_testing import check_kernel, relative_error, run_kernel

from llm_inference.quant.int4 import Int4Matrix

pytestmark = pytest.mark.gpu

LIMIT = 0.00005  # as for the other kernels, see docs/steps/06-int4-weights.md
L2_EPS = 1e-6
CHUNK_MATRICES = 2 * 64 * 64 + 4 * 64  # numbers per head and chunk, see deltanet_chunks.cu


def random(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def random_matrix(rows: int, columns: int) -> Int4Matrix:
    """Every code from 0 to 15, and scales of very different sizes, some of them 0 or negative."""
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 256, (rows, columns // 2), dtype=torch.uint8, generator=generator)
    scales = random(rows, columns // 32, seed=1) * 0.02
    scales[torch.rand(scales.shape, generator=generator) < 0.1] = 0
    return Int4Matrix(codes, scales.half())


def round_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Whole numbers from -127 to 127, [tokens, groups, 32], and the scale of each group."""
    groups = x.view(len(x), -1, 32)
    scales = groups.abs().amax(dim=2) / 127
    inverse = torch.where(scales > 0, 1 / scales, 0.0)
    return (groups * inverse[:, :, None]).round(), scales


def round_inputs(x: torch.Tensor) -> dict[str, torch.Tensor]:
    tokens, columns = x.shape
    empty = {
        "rounded": torch.zeros(tokens, columns, dtype=torch.uint8),
        "scales": torch.zeros(tokens, columns // 32),
        "starts": torch.zeros(tokens, columns // 32, dtype=torch.int32),
    }
    return run_kernel("round_inputs", "simple", {"x": x} | empty)[0]


def multiply_int8(matrix: Int4Matrix, x: torch.Tensor) -> torch.Tensor:
    inputs = round_inputs(x)
    tensors = {
        "rounded": inputs["rounded"],
        "input_scales": inputs["scales"],
        "starts": inputs["starts"],
        "codes": matrix.codes,
        "scales": matrix.scales,
        "out": torch.full((len(x), matrix.shape[0]), torch.nan),
    }
    return run_kernel("int4_matmul_int8", "simple", tensors)[0]["out"]


# --- The matrix products ---

# Around the tiles of 128 tokens and 128 rows. The kernel must not write outside of `out`.
TOKENS = [1, 5, 127, 128, 129, 300]
MATRICES = [(1, 32), (63, 96), (64, 64), (65, 64), (128, 32), (300, 5120), (5120, 17408)]


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize(("rows", "columns"), MATRICES)
def test_int4_matmul(rows, columns, tokens):
    matrix = random_matrix(rows, columns)

    def reference(x, codes, scales):
        return {"out": Int4Matrix(codes, scales).multiply(x)}

    check_kernel(
        "int4_matmul",
        "simple",
        inputs={"x": random(tokens, columns), "codes": matrix.codes, "scales": matrix.scales},
        outputs={"out": torch.empty(tokens, rows)},
        reference=reference,
        limits={"out": LIMIT},
    )


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize(("rows", "columns"), MATRICES)
def test_int4_matmul_int8(rows, columns, tokens):
    """Equals the exact product with the rounded inputs."""
    matrix, x = random_matrix(rows, columns), random(tokens, columns)
    whole, scales = round_reference(x)
    out = multiply_int8(matrix, x)
    assert not out.isnan().any()
    expected = matrix.multiply((whole * scales[:, :, None]).view(tokens, columns))
    assert relative_error(out, expected) <= LIMIT


def test_round_inputs():
    # Groups of very different sizes, and one with only zeros.
    x = random(3, 7 * 32) * torch.logspace(-20, 20, 7).repeat_interleave(32)
    x[1, 32:64] = 0
    result = round_inputs(x)
    whole, scales = round_reference(x)
    assert relative_error(result["scales"], scales) <= LIMIT
    # The bytes are in the order 0, 2, 4, 6, 1, 3, 5, 7 of every 8 inputs.
    bytes_ = result["rounded"].view(torch.int8).view(3, 7, 4, 2, 4).transpose(3, 4)
    assert (bytes_.reshape(3, 7, 32) - whole).abs().max() <= 1  # a half may go up or down
    sums = bytes_.long().sum(dim=(2, 3, 4))
    assert torch.equal(result["starts"].long(), 0x4B400000 - 8 * sums)


@pytest.mark.parametrize("sign", [1, -1])
def test_int4_matmul_int8_with_the_largest_sums(sign):
    """All codes and inputs at their limits: the whole numbers must not overflow."""
    for code in (0x00, 0xFF):
        matrix = Int4Matrix(torch.full((64, 32), code, dtype=torch.uint8), torch.ones(64, 2).half())
        x = torch.full((2, 64), float(sign))
        assert relative_error(multiply_int8(matrix, x), matrix.multiply(x)) <= LIMIT


@pytest.mark.parametrize("kernel", ["int4_matmul", "int4_matmul_int8"])
def test_the_products_read_every_weight(kernel):
    """Inputs with a single 1 return the columns of the matrix."""
    matrix, x = random_matrix(40, 64), torch.eye(64)
    if kernel == "int4_matmul":
        tensors = {"x": x, "codes": matrix.codes, "scales": matrix.scales}
        out = run_kernel(kernel, "simple", tensors | {"out": torch.empty(64, 40)})[0]["out"]
    else:
        out = multiply_int8(matrix, x)
    assert (out - matrix[:].T).abs().max() <= 1e-6


# --- The other kernels: the same as one token after the other ---


@pytest.mark.parametrize("tokens", [1, 3, 257])
@pytest.mark.parametrize("size", [1, 255, 17408])
def test_silu_gate_batch(size, tokens):
    def reference(gate_up):
        return {"out": F.silu(gate_up[:, :size]) * gate_up[:, size:]}

    check_kernel(
        "silu_gate_batch",
        "simple",
        inputs={"gate_up": random(tokens, 2 * size)},
        outputs={"out": torch.empty(tokens, size)},
        reference=reference,
        limits={"out": LIMIT},
    )


# Fewer tokens than the history is long, the same number, and more.
@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 300])
@pytest.mark.parametrize(("channels", "width"), [(1, 1), (257, 300), (10_240, 16_480)])
def test_conv_silu_batch(channels, width, tokens):
    def reference(x, weight, history):
        out = []
        for row in x[:, :channels]:
            tensors = {"x": row, "weight": weight, "history": history, "out": torch.empty(channels)}
            result, _ = run_kernel("conv_silu", "simple", tensors)
            history = result["history"]
            out.append(result["out"])
        return {"out": torch.stack(out), "history": history}

    check_kernel(
        "conv_silu_batch",
        "simple",
        inputs={
            "x": random(tokens, width),
            "weight": random(channels, 1, 4, seed=1).bfloat16(),
            "history": random(3, channels, seed=2),
        },
        outputs={"out": torch.empty(tokens, channels)},
        reference=reference,
        limits={"out": LIMIT, "history": 0},
    )


@pytest.mark.parametrize("tokens", [1, 2, 20])
@pytest.mark.parametrize(
    ("heads", "key_heads", "key_dim", "value_dim"),
    [
        (48, 16, 128, 128),
        (1, 1, 1, 1),
        (3, 1, 16, 5),
        (2, 2, 85, 3),
        (1, 1, 1, 257),
        (6, 2, 7, 129),
    ],
)
def test_state_steps(heads, key_heads, key_dim, value_dim, tokens):
    keys, values = key_heads * key_dim, heads * value_dim
    channels = 2 * keys + values

    def reference(memory, active, projected, a_log, dt_bias, norm_weight, l2_eps, norm_eps):
        out = []
        for row, more in zip(active, projected[:, channels:], strict=True):
            tensors = {
                "memory": memory,
                "query": row[:keys].view(key_heads, key_dim),
                "key": row[keys : 2 * keys].view(key_heads, key_dim),
                "value": row[2 * keys :].view(heads, value_dim),
                "a": more[values : values + heads],
                "b": more[values + heads :],
                "a_log": a_log,
                "dt_bias": dt_bias,
                "norm_weight": norm_weight,
                "gate": more[:values].view(heads, value_dim),
                "out": torch.empty(heads, value_dim),
            }
            numbers = {"l2_eps": l2_eps, "norm_eps": norm_eps}
            result, _ = run_kernel("state_step", "simple", tensors, numbers)
            memory = result["memory"]
            out.append(result["out"].flatten())
        return {"out": torch.stack(out), "memory": memory}

    active = random(tokens, channels, seed=1)
    active[:, : 2 * keys] *= 0.001  # short enough that l2_eps matters
    check_kernel(
        "state_steps",
        "simple",
        inputs={
            "memory": random(heads, key_dim, value_dim),
            "active": active,
            "projected": random(tokens, channels + values + 2 * heads, seed=2),
            "a_log": random(heads, seed=3).bfloat16(),
            "dt_bias": random(heads, seed=4).bfloat16(),
            "norm_weight": random(value_dim, seed=5).bfloat16(),
        },
        outputs={"out": torch.empty(tokens, values)},
        numbers={"l2_eps": L2_EPS, "norm_eps": 1e-5},
        reference=reference,
        limits={"memory": LIMIT, "out": LIMIT},
    )


# Chunks of 64 tokens: one, partly filled ones, several.
@pytest.mark.parametrize("tokens", [1, 2, 63, 64, 65, 150])
@pytest.mark.parametrize(
    ("heads", "key_heads", "key_dim", "value_dim"),
    [(48, 16, 128, 128), (2, 2, 32, 32), (6, 2, 64, 96), (3, 1, 96, 160)],
)
# How fast the table fades: hardly at all, normally, and almost completely with every token. "mixed"
# has some tokens that forget everything, and then tokens that forget almost nothing.
@pytest.mark.parametrize("speed", [-8.0, 0.0, 6.0, "mixed"])
def test_state_chunks(heads, key_heads, key_dim, value_dim, tokens, speed):
    """Equals state_steps, which goes through the tokens one after the other."""
    keys, values = key_heads * key_dim, heads * value_dim
    channels = 2 * keys + values
    active = random(tokens, channels, seed=1)
    active[:, : 2 * keys] *= 0.001  # short enough that l2_eps matters
    projected = random(tokens, channels + values + 2 * heads, seed=2)
    if speed == "mixed":
        a = projected[:, channels + values : channels + values + heads]
        a[torch.arange(tokens) % 64 < 32] = 1000
        a[torch.arange(tokens) % 64 >= 32] = -7
        speed = 0.0
    inputs = {
        "memory": random(heads, key_dim, value_dim),
        "active": active,
        "projected": projected,
        "a_log": (random(heads, seed=3) * 0.1 + speed).bfloat16(),
        "dt_bias": random(heads, seed=4).bfloat16(),
        "norm_weight": random(value_dim, seed=5).bfloat16(),
        "out": torch.full((tokens, values), torch.nan),
    }
    numbers = {"l2_eps": L2_EPS, "norm_eps": 1e-5}
    expected, _ = run_kernel("state_steps", "simple", inputs, numbers)
    matrices = torch.full(((tokens + 63) // 64 * heads, CHUNK_MATRICES), torch.nan)
    result, _ = run_kernel("state_chunks", "simple", inputs | {"matrices": matrices}, numbers)
    for name in ("memory", "out"):
        assert not result[name].isnan().any()
        error = relative_error(result[name], expected[name])
        print(f"\n{name}: error {error:.7f}, limit {LIMIT}", end="")
        assert error <= LIMIT, name


# The tiles have versions for 4, 6 and 8 query heads per key/value head. Numbers in between are
# rounded up.
HEADS = [
    (24, 4, 256),
    (1, 1, 32),
    (6, 3, 64),
    (8, 1, 128),
    (2, 2, 256),
    (4, 1, 256),
    (5, 1, 64),
    (7, 1, 32),
    (3, 1, 128),
]


@pytest.mark.parametrize(("tokens", "position"), [(1, 0), (1, 6), (7, 0), (4, 2)])
@pytest.mark.parametrize(("heads", "kv_heads", "size"), HEADS)
def test_attention_prepare_batch(heads, kv_heads, size, tokens, position):
    split = [heads * 2 * size, kv_heads * size, kv_heads * size]

    def reference(projected, key_cache, value_cache, position, eps, **weights):
        queries = []
        for token, row in enumerate(projected):
            first, keys, values = row.split(split)
            tensors = weights | {
                "projected": first,
                "keys": keys.view(kv_heads, size),
                "values": values.view(kv_heads, size),
                "key_cache": key_cache,
                "value_cache": value_cache,
                "queries": torch.empty(heads, size),
            }
            numbers = {"position": position + token, "eps": eps}
            result, _ = run_kernel("attention_prepare", "simple", tensors, numbers)
            key_cache, value_cache = result["key_cache"], result["value_cache"]
            queries.append(result["queries"])
        caches = {"key_cache": key_cache, "value_cache": value_cache}
        return {"queries": torch.stack(queries)} | caches

    check_kernel(
        "attention_prepare_batch",
        "simple",
        inputs={
            "projected": random(tokens, sum(split)),
            "q_norm": random(size, seed=3).bfloat16(),
            "k_norm": random(size, seed=4).bfloat16(),
            "frequencies": random(size // 4, seed=9).abs(),
            "key_cache": random(kv_heads, 7, size, seed=5).half(),
            "value_cache": random(kv_heads, 7, size, seed=6).half(),
        },
        outputs={"queries": torch.empty(tokens, heads, size)},
        numbers={"position": position, "eps": 1e-6},
        reference=reference,
        # The caches are FP16. A last digit that is rounded the other way is an error of 0.001.
        limits={"queries": LIMIT, "key_cache": 0.001, "value_cache": 0},
    )


# Around 8 tokens per block and pieces of 32 tokens. The scores are large in the second case: then
# a few tokens get almost everything, and the largest score changes often.
@pytest.mark.parametrize("variant", ["simple", "tiles"])
@pytest.mark.parametrize("size_of_scores", [1, 30])
@pytest.mark.parametrize(
    ("tokens", "position"),
    [(1, 0), (7, 0), (8, 24), (9, 24), (33, 31), (100, 0), (140, 120), (20, 1000)],
)
@pytest.mark.parametrize(("heads", "kv_heads", "size"), HEADS)
def test_attention_batch(heads, kv_heads, size, tokens, position, size_of_scores, variant):
    def reference(queries, key_cache, value_cache, projected, position):
        end = int(position) + tokens
        sharing = heads // kv_heads
        # float64: this is the plain formula, with a mask for the tokens that come later.
        q = queries.double().transpose(0, 1)
        k, v = (
            cache[:, :end].double().repeat_interleave(sharing, dim=0)
            for cache in (key_cache, value_cache)
        )
        later = torch.ones(tokens, end, dtype=torch.bool).triu(int(position) + 1)
        scores = (q @ k.transpose(1, 2) * size**-0.5).masked_fill(later, -torch.inf)
        mixed = (scores.softmax(dim=-1) @ v).transpose(0, 1)
        gate = projected[:, : heads * 2 * size].view(tokens, heads, 2, size)[:, :, 1]
        return {"out": (mixed * gate.double().sigmoid()).float().reshape(tokens, heads * size)}

    context = position + tokens + 3
    # The unused end of the cache is NaN, so that using a value from there would show. (The tiles
    # replace hidden scores, so they would hide a key that is read from there.)
    keys, values = (random(kv_heads, context, size, seed=s).half() for s in (1, 2))
    keys[:, position + tokens :] = values[:, position + tokens :] = torch.nan
    check_kernel(
        "attention_batch",
        variant,
        inputs={
            "queries": random(tokens, heads, size) * size_of_scores,
            "key_cache": keys,
            "value_cache": values,
            "projected": random(tokens, (heads + kv_heads) * 2 * size, seed=3),
        },
        outputs={"out": torch.empty(tokens, heads * size)},
        numbers={"position": position},
        reference=reference,
        limits={"out": LIMIT},
    )


# --- Arrays that do not fit ---

BF16 = {"weight", "a_log", "dt_bias", "norm_weight", "q_norm", "k_norm"}
FP16 = {"key_cache", "value_cache"}
SIZES = {
    "int4_matmul": {"x": (2, 64), "codes": (3, 32), "scales": (3, 2), "out": (2, 3)},
    "round_inputs": {"x": (2, 64), "rounded": (2, 64), "scales": (2, 2), "starts": (2, 2)},
    "int4_matmul_int8": {
        "rounded": (2, 64),
        "input_scales": (2, 2),
        "starts": (2, 2),
        "codes": (3, 32),
        "scales": (3, 2),
        "out": (2, 3),
    },
    "silu_gate_batch": {"gate_up": (2, 8), "out": (2, 4)},
    "conv_silu_batch": {"x": (2, 9), "weight": (8, 1, 4), "history": (3, 8), "out": (2, 8)},
    "state_steps": {
        "memory": (2, 4, 8),
        "active": (3, 24),
        "projected": (3, 44),
        "a_log": (2,),
        "dt_bias": (2,),
        "norm_weight": (8,),
        "out": (3, 16),
    },
    "state_chunks": {
        "memory": (2, 32, 64),
        "active": (65, 192),
        "projected": (65, 324),
        "a_log": (2,),
        "dt_bias": (2,),
        "norm_weight": (64,),
        "matrices": (4, CHUNK_MATRICES),
        "out": (65, 128),
    },
    "attention_prepare_batch": {
        "projected": (3, 384),
        "q_norm": (32,),
        "k_norm": (32,),
        "frequencies": (8,),
        "key_cache": (2, 10, 32),
        "value_cache": (2, 10, 32),
        "queries": (3, 4, 32),
    },
    "attention_batch": {
        "queries": (3, 4, 32),
        "key_cache": (2, 10, 32),
        "value_cache": (2, 10, 32),
        "projected": (3, 384),
        "out": (3, 128),
    },
}
NUMBERS = {
    "state_chunks": {"l2_eps": L2_EPS, "norm_eps": 1e-6},
    "state_steps": {"l2_eps": L2_EPS, "norm_eps": 1e-6},
    "attention_prepare_batch": {"position": 0, "eps": 1e-6},
    "attention_batch": {"position": 0},
}


def run_with_sizes(kernel, wrong, numbers, variant="simple"):
    def dtype(name):
        if name == "codes" or name == "rounded":
            return torch.uint8
        if name == "starts":
            return torch.int32
        if name in FP16 or (name == "scales" and kernel != "round_inputs"):
            return torch.float16
        return torch.bfloat16 if name in BF16 else torch.float32

    sizes = SIZES[kernel] | wrong
    tensors = {name: torch.zeros(size, dtype=dtype(name)) for name, size in sizes.items()}
    return run_kernel(kernel, variant, tensors, NUMBERS.get(kernel, {}) | numbers)


@pytest.mark.parametrize("kernel", SIZES)
def test_the_right_sizes_are_accepted(kernel):
    run_with_sizes(kernel, {}, {})


@pytest.mark.parametrize(
    ("kernel", "wrong", "numbers", "message"),
    [
        ("int4_matmul", {"x": (2, 32)}, {}, "x must"),
        ("int4_matmul", {"scales": (3, 1)}, {}, "scales must"),
        ("int4_matmul", {"out": (3, 2)}, {}, "out must"),
        ("round_inputs", {"x": (2, 48)}, {}, "multiple of 32"),
        ("round_inputs", {"rounded": (2, 32)}, {}, "rounded must"),
        ("round_inputs", {"starts": (2, 1)}, {}, "scales and starts"),
        ("int4_matmul_int8", {"codes": (3, 24)}, {}, "multiple of 32"),
        ("int4_matmul_int8", {"rounded": (2, 32)}, {}, "rounded must"),
        ("int4_matmul_int8", {"scales": (3, 1)}, {}, "scales must"),
        ("int4_matmul_int8", {"starts": (1, 2)}, {}, "input_scales and starts"),
        ("int4_matmul_int8", {"out": (3, 2)}, {}, "out must"),
        ("silu_gate_batch", {"gate_up": (2, 4)}, {}, "gate_up must"),
        ("conv_silu_batch", {"x": (2, 7)}, {}, "x must"),
        ("conv_silu_batch", {"weight": (8, 1, 3)}, {}, "weight must"),
        ("conv_silu_batch", {"out": (2, 9)}, {}, "out must"),
        ("state_steps", {"memory": (2, 4, 1025)}, {}, "at most 1024"),
        ("state_steps", {"active": (3, 25)}, {}, "serve"),
        ("state_steps", {"projected": (3, 43)}, {}, "projected must"),
        ("state_steps", {"a_log": (3,)}, {}, "per head"),
        ("state_steps", {"norm_weight": (7,)}, {}, "per column"),
        ("state_steps", {"out": (3, 15)}, {}, "out must"),
        ("state_chunks", {"memory": (2, 32, 48)}, {}, "multiples of 32"),
        ("state_chunks", {"memory": (2, 160, 64)}, {}, "multiples of 32"),
        ("state_chunks", {"active": (65, 224)}, {}, "serve"),
        ("state_chunks", {"projected": (65, 323)}, {}, "projected must"),
        ("state_chunks", {"dt_bias": (3,)}, {}, "per head"),
        ("state_chunks", {"norm_weight": (32,)}, {}, "per column"),
        ("state_chunks", {"matrices": (2, CHUNK_MATRICES)}, {}, "matrices must"),
        ("state_chunks", {"out": (64, 128)}, {}, "out must"),
        ("attention_prepare_batch", {"value_cache": (2, 9, 32)}, {}, "both caches"),
        ("attention_prepare_batch", {"queries": (3, 4, 31)}, {}, "queries must"),
        ("attention_prepare_batch", {"projected": (3, 383)}, {}, "projected must"),
        ("attention_prepare_batch", {"q_norm": (31,)}, {}, "norm"),
        ("attention_prepare_batch", {"frequencies": (17,)}, {}, "frequencies"),
        ("attention_prepare_batch", {}, {"position": 8}, "do not fit"),
        ("attention_prepare_batch", {}, {"position": -1}, "do not fit"),
        ("attention_batch", {"value_cache": (2, 9, 32)}, {}, "both caches"),
        ("attention_batch", {"queries": (3, 18, 32)}, {}, "1 to 8 query heads"),
        ("attention_batch", {"projected": (3, 255)}, {}, "projected must"),
        ("attention_batch", {"out": (3, 127)}, {}, "out must"),
        ("attention_batch", {}, {"position": 8}, "do not fit"),
    ],
)
def test_arrays_that_do_not_fit_are_an_error(kernel, wrong, numbers, message):
    with pytest.raises(ValueError, match=message):
        run_with_sizes(kernel, wrong, numbers)


def test_tiled_attention_rejects_the_same_arrays():
    run_with_sizes("attention_batch", {}, {}, "tiles")
    cache = {"key_cache": (2, 10, 96), "value_cache": (2, 10, 96)}
    others = {"queries": (3, 4, 96), "projected": (3, 1152), "out": (3, 384)}
    with pytest.raises(ValueError, match="head size must be 32, 64, 128 or 256"):
        run_with_sizes("attention_batch", cache | others, {}, "tiles")
    with pytest.raises(ValueError, match="do not fit"):
        run_with_sizes("attention_batch", {}, {"position": 8}, "tiles")
