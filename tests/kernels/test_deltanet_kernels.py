"""Compares the DeltaNet kernels with PyTorch on the CPU.

To see the measured errors and the GPU times:

    uv run pytest tests/kernels/test_deltanet_kernels.py -s
"""

import pytest
import torch
import torch.nn.functional as F
from deltanet_layer import L2_EPS, LIMIT, compare, open_layer, real_text
from kernel_testing import check_kernel, run_kernel
from safetensors import safe_open

from llm_inference.model.config import load_config
from llm_inference.quant.checkpoint import Int4Checkpoint
from llm_inference.reference import golden
from llm_inference.reference.deltanet import l2_normalize

pytestmark = pytest.mark.gpu

# 255 to 257 surround the block size of 256, where an off-by-one error would show.
SIZES = [1, 255, 256, 257, 10_240]
# [value heads, key heads, key size, value size]. The first is the 27B. In the others, key and value
# sizes differ, so that exchanging them shows.
TABLES = [
    (48, 16, 128, 128),
    (1, 1, 1, 1),
    (3, 1, 16, 5),
    (2, 2, 85, 3),
    (1, 1, 1, 257),
    (6, 2, 7, 129),
]


def random(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


# --- Each kernel alone, with random numbers ---


@pytest.mark.parametrize("earlier", [1, 3])
@pytest.mark.parametrize("channels", SIZES)
def test_conv_step(channels, earlier):
    def reference(x, weight, history):
        inputs = torch.cat((history, x[None]))
        out = F.conv1d(inputs.T[None], weight.float(), groups=channels)[0, :, 0]
        return {"out": out, "history": inputs[1:]}

    check_kernel(
        "conv_step",
        "simple",
        inputs={
            "x": random(channels),
            "weight": random(channels, 1, earlier + 1, seed=1).bfloat16(),
            "history": random(earlier, channels, seed=2),
        },
        outputs={"out": torch.empty(channels)},
        reference=reference,
        limits={"out": LIMIT, "history": 0},  # the history is only moved
    )


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize(("kernel", "function"), [("silu", F.silu), ("sigmoid", torch.sigmoid)])
def test_silu_and_sigmoid(kernel, function, n):
    # From -100 to 100: exp() of the largest one does not fit into FP32.
    check_kernel(
        kernel,
        "simple",
        inputs={"x": torch.linspace(-100, 100, n)},
        outputs={"out": torch.empty(n)},
        reference=lambda x: {"out": function(x)},
        limits={"out": LIMIT},
    )


@pytest.mark.parametrize("scale", [1.0, 128**-0.5])
@pytest.mark.parametrize("size", [1, 128, 257])
@pytest.mark.parametrize("heads", [1, 16, 257])
def test_l2_norm(heads, size, scale):
    # Rows of very different lengths. In the shortest ones, a wrong eps shows.
    x = random(heads, size) * torch.logspace(-4, 3, heads)[:, None]
    check_kernel(
        "l2_norm",
        "simple",
        inputs={"x": x},
        outputs={"out": torch.empty_like(x)},
        reference=lambda x, eps, scale: {"out": l2_normalize(x) * scale},
        limits={"out": LIMIT},
        numbers={"eps": L2_EPS, "scale": scale},
    )


@pytest.mark.parametrize("size", [1, 128, 257])
@pytest.mark.parametrize("heads", [1, 48, 257])
def test_head_norm(heads, size):
    def reference(x, weight, eps):
        return {"out": x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight.float()}

    x = random(heads, size) * torch.logspace(-4, 3, heads)[:, None]
    check_kernel(
        "head_norm",
        "simple",
        inputs={"x": x, "weight": random(size, seed=1).bfloat16()},
        outputs={"out": torch.empty_like(x)},
        reference=reference,
        limits={"out": LIMIT},
        numbers={"eps": 1e-6},
    )


@pytest.mark.parametrize("speed", [-8.0, 0.0, 8.0])
@pytest.mark.parametrize("heads", [1, 48, 257])
def test_decay_factor(heads, speed):
    """Slow heads get large inputs, and fast heads very negative ones: both must stay exact."""

    def reference(x, a_log, dt_bias):
        softplus = F.softplus(x + dt_bias.float())
        return {"out": torch.exp(-a_log.float().exp() * softplus)}

    check_kernel(
        "decay_factor",
        "simple",
        inputs={
            "x": torch.linspace(-15, 100, heads) - speed / 2,
            "a_log": (random(heads) * 0.5 + speed).bfloat16(),
            "dt_bias": random(heads, seed=1).bfloat16(),
        },
        outputs={"out": torch.empty(heads)},
        reference=reference,
        limits={"out": LIMIT},
    )


@pytest.mark.parametrize(("heads", "_", "key_dim", "value_dim"), TABLES)
def test_state_decay(heads, _, key_dim, value_dim):
    check_kernel(
        "state_decay",
        "simple",
        inputs={"memory": random(heads, key_dim, value_dim), "decay": random(heads, seed=1)},
        outputs={},
        reference=lambda memory, decay: {"memory": memory * decay[:, None, None]},
        limits={"memory": 0},  # one multiplication is rounded in the same way everywhere
    )


@pytest.mark.parametrize(("heads", "key_heads", "key_dim", "value_dim"), TABLES)
def test_state_read(heads, key_heads, key_dim, value_dim):
    def reference(memory, vector):
        vector = vector.repeat_interleave(heads // key_heads, dim=0)
        return {"out": (memory * vector[:, :, None]).sum(dim=1)}

    check_kernel(
        "state_read",
        "simple",
        inputs={
            "memory": random(heads, key_dim, value_dim),
            "vector": random(key_heads, key_dim, seed=1),
        },
        outputs={"out": torch.empty(heads, value_dim)},
        reference=reference,
        limits={"out": LIMIT},
    )


@pytest.mark.parametrize(("heads", "key_heads", "key_dim", "value_dim"), TABLES)
def test_state_update(heads, key_heads, key_dim, value_dim):
    def reference(memory, key, value, remembered, beta):
        key = key.repeat_interleave(heads // key_heads, dim=0)
        correction = (value - remembered) * beta[:, None]
        return {"memory": memory + key[:, :, None] * correction[:, None, :]}

    check_kernel(
        "state_update",
        "simple",
        inputs={
            "memory": random(heads, key_dim, value_dim),
            "key": random(key_heads, key_dim, seed=1),
            "value": random(heads, value_dim, seed=2),
            "remembered": random(heads, value_dim, seed=3),
            "beta": random(heads, seed=4).sigmoid(),
        },
        outputs={},
        reference=reference,
        limits={"memory": LIMIT},
    )


@pytest.mark.parametrize("earlier", [1, 3])
@pytest.mark.parametrize("channels", SIZES)
def test_conv_silu(channels, earlier):
    def reference(x, weight, history):
        inputs = torch.cat((history, x[None]))
        mixed = F.conv1d(inputs.T[None], weight.float(), groups=channels)[0, :, 0]
        return {"out": F.silu(mixed), "history": inputs[1:]}

    check_kernel(
        "conv_silu",
        "simple",
        inputs={
            "x": random(channels),
            "weight": random(channels, 1, earlier + 1, seed=1).bfloat16(),
            "history": random(earlier, channels, seed=2),
        },
        outputs={"out": torch.empty(channels)},
        reference=reference,
        limits={"out": LIMIT, "history": 0},
    )


@pytest.mark.parametrize(("heads", "key_heads", "key_dim", "value_dim"), TABLES)
def test_state_step(heads, key_heads, key_dim, value_dim):
    """The formulas in their plain order: forget, read, correct, and only then read again."""

    def reference(
        memory, query, key, value, a, b, a_log, dt_bias, norm_weight, gate, l2_eps, norm_eps
    ):
        def unit(x):
            x = x * torch.rsqrt(x.square().sum(dim=1, keepdim=True) + l2_eps)
            return x.repeat_interleave(heads // key_heads, dim=0)

        key, query = unit(key), unit(query) * key_dim**-0.5
        decay = torch.exp(-a_log.float().exp() * F.softplus(a + dt_bias.float()))
        memory = memory * decay[:, None, None]
        remembered = torch.einsum("hkv,hk->hv", memory, key)
        delta = (value - remembered) * b.sigmoid()[:, None]
        memory = memory + key[:, :, None] * delta[:, None, :]
        found = torch.einsum("hkv,hk->hv", memory, query)
        normed = found * torch.rsqrt(found.square().mean(dim=1, keepdim=True) + norm_eps)
        return {"memory": memory, "out": F.silu(gate) * normed * norm_weight.float()}

    check_kernel(
        "state_step",
        "simple",
        inputs={
            "memory": random(heads, key_dim, value_dim),
            # Short enough that l2_eps matters.
            "query": random(key_heads, key_dim, seed=1) * 0.001,
            "key": random(key_heads, key_dim, seed=2) * 0.001,
            "value": random(heads, value_dim, seed=3),
            "a": random(heads, seed=4),
            "b": random(heads, seed=5),
            "a_log": random(heads, seed=6).bfloat16(),
            "dt_bias": random(heads, seed=7).bfloat16(),
            "norm_weight": random(value_dim, seed=8).bfloat16(),
            "gate": random(heads, value_dim, seed=9),
        },
        outputs={"out": torch.empty(heads, value_dim)},
        numbers={"l2_eps": L2_EPS, "norm_eps": 1e-5},
        reference=reference,
        limits={"memory": LIMIT, "out": LIMIT},
    )


def test_writing_and_reading_one_fact():
    """The example from docs/steps/11-kernels-deltanet.md, small enough to check by hand."""
    memory = torch.zeros(1, 2, 2)

    def step(key, query, value, beta, decay):
        nonlocal memory
        key, empty = torch.tensor([key]), torch.empty(1, 2)
        tensors = {"memory": memory, "decay": torch.tensor([decay])}
        memory = run_kernel("state_decay", "simple", tensors)[0]["memory"]
        tensors = {"memory": memory, "vector": key, "out": empty}
        remembered = run_kernel("state_read", "simple", tensors)[0]["out"]
        tensors = {
            "memory": memory,
            "key": key,
            "value": torch.tensor([value]),
            "remembered": remembered,
            "beta": torch.tensor([beta]),
        }
        memory = run_kernel("state_update", "simple", tensors)[0]["memory"]
        tensors = {"memory": memory, "vector": torch.tensor([query]), "out": empty}
        found = run_kernel("state_read", "simple", tensors)[0]["out"]
        return remembered.tolist(), memory.tolist(), found.tolist()

    first = step(key=[1.0, 0.0], query=[1.0, 0.0], value=[8.0, 4.0], beta=1.0, decay=1.0)
    assert first == ([[0, 0]], [[[8, 4], [0, 0]]], [[8, 4]])
    second = step(key=[0.0, 1.0], query=[1.0, 1.0], value=[2.0, 6.0], beta=0.5, decay=0.5)
    assert second == ([[0, 0]], [[[4, 2], [1, 3]]], [[5, 5]])
    third = step(key=[1.0, 0.0], query=[1.0, 0.0], value=[8.0, 4.0], beta=0.5, decay=1.0)
    assert third == ([[4, 2]], [[[6, 3], [1, 3]]], [[6, 3]])


UPDATE = {"memory": (2, 4, 8), "key": (1, 4), "value": (2, 8), "remembered": (2, 8), "beta": (2,)}


@pytest.mark.parametrize(
    ("kernel", "sizes", "message"),
    [
        ("conv_step", {"x": (7,), "weight": (8, 1, 4), "history": (3, 8), "out": (8,)}, "channel"),
        ("conv_step", {"x": (8,), "weight": (8, 1, 3), "history": (3, 8), "out": (8,)}, "weight"),
        ("conv_silu", {"x": (7,), "weight": (8, 1, 4), "history": (3, 8), "out": (8,)}, "channel"),
        ("conv_silu", {"x": (8,), "weight": (8, 1, 3), "history": (3, 8), "out": (8,)}, "weight"),
        ("conv_silu", {"x": (8,), "weight": (8, 1, 4), "history": (24,), "out": (8,)}, "history"),
        ("silu", {"x": (8,), "out": (7,)}, "same size"),
        ("sigmoid", {"x": (8,), "out": (7,)}, "same size"),
        ("l2_norm", {"x": (2, 8), "out": (8, 2)}, "shape of x"),
        ("head_norm", {"x": (2, 8), "weight": (2,), "out": (2, 8)}, "weight"),
        ("head_norm", {"x": (2, 8), "weight": (8,), "out": (8, 2)}, "shape of x"),
        ("decay_factor", {"x": (8,), "a_log": (8,), "dt_bias": (7,), "out": (8,)}, "per head"),
        ("state_decay", {"memory": (2, 4, 8), "decay": (4,)}, "per head"),
        ("state_read", {"memory": (2, 32), "vector": (2, 4), "out": (2, 8)}, "memory must"),
        ("state_read", {"memory": (2, 4, 8), "vector": (2, 8), "out": (2, 8)}, "key size"),
        ("state_read", {"memory": (3, 4, 8), "vector": (2, 4), "out": (3, 8)}, "serve"),
        ("state_read", {"memory": (2, 4, 8), "vector": (2, 4), "out": (2, 4)}, "value size"),
        (
            "state_update",
            {
                "memory": (2, 4, 8),
                "key": (1, 4),
                "value": (2, 8),
                "remembered": (1, 8),
                "beta": (2,),
            },
            "remembered",
        ),
        (
            "state_update",
            {
                "memory": (2, 4, 8),
                "key": (1, 4),
                "value": (2, 8),
                "remembered": (2, 8),
                "beta": (1,),
            },
            "beta",
        ),
    ],
)
def test_arrays_that_do_not_fit_are_an_error(kernel, sizes, message):
    bf16 = {"weight", "a_log", "dt_bias"}
    tensors = {
        name: torch.zeros(size, dtype=torch.bfloat16 if name in bf16 else torch.float32)
        for name, size in sizes.items()
    }
    numbers = {"l2_norm": {"eps": L2_EPS, "scale": 1}, "head_norm": {"eps": 1e-6}}.get(kernel)
    with pytest.raises(ValueError, match=message):
        run_kernel(kernel, "simple", tensors, numbers)


STEP = {
    "memory": (2, 4, 8),
    "query": (1, 4),
    "key": (1, 4),
    "value": (2, 8),
    "a": (2,),
    "b": (2,),
    "a_log": (2,),
    "dt_bias": (2,),
    "norm_weight": (8,),
    "gate": (2, 8),
    "out": (2, 8),
}


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        ({"memory": (2, 32)}, "memory must"),
        ({"query": (1, 8)}, "key size"),
        ({"key": (2, 4)}, "key size"),
        ({"memory": (3, 4, 8)}, "value size"),
        ({"query": (3, 4), "key": (3, 4)}, "serve"),
        ({"memory": (2, 4, 1025)}, "at most 1024"),
        ({"a": (1,)}, "per head"),
        ({"a_log": (3,)}, "per head"),
        ({"value": (1, 8)}, "value size"),
        ({"gate": (2, 4)}, "value size"),
        ({"out": (8, 2)}, "value size"),
        ({"b": (1,)}, "per head"),
        ({"dt_bias": (3,)}, "per head"),
        ({"norm_weight": (2,)}, "per column"),
    ],
)
def test_state_step_rejects_arrays_that_do_not_fit(wrong, message):
    bf16 = {"a_log", "dt_bias", "norm_weight"}
    tensors = {
        name: torch.zeros(size, dtype=torch.bfloat16 if name in bf16 else torch.float32)
        for name, size in (STEP | wrong).items()
    }
    with pytest.raises(ValueError, match=message):
        run_kernel("state_step", "simple", tensors, {"l2_eps": L2_EPS, "norm_eps": 1e-6})


# --- The real 27B ---


@pytest.fixture(scope="module")
def checkpoint(models_dir):
    folder = models_dir / golden.MODEL
    if not folder.exists():
        pytest.skip(f"{folder} not found, see docs/steps/06-int4-weights.md")
    return Int4Checkpoint(folder, load_config(folder))


@pytest.mark.model
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("index", [0, 30, 62])
def test_deltanet_of_the_27b(checkpoint, models_dir, index, fused):
    """One token after the other. Layer 0 gets over 1,000, the others the 64 saved ones."""
    if index == 0:
        x = real_text(checkpoint, models_dir / golden.MODEL)
        assert len(x) > 1000
    else:
        path = golden.outputs_path(models_dir)
        if not path.exists():
            pytest.skip(f"{path} not found, see docs/steps/07-start-speed.md")
        with safe_open(path, framework="pt") as file:
            x = file.get_tensor(f"layers.{index - 1}.output").float()

    layer, ours = open_layer(checkpoint, index, fused)
    errors = list(compare(layer, ours, x, every=64))

    print(f"\n27B, layer {index}, {len(x)} tokens, fused: {fused}")
    for kernel, times in ours.times.items():
        print(f"  {kernel:24}{torch.tensor(times).median() * 1e6:10.1f} us")
    for what, error in (
        ("memory", max(e.memory for e in errors)),
        ("convolution inputs", max(e.conv_inputs for e in errors)),
        ("output, worst token", max(max(e.outputs) for e in errors)),
    ):
        print(f"  {what:20} error {error:.7f}, limit {LIMIT}")
        assert error <= LIMIT, what
