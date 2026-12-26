"""Compares the kernels of the MLP half of a layer with PyTorch on the CPU.

To see the measured errors and the GPU times:

    uv run pytest tests/kernels -s
"""

import pytest
import torch
import torch.nn.functional as F
from kernel_testing import check_kernel, relative_error, run_kernel
from safetensors import safe_open

from llm_inference.model.config import load_config
from llm_inference.model.weights import OUTPUT_LAYER
from llm_inference.quant.checkpoint import Int4Checkpoint
from llm_inference.quant.int4 import Int4Matrix
from llm_inference.reference import golden
from llm_inference.reference.layers import MLP, RMSNorm

pytestmark = pytest.mark.gpu

# The limit for every part except attention. docs/steps/06-int4-weights.md explains it.
LIMIT = 0.00005
EPS = 1e-6

# 255 to 257 surround the block size of 256, where an off-by-one error would show.
SIZES = [1, 255, 256, 257, 5120]

NORM_VARIANTS = ["simple", "parallel"]
MATVEC_VARIANTS = ["simple", "split", "wide"]


def random(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def random_matrix(rows: int, columns: int) -> Int4Matrix:
    """Every code from 0 to 15, and scales of very different sizes, some of them 0 or negative."""
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 256, (rows, columns // 2), dtype=torch.uint8, generator=generator)
    scales = random(rows, columns // 32, seed=1) * 0.02
    scales[torch.rand(scales.shape, generator=generator) < 0.1] = 0
    return Int4Matrix(codes, scales.half())


# --- Each kernel alone, with random numbers ---


@pytest.mark.parametrize("variant", NORM_VARIANTS)
@pytest.mark.parametrize("size", [*SIZES, 1025])  # one more than the threads of a block
@pytest.mark.parametrize("vectors", [1, 3, 257])
def test_rms_norm(vectors, size, variant):
    def reference(x, weight, eps):
        return {"out": RMSNorm(weight, eps)(x)}

    # Rows of very different lengths: each must be scaled by its own.
    x = random(vectors, size) * torch.logspace(-3, 3, vectors)[:, None]
    check_kernel(
        "rms_norm",
        variant,
        inputs={"x": x, "weight": (random(size, seed=1) * 0.3).bfloat16()},
        outputs={"out": torch.empty_like(x)},
        reference=reference,
        limits={"out": LIMIT},
        numbers={"eps": EPS},
    )


@pytest.mark.parametrize("variant", NORM_VARIANTS)
def test_rms_norm_uses_epsilon(variant):
    # Real vectors are so long that epsilon changes nothing. Here it decides the result, and for
    # an input of zeros it prevents a division by zero.
    x = torch.cat((random(1, 64) * 1e-3, torch.zeros(1, 64)))
    tensors = {"x": x, "weight": torch.zeros(64).bfloat16(), "out": torch.empty_like(x)}
    out = run_kernel("rms_norm", variant, tensors, {"eps": EPS})[0]["out"]
    assert relative_error(out[0], RMSNorm(torch.zeros(64), EPS)(x[0])) <= LIMIT
    assert relative_error(out[0], RMSNorm(torch.zeros(64), 1e-5)(x[0])) > 0.1
    assert torch.equal(out[1], torch.zeros(64))


@pytest.mark.parametrize("variant", MATVEC_VARIANTS)
@pytest.mark.parametrize("columns", [32, 96, 5120, 17408])
@pytest.mark.parametrize("rows", [1, 255, 256, 257, 1000, 5121])
def test_int4_matvec(rows, columns, variant):
    matrix = random_matrix(rows, columns)

    def reference(x, codes, scales):
        return {"out": Int4Matrix(codes, scales).multiply(x[None])[0]}

    check_kernel(
        "int4_matvec",
        variant,
        inputs={"x": random(columns, seed=2), "codes": matrix.codes, "scales": matrix.scales},
        outputs={"out": torch.empty(rows)},
        reference=reference,
        limits={"out": LIMIT},
    )


@pytest.mark.parametrize("variant", MATVEC_VARIANTS)
def test_int4_matvec_reads_every_weight(variant):
    """An input with a single 1 returns one column of the matrix, exactly as it is unpacked."""
    matrix = random_matrix(40, 64)
    unpacked = matrix[:]
    for column in range(64):
        tensors = {
            "x": F.one_hot(torch.tensor(column), 64).float(),
            "codes": matrix.codes,
            "scales": matrix.scales,
            "out": torch.empty(40),
        }
        out = run_kernel("int4_matvec", variant, tensors)[0]["out"]
        assert torch.equal(out, unpacked[:, column]), column


@pytest.mark.parametrize("variant", ["split", "wide"])
def test_int4_matvec_with_too_many_columns(variant):
    """32,768 columns need 1,024 threads for a row, and a block cannot have more."""
    for columns, fits in ((32_768, True), (32_800, False)):
        matrix = random_matrix(2, columns)
        tensors = {"x": random(columns), "codes": matrix.codes, "scales": matrix.scales}
        tensors["out"] = torch.empty(2)
        if fits:
            out = run_kernel("int4_matvec", variant, tensors)[0]["out"]
            assert relative_error(out, matrix.multiply(tensors["x"][None])[0]) <= LIMIT
        else:
            with pytest.raises(ValueError, match="more than 32,768 columns"):
                run_kernel("int4_matvec", variant, tensors)


@pytest.mark.parametrize("n", [*SIZES, 17408])
def test_silu_gate(n):
    # From -100 to 100: exp() of the largest one does not fit into FP32.
    check_kernel(
        "silu_gate",
        "simple",
        inputs={"gate": torch.linspace(-100, 100, n), "up": random(n)},
        outputs={"out": torch.empty(n)},
        reference=lambda gate, up: {"out": F.silu(gate) * up},
        limits={"out": LIMIT},
    )


@pytest.mark.parametrize("n", SIZES)
def test_residual_add(n):
    check_kernel(
        "residual_add",
        "simple",
        inputs={"x": random(n), "change": random(n, seed=1)},
        outputs={"out": torch.empty(n)},
        reference=lambda x, change: {"out": x + change},
        limits={"out": 0},  # one addition is rounded in the same way everywhere
    )


@pytest.mark.parametrize(
    ("kernel", "sizes", "message"),
    [
        ("rms_norm", {"x": (2, 8), "weight": (7,), "out": (2, 8)}, "one number per column"),
        ("rms_norm", {"x": (16,), "weight": (16,), "out": (16,)}, "must be"),
        ("int4_matvec", {"x": (32,), "codes": (4, 24), "scales": (4, 1), "out": (4,)}, "of 32"),
        ("int4_matvec", {"x": (32,), "codes": (4, 16), "scales": (4, 2), "out": (4,)}, "scales"),
        ("int4_matvec", {"x": (31,), "codes": (4, 16), "scales": (4, 1), "out": (4,)}, "x needs"),
        ("int4_matvec", {"x": (32,), "codes": (4, 16), "scales": (4, 1), "out": (5,)}, "out needs"),
        ("silu_gate", {"gate": (8,), "up": (7,), "out": (8,)}, "same size"),
        ("residual_add", {"x": (8,), "change": (8,), "out": (9,)}, "same size"),
    ],
)
def test_arrays_that_do_not_fit_are_an_error(kernel, sizes, message):
    dtypes = {"weight": torch.bfloat16, "codes": torch.uint8, "scales": torch.float16}
    tensors = {
        name: torch.zeros(size, dtype=dtypes.get(name, torch.float32))
        for name, size in sizes.items()
    }
    with pytest.raises(ValueError, match=message):
        run_kernel(kernel, "simple", tensors, {"eps": EPS} if kernel == "rms_norm" else None)


# --- The real 27B ---


@pytest.fixture(scope="module")
def checkpoint(models_dir):
    folder = models_dir / golden.MODEL
    if not folder.exists():
        pytest.skip(f"{folder} not found, see docs/steps/06-int4-weights.md")
    return Int4Checkpoint(folder, load_config(folder))


@pytest.fixture(scope="module")
def saved(models_dir):
    path = golden.outputs_path(models_dir)
    if not path.exists():
        pytest.skip(f"{path} not found, see docs/steps/07-start-speed.md")
    with safe_open(path, framework="pt") as file:
        yield file


def run(kernel: str, out: torch.Size, numbers=None, **inputs) -> torch.Tensor:
    """Run a kernel that has one output, and print its time on the GPU."""
    tensors = inputs | {"out": torch.full(out, torch.nan)}
    changed, seconds = run_kernel(kernel, "simple", tensors, numbers)
    print(f"  {kernel:14}{seconds * 1e6:10.1f} us")
    return changed["out"]


def norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return run("rms_norm", x[None].shape, {"eps": eps}, x=x[None], weight=weight.bfloat16())[0]


def product(matrix: Int4Matrix, x: torch.Tensor) -> torch.Tensor:
    rows = torch.Size([matrix.shape[0]])
    return run("int4_matvec", rows, x=x, codes=matrix.codes, scales=matrix.scales)


@pytest.mark.model
@pytest.mark.parametrize("layer", [1, 4, 21, 42, 63])
def test_mlp_block_of_the_27b(checkpoint, saved, layer):
    """The second half of a layer: x + mlp(norm(x)). Every kernel gets the result of the last."""

    def weight(name):
        return checkpoint.tensor(f"layers.{layer}.{name}")

    eps, norm_weight = checkpoint.config.rms_norm_eps, weight("post_attention_layernorm.weight")
    mlp = MLP(lambda name: weight(f"mlp.{name}"))
    # Real numbers of the right size: what the layer before returned for the last prompt token.
    x = saved.get_tensor(f"layers.{layer - 1}.output")[-1].float()

    print(f"\n27B, layer {layer}")
    normed = norm(x, norm_weight, eps)
    gate, up = product(mlp.gate.weight, normed), product(mlp.up.weight, normed)
    change = product(mlp.down.weight, run("silu_gate", gate.shape, gate=gate, up=up))
    out = run("residual_add", x.shape, x=x, change=change)

    expected_normed = RMSNorm(norm_weight, eps)(x)
    expected_change = mlp(expected_normed[None])[0]
    for what, ours, expected in (
        ("norm", normed, expected_normed),
        ("MLP", change, expected_change),
        ("block", out, x + expected_change),
    ):
        error = relative_error(ours, expected)
        print(f"  {what:6} error {error:.7f}, limit {LIMIT}")
        assert error <= LIMIT, what


@pytest.mark.model
def test_scores_of_the_27b(checkpoint, saved):
    """The last norm and the output layer, the largest matrix: 248,320 rows."""
    x = saved.get_tensor(f"layers.{checkpoint.config.num_layers - 1}.output")[-1].float()
    print("\n27B, scores")
    normed = norm(x, checkpoint.tensor("norm.weight"), checkpoint.config.rms_norm_eps)
    scores = product(checkpoint.tensor(OUTPUT_LAYER), normed)
    expected = saved.get_tensor("prompt_scores")[-1]
    error = relative_error(scores, expected)
    print(f"  scores error {error:.7f}, limit {LIMIT}")
    assert error <= LIMIT
    assert scores.argmax() == expected.argmax()
