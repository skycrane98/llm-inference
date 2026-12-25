"""Tests for calling kernels, and for the helper that compares them with a reference."""

import numpy as np
import pytest
import torch
from kernel_testing import check_kernel, run_kernel

pytestmark = pytest.mark.gpu


def accumulate(a, sum):
    return {"sum": sum + a, "out": sum + a}


def check_accumulate(variant: str, n: int, reference=accumulate) -> dict[str, float]:
    generator = torch.Generator().manual_seed(0)
    return check_kernel(
        "test_accumulate",
        variant,
        inputs={
            "a": torch.randn(n, generator=generator),
            "sum": torch.randn(n, generator=generator),
        },
        outputs={"out": torch.empty(n)},
        reference=reference,
        limits={"sum": 0, "out": 0},
    )


# 255 to 257 surround the block size of 256, where an off-by-one error would show.
@pytest.mark.parametrize("n", [1, 255, 256, 257, 100_003])
def test_correct_kernel_passes(n):
    assert check_accumulate("simple", n) == {"sum": 0, "out": 0}


@pytest.mark.parametrize("n", [255, 256, 257])
def test_writing_past_the_end_is_found(n):
    with pytest.raises(RuntimeError, match="writes outside of 'sum'"):
        check_accumulate("one_too_many", n)


@pytest.mark.parametrize("n", [255, 256, 257])
def test_forgotten_element_is_found(n):
    # "sum" keeps its old value there, "out" keeps the NaN. Either is enough to fail.
    with pytest.raises(AssertionError):
        check_accumulate("one_too_few", n)
    changed, _ = run_kernel(
        "test_accumulate",
        "one_too_few",
        {"a": torch.ones(n), "sum": torch.ones(n), "out": torch.full((n,), torch.nan)},
    )
    assert changed["out"].isnan().nonzero().tolist() == [[n - 1]]


def test_wrong_result_is_found():
    def slightly_different(a, sum):
        return {"sum": sum + a, "out": (sum + a) * 1.001}

    with pytest.raises(AssertionError, match=r"out: error 0\.00099"):
        check_accumulate("simple", 1000, slightly_different)


def test_numbers_arrive_and_inputs_stay_unchanged():
    x = torch.arange(300, dtype=torch.float32)
    changed, _ = run_kernel(
        "test_scale", "simple", {"x": x, "out": torch.empty(300)}, {"factor": 2.5}
    )
    assert changed.keys() == {"out"}
    assert torch.equal(changed["out"], x * 2.5)
    assert torch.equal(x, torch.arange(300, dtype=torch.float32))


def test_measured_time_is_plausible():
    n = 1 << 26
    x = torch.zeros(n)
    _, seconds = run_kernel("test_scale", "simple", {"x": x, "out": x}, {"factor": 1})
    speed = 2 * 4 * n / seconds / 1e9  # reads and writes 4 bytes per element
    assert 200 < speed < 896, "GB/s; the memory cannot do more than 896"


def test_unknown_kernel_lists_the_known_ones():
    with pytest.raises(ValueError, match=r"no kernel test_scale/fast.*test_scale/simple"):
        run_kernel("test_scale", "fast", {})


def test_wrong_arguments_are_rejected():
    x = torch.zeros(4)
    with pytest.raises(TypeError, match="x: expected an array of float32"):
        run_kernel("test_scale", "simple", {"x": x.double(), "out": x}, {"factor": 1})
    with pytest.raises(ValueError, match="wrong number of arguments"):
        run_kernel("test_scale", "simple", {"x": x, "out": x})
    with pytest.raises(KeyError):
        run_kernel("test_scale", "simple", {"y": x, "out": x}, {"factor": 1})


def test_bf16_must_be_passed_as_bits():
    from llm_inference import _native

    names = _native.kernel_names()
    assert ("test_scale", "simple") in names
    assert len(names) == len(set(names))
    with pytest.raises(TypeError):
        _native.run_kernel(
            "test_scale", "simple", {"x": np.zeros(4, np.uint16), "out": np.zeros(4)}, {"factor": 1}
        )
