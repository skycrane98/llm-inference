"""Compares one CUDA kernel with a reference function. Every kernel test uses this.

The reference is PyTorch code on the CPU. On the GPU, some of PyTorch's own matrix products are less
exact, so a correct kernel could fail (measured in docs/steps/05-reference-deltanet.md).
"""

from collections.abc import Callable

import numpy as np
import torch

Tensors = dict[str, torch.Tensor]


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    # NumPy has no BF16, so the bits are passed as uint16.
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.view(torch.uint16)
    return tensor.contiguous().numpy()


def to_torch(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    tensor = torch.from_numpy(array)
    return tensor.view(dtype) if dtype == torch.bfloat16 else tensor


def relative_error(ours: torch.Tensor, reference: torch.Tensor) -> float:
    """length(ours - reference) / length(reference), as in docs/steps/04-reference-attention.md."""
    ours, reference = ours.double(), reference.double()
    difference = (ours - reference).norm()
    # An all-zero reference has no relative error: only an equal result is right.
    return 0.0 if difference == 0 else (difference / reference.norm()).item()


def run_kernel(
    name: str, variant: str, tensors: Tensors, numbers: dict[str, float] | None = None
) -> tuple[Tensors, float]:
    """Run a kernel on CPU tensors. Returns the tensors it changes, and the GPU seconds."""
    from llm_inference import _native  # not at the top: CPU-only runs have no compiled module

    arrays = {key: to_numpy(tensor) for key, tensor in tensors.items()}
    changed, seconds = _native.run_kernel(name, variant, arrays, numbers or {})
    return {key: to_torch(array, tensors[key].dtype) for key, array in changed.items()}, seconds


def check_kernel(
    name: str,
    variant: str,
    *,
    inputs: Tensors,
    outputs: Tensors,
    reference: Callable[..., Tensors],
    limits: dict[str, float],
    numbers: dict[str, float] | None = None,
) -> dict[str, float]:
    """Fail unless the kernel agrees with `reference`. Returns the error of each result.

    inputs: everything the kernel reads, including arrays that it reads and changes.
    outputs: arrays that it only writes. Their contents do not matter, only type and shape.
    reference: called with inputs and numbers by name. Returns every array that the kernel changes.
    limits: the largest accepted relative error of each of these arrays. 0 means identical.
    """
    numbers = numbers or {}
    # Filled with NaN, so that an element the kernel forgets cannot be right by accident.
    empty = {key: torch.full_like(tensor, torch.nan) for key, tensor in outputs.items()}
    results, _ = run_kernel(name, variant, inputs | empty, numbers)
    # Copies, because a reference may change its inputs in place.
    expected = reference(**{key: tensor.clone() for key, tensor in inputs.items()}, **numbers)
    assert results.keys() == expected.keys() == limits.keys(), (
        "results, reference and limits differ"
    )

    errors = {}
    for key, result in results.items():
        assert result.dtype == expected[key].dtype, f"{key}: the reference has another type"
        assert result.shape == expected[key].shape, f"{key}: the reference has another shape"
        assert not result.isnan().any(), f"{key}: {int(result.isnan().sum())} elements are NaN"
        errors[key] = relative_error(result, expected[key])
        assert errors[key] <= limits[key], f"{key}: error {errors[key]:.6f}, limit {limits[key]}"
    return errors
