"""Compare our bandwidth kernels with PyTorch doing the same work. Not a test: run it by hand.

Usage: uv run python tests/bench/compare_with_pytorch.py
"""

from collections.abc import Callable
from statistics import median
from time import perf_counter

import torch

from llm_inference import _native

SIZE = 4 * 2**30
PASSES = 200
RUNS = 5


def pytorch_seconds(work: Callable[[], object]) -> float:
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(PASSES):
        work()
    torch.cuda.synchronize()
    return perf_counter() - start


def report(name: str, moves_per_byte: int, seconds: Callable[[], float]) -> None:
    seconds()  # warm-up
    middle = median(seconds() for _ in range(RUNS))
    print(f"{name:14} {SIZE * PASSES * moves_per_byte / middle / 1e9:6.1f} GB/s")


def main() -> None:
    report("read, ours", 1, lambda: _native.read_seconds(SIZE, PASSES))
    report("copy, ours", 2, lambda: _native.copy_seconds(SIZE, PASSES))
    source = torch.ones(SIZE // 4, dtype=torch.int32, device="cuda")
    target = torch.empty_like(source)
    report("read, PyTorch", 1, lambda: pytorch_seconds(lambda: source.sum(dtype=torch.int32)))
    report("copy, PyTorch", 2, lambda: pytorch_seconds(lambda: target.copy_(source)))


if __name__ == "__main__":
    main()
