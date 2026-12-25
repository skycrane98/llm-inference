"""Show what happens when a program asks for more GPU memory than there is.

Usage: uv run python tests/runtime/measure_full_gpu.py

Allocates pieces of 128 MiB until 1 GiB more than the free memory is in use, and measures how fast
the GPU reads each new piece. docs/steps/08-cuda-runtime.md explains the result. Take the GPU lock
first, and close programs that hold unsaved work: for a few seconds the GPU is completely full.
"""

from time import perf_counter

import torch

MIB = 1 << 20
PIECE = 128 * MIB
PASSES = 8


def read_speed(piece: torch.Tensor) -> float:
    """GB/s for reading the piece several times."""
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(PASSES):
        piece.sum()
    torch.cuda.synchronize()
    return PASSES * PIECE / (perf_counter() - start) / 1e9


def main() -> None:
    def new_piece() -> torch.Tensor:
        return torch.ones(PIECE // 4, dtype=torch.float32, device="cuda")

    read_speed(new_piece())  # the first run also loads PyTorch's kernels
    torch.cuda.empty_cache()
    free_at_start = torch.cuda.mem_get_info()[0]
    print(f"Free at the start: {free_at_start / MIB:,.0f} MiB")
    print("Allocated  Reported free  Speed of the new piece")

    pieces: list[torch.Tensor] = []
    while len(pieces) * PIECE < free_at_start + 1024 * MIB:
        pieces.append(new_piece())
        allocated = len(pieces) * PIECE
        if allocated > free_at_start - 512 * MIB:  # the interesting part
            free = torch.cuda.mem_get_info()[0]
            read_speed(pieces[-1])  # the clocks are low after a pause
            speed = read_speed(pieces[-1])
            print(f"{allocated / MIB:9,.0f}  {free / MIB:13,.0f}  {speed:6.1f} GB/s")


if __name__ == "__main__":
    main()
