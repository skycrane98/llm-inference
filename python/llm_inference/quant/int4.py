"""The INT4 weight format, and calculating with it in PyTorch.

A matrix is cut into groups of 32 neighbouring weights of the same row. A group has one FP16 scale,
and each weight has a 4-bit code from 0 to 15:

    weight = (code - 8) * scale

Together that is 4.5 bits per weight. These are the same values as in llama.cpp's Q4_0 format.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

GROUP = 32  # weights that share one scale

# A product unpacks this many weights at a time, 256 MB in FP32. The 27B's output layer alone would
# need 5 GB if it were unpacked at once.
_UNPACKED_AT_ONCE = 64 << 20


@dataclass(frozen=True)
class Int4Matrix:
    """A packed matrix that can be used where the model expects an ordinary one."""

    codes: torch.Tensor  # uint8 [rows, columns / 2]: the even column is in the low 4 bits
    scales: torch.Tensor  # FP16 [rows, columns / GROUP]

    # What calculating with the matrix gives. The weights are not exact in BF16.
    dtype = torch.float32

    def __post_init__(self) -> None:
        rows, half_columns = self.codes.shape
        if self.codes.dtype != torch.uint8 or self.scales.dtype != torch.float16:
            raise TypeError("codes must be uint8 and scales FP16")
        if self.scales.shape != (rows, half_columns * 2 // GROUP) or half_columns * 2 % GROUP:
            raise ValueError(
                f"codes {tuple(self.codes.shape)} do not fit scales {tuple(self.scales.shape)}"
            )

    @property
    def shape(self) -> tuple[int, int]:
        return self.codes.shape[0], self.codes.shape[1] * 2

    def __getitem__(self, rows: slice | torch.Tensor) -> torch.Tensor:
        """Unpack some of the rows to FP32."""
        codes, scales = self.codes[rows], self.scales[rows]
        weights = torch.stack((codes & 15, codes >> 4), dim=-1).float() - 8
        return (weights.view(*scales.shape, GROUP) * scales[..., None].float()).flatten(-2)

    def multiply(self, x: torch.Tensor) -> torch.Tensor:
        """Multiply every row of `x`, [tokens, columns], by the matrix. Returns [tokens, rows]."""
        rows, columns = self.shape
        step = max(1, _UNPACKED_AT_ONCE // columns)
        parts = [F.linear(x.float(), self[i : i + step]) for i in range(0, rows, step)]
        return torch.cat(parts, dim=-1)
