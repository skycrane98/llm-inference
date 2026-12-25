"""Tests for the INT4 format and the GGUF reader, with values that can be checked by hand."""

import struct

import numpy as np
import pytest
import torch

from llm_inference.quant.convert import split_blocks
from llm_inference.quant.gguf import Q4_0, GgufTensor, read_gguf
from llm_inference.quant.int4 import GROUP, Int4Matrix


def random_matrix(rows: int, columns: int) -> Int4Matrix:
    generator = torch.Generator().manual_seed(0)
    codes = torch.randint(0, 256, (rows, columns // 2), dtype=torch.uint8, generator=generator)
    scales = torch.randn(rows, columns // GROUP, generator=generator).half()
    return Int4Matrix(codes, scales)


def test_codes_and_scales_of_one_block():
    """A Q4_0 block with the codes 0 to 15 twice, and the scale 0.5."""
    first_half = [*range(16)]  # weights 0 to 15
    second_half = [*reversed(range(16))]  # weights 16 to 31
    packed = bytes(low | high << 4 for low, high in zip(first_half, second_half, strict=True))
    block = np.frombuffer(np.float16(0.5).tobytes() + packed, dtype=np.uint8)

    codes, scales = split_blocks(GgufTensor((1, 32), Q4_0, block))
    matrix = Int4Matrix(codes.flatten(1), scales)

    assert matrix.codes[0, :2].tolist() == [0 | 1 << 4, 2 | 3 << 4]
    assert matrix.shape == (1, 32)
    expected = [(code - 8) * 0.5 for code in first_half + second_half]
    assert matrix[:].tolist() == [expected]  # from -4.0, with 0.0 for code 8, to 3.5


@pytest.mark.parametrize("scale", [0.0, -0.0, 6e-8, 65504.0, -65504.0])
def test_extreme_scales_stay_exact(scale):
    codes = torch.tensor([[0x80] * 8 + [0xF0] * 8], dtype=torch.uint8)  # codes 0, 8, 0 and 15
    matrix = Int4Matrix(codes, torch.tensor([[scale]], dtype=torch.float16))
    exact = np.float32(np.float16(scale))
    expected = [-8 * exact, 0 * exact] * 8 + [-8 * exact, 7 * exact] * 8
    assert np.array_equal(matrix[:][0].numpy(), np.array(expected, dtype=np.float32))


def test_rows_can_be_chosen_as_from_an_ordinary_matrix():
    matrix = random_matrix(9, 64)
    everything = matrix[:]
    chosen = torch.tensor([3, 0, 3])
    assert torch.equal(matrix[chosen], everything[chosen])
    assert torch.equal(matrix[2:5], everything[2:5])


def test_product_in_several_parts(monkeypatch):
    matrix = random_matrix(9, 64)
    x = torch.randn(5, 64, generator=torch.Generator().manual_seed(1))
    monkeypatch.setattr("llm_inference.quant.int4._UNPACKED_AT_ONCE", 4 * 64)  # 4 rows at a time
    torch.testing.assert_close(matrix.multiply(x), x @ matrix[:].T)


def test_parts_that_do_not_fit_are_errors():
    codes, scales = torch.zeros(2, 32, dtype=torch.uint8), torch.zeros(2, 2).half()
    Int4Matrix(codes, scales)
    with pytest.raises(ValueError, match="do not fit"):
        Int4Matrix(codes, scales[:, :1])
    with pytest.raises(TypeError, match="FP16"):
        Int4Matrix(codes, scales.float())


def write_header(path, kind: int, version: int = 3, data: bytes = b""):
    """A file with one tensor "t" of 32 values, stored with 4 dimensions as llama-quantize does."""
    header = b"GGUF" + struct.pack("<IQQ", version, 1, 0)
    header += struct.pack("<Q", 1) + b"t" + struct.pack("<I4Q", 4, 32, 1, 1, 1)
    header += struct.pack("<IQ", kind, 0)
    path.write_bytes(header.ljust(96, b"\0") + data)
    return path


def test_reader_checks_the_file(tmp_path):
    file = tmp_path / "x.gguf"
    assert read_gguf(write_header(file, Q4_0, data=bytes(18)))["t"].shape == (32,)
    with pytest.raises(ValueError, match="cut off"):
        read_gguf(write_header(file, Q4_0, data=bytes(17)))
    with pytest.raises(ValueError, match="llama-quantize"):
        read_gguf(write_header(file, kind=8, data=bytes(99)))  # Q8_0
    with pytest.raises(ValueError, match="version 2"):
        read_gguf(write_header(file, Q4_0, version=2))
    file.write_bytes(b"something else")
    with pytest.raises(ValueError, match="not a GGUF"):
        read_gguf(file)
