"""Reads GGUF, the file format of llama.cpp. Only as much as the INT4 converter needs.

A file starts with a list of settings, then a table with the name, shape, type and position of every
tensor, and then the data. The format is described in llama.cpp's repository, docs/gguf.md.
"""

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FP32, Q4_0 = 0, 2  # llama.cpp's numbers for the two types that we read
_BLOCK_BYTES = 18  # Q4_0: one FP16 scale and 32 codes

_STRING, _ARRAY = 8, 9
_VALUE_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


@dataclass(frozen=True)
class GgufTensor:
    shape: tuple[int, ...]  # in PyTorch's order: rows first
    type: int
    data: np.ndarray  # the bytes, which stay on the disk until they are used


class _Reader:
    def __init__(self, data: np.ndarray) -> None:
        self.data = data
        self.position = 0

    def number(self, code: str) -> int:
        value = struct.unpack_from("<" + code, self.data, self.position)[0]
        self.position += struct.calcsize("<" + code)
        return value

    def string(self) -> str:
        length = self.number("Q")
        self.position += length
        return bytes(self.data[self.position - length : self.position]).decode("utf-8")

    def skip_value(self, kind: int) -> None:
        if kind == _STRING:
            self.string()
        elif kind == _ARRAY:
            kind, count = self.number("I"), self.number("Q")
            if kind in _VALUE_BYTES:
                self.position += count * _VALUE_BYTES[kind]
            else:
                for _ in range(count):
                    self.skip_value(kind)
        else:
            self.position += _VALUE_BYTES[kind]


def read_gguf(path: Path) -> dict[str, GgufTensor]:
    """Return all tensors of a file by name, without reading their data."""
    reader = _Reader(np.memmap(path, mode="r", dtype=np.uint8))
    if bytes(reader.data[:4]) != b"GGUF":
        raise ValueError(f"{path} is not a GGUF file")
    reader.position = 4
    version, tensor_count, setting_count = (reader.number(code) for code in "IQQ")
    if version != 3:
        raise ValueError(f"{path} has GGUF version {version}, expected 3")

    alignment = 32
    for _ in range(setting_count):
        name, kind = reader.string(), reader.number("I")
        if name == "general.alignment":
            alignment = reader.number("I")
        else:
            reader.skip_value(kind)

    table = []
    for _ in range(tensor_count):
        name = reader.string()
        sizes = [reader.number("Q") for _ in range(reader.number("I"))]
        while len(sizes) > 1 and sizes[-1] == 1:
            sizes.pop()  # llama-quantize fills every shape up to 4 dimensions with ones
        table.append((name, tuple(reversed(sizes)), reader.number("I"), reader.number("Q")))

    start = -(-reader.position // alignment) * alignment  # rounded up
    tensors = {}
    for name, shape, kind, offset in table:
        count = int(np.prod(shape))
        if kind not in (FP32, Q4_0):
            raise ValueError(
                f"{name} is neither FP32 nor Q4_0 (type {kind}). "
                "Convert the file with llama-quantize --allow-requantize --pure first."
            )
        size = count * 4 if kind == FP32 else count // 32 * _BLOCK_BYTES
        data = reader.data[start + offset : start + offset + size]
        if len(data) != size:
            raise ValueError(f"{path} is incomplete: {name} is cut off")
        tensors[name] = GgufTensor(shape, kind, data)
    return tensors
