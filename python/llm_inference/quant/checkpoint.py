"""Reads a model folder that the converter wrote."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from llm_inference.model.config import ModelConfig
from llm_inference.model.weights import EMBEDDING, OUTPUT_LAYER, Checkpoint, expected_shapes
from llm_inference.quant.int4 import GROUP, Int4Matrix

FORMAT = "llm-inference int4 v1"
INDEX_FILE = "model.safetensors.index.json"


def stored_shapes(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    """List every tensor in the files. All matrices are INT4, everything else is FP32."""
    shapes: dict[str, tuple[int, ...]] = {}
    for name, shape in expected_shapes(config).items():
        if len(shape) == 2:
            rows, columns = shape
            shapes[f"{name}.codes"] = (rows, columns // 2)
            shapes[f"{name}.scales"] = (rows, columns // GROUP)
        else:
            shapes[name] = shape
    return shapes


class Int4Checkpoint(Checkpoint):
    """Like `Checkpoint`, but its matrices are INT4."""

    def tensor(self, name: str, device: str | torch.device = "cpu") -> torch.Tensor | Int4Matrix:
        if name == OUTPUT_LAYER and self.config.tie_embeddings:
            name = EMBEDDING
        if f"{name}.codes" not in self._locations:
            return super().tensor(name, device)
        return Int4Matrix(
            super().tensor(f"{name}.codes", device), super().tensor(f"{name}.scales", device)
        )

    def _check(self) -> None:
        expected = stored_shapes(self.config)
        found = {}
        for path in {path for path, _ in self._locations.values()}:
            with safe_open(path, framework="pt") as file:
                found |= {n: tuple(file.get_slice(n).get_shape()) for n in file.keys()}  # noqa: SIM118
        wrong = [n for n in expected.keys() | found.keys() if expected.get(n) != found.get(n)]
        if wrong:
            details = [f"{n}: {found.get(n)}, expected {expected.get(n)}" for n in sorted(wrong)]
            raise ValueError(f"wrong tensors in the INT4 files: {details[:5]}")


def open_checkpoint(model_dir: Path, config: ModelConfig) -> Checkpoint:
    """Open the weights of a model folder, whichever of the two formats it has."""
    index = json.loads((model_dir / INDEX_FILE).read_text(encoding="utf-8"))
    is_int4 = index.get("metadata", {}).get("format") == FORMAT
    return (Int4Checkpoint if is_int4 else Checkpoint)(model_dir, config)
