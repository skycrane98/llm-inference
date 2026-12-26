"""Measures how far the 27B's outputs move, to choose limits. Results: docs/steps/07-start-speed.md

    uv run python tests/golden/measure_outputs.py

Unlike in step 06, every layer gets the output of our own layer before it, as in real use. Small
differences can therefore grow from layer to layer. "the same again" and "other order" are correct
versions, so a limit must be above them. The others are mistakes, and a limit should be below them.
"""

import os
import sys
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))

from measure_errors import OtherOrder
from measure_int4 import MISTAKES, cache_with

from llm_inference.bench.prompts import build_prompt
from llm_inference.model.config import load_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.quant.checkpoint import open_checkpoint
from llm_inference.reference import golden
from llm_inference.reference.model import Model

GENERATED = 4  # fewer than in the saved outputs, because every row needs a run of its own

ROWS = {
    "the same again": nullcontext,
    "other order": OtherOrder,
    "KV cache in BF16": lambda: cache_with(torch.bfloat16),
} | {name: change for name, change in MISTAKES.items() if name != "none"}


def main() -> None:
    folder = Path(os.environ["ENGINE_MODELS_DIR"]) / golden.MODEL
    model = Model(open_checkpoint(folder, load_config(folder)), "cuda")
    prompt = build_prompt("prose", golden.PROMPT_TOKENS, ChatTokenizer(folder).encode)
    saved = golden.calculate(model, prompt, GENERATED)
    kinds = sorted({name.rpartition(".")[2] for name in saved.tensors})
    print(f"{'':32}" + "".join(f"{kind:>15}" for kind in kinds) + "  same tokens")
    for name, change in ROWS.items():
        with change():
            ours = golden.calculate(model, prompt, GENERATED)
        errors = golden.worst_errors(ours.tensors, saved.tensors)
        same = "yes" if ours.generated == saved.generated else "no"
        print(f"{name:32}" + "".join(f"{errors[k]:15.7f}" for k in kinds) + f"  {same}", flush=True)


if __name__ == "__main__":
    main()
