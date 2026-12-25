"""Measures how exact the INT4 model is. Results: docs/steps/06-int4-weights.md

    uv run python tests/reference/measure_int4.py rounding 0.8B
    uv run python tests/reference/measure_int4.py mistakes 0.8B
    uv run python tests/reference/measure_int4.py llama.cpp 0.8B --llama-cpp FOLDER
    uv run python tests/reference/measure_int4.py published 0.8B --llama-cpp FOLDER

"rounding" shows how far two correct versions can be apart. A limit must be above that.
"mistakes" shows what wrong versions cause. A limit should be below that.
"llama.cpp" compares our final scores with llama.cpp's, both from the same INT4 numbers.
"published" shows what it costs to have every matrix in INT4: the published files keep a few in a
more exact format.

All of them also work with 27B.
"""

import argparse
import os
import sys
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # for conftest

from comparison import read_texts
from int4_comparison import MODELS, compare_layers, open_pair, our_scores
from llama_cpp_scores import BUILD, run_llama_cpp
from measure_errors import OtherOrder
from test_layers import relative_error

from llm_inference.model.config import load_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.quant.checkpoint import Int4Checkpoint
from llm_inference.quant.int4 import GROUP, Int4Matrix
from llm_inference.reference import model as model_module
from llm_inference.reference.layers import KVCache
from llm_inference.reference.model import Model

PUBLISHED = {
    "0.8B": "Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_0.gguf",
    "27B": "Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf",
}
Change = Callable[[], AbstractContextManager]


# --- Two ways to calculate correctly, and deliberate mistakes ---

_multiply, _unpack = Int4Matrix.multiply, Int4Matrix.__getitem__


def round_to_int8(x: torch.Tensor) -> torch.Tensor:
    """What llama.cpp does with the inputs of every product: 8 bits, one scale for 32 values."""
    groups = x.unflatten(-1, (-1, GROUP))
    scale = (groups.abs().amax(-1, keepdim=True) / 127).clamp(min=1e-30)
    return ((groups / scale).round() * scale).flatten(-2)


def exchange_neighbours(matrix: Int4Matrix, rows) -> torch.Tensor:
    return _unpack(matrix, rows).unflatten(-1, (-1, 2)).flip(-1).flatten(-2)


def cache_with(dtype: torch.dtype) -> AbstractContextManager:
    """Our full model creates its KV cache in FP16. Create it with another type instead."""

    def create(config, max_context, _, device):
        return KVCache(config, max_context, dtype, device)

    return patch.object(model_module, "KVCache", create)


CORRECT: dict[str, Change] = {"our order": nullcontext, "other order": OtherOrder}
MISTAKES: dict[str, Change] = {
    "none": nullcontext,
    "products rounded to BF16": lambda: patch.object(
        Int4Matrix, "multiply", lambda m, x: _multiply(m, x).bfloat16().float()
    ),
    "weights rounded to BF16": lambda: patch.object(
        Int4Matrix, "__getitem__", lambda m, rows: _unpack(m, rows).bfloat16().float()
    ),
    "inputs rounded to INT8": lambda: patch.object(
        Int4Matrix, "multiply", lambda m, x: _multiply(m, round_to_int8(x))
    ),
    "neighbours in a byte exchanged": lambda: patch.object(
        Int4Matrix, "__getitem__", exchange_neighbours
    ),
}


def measure(models_dir: Path, name: str, texts: list[list[int]], what_to_measure: str) -> None:
    checkpoint, reference = open_pair(models_dir, name, "cuda")
    if what_to_measure == "rounding":
        changes, cache_name, cache_type = CORRECT, "FP32", torch.float32
    else:
        changes, cache_name, cache_type = MISTAKES, "BF16", torch.bfloat16
    # For each row: the change, the KV cache's type for single layers, and for the full model.
    rows = {what: (change, torch.float16, change) for what, change in changes.items()}
    rows[f"KV cache in {cache_name}"] = (nullcontext, cache_type, lambda: cache_with(cache_type))

    layer_errors: dict[str, dict[str, list[float]]] = {what: {} for what in rows}
    expected = []
    for tokens in texts:
        for what, (change, kv_dtype, _) in rows.items():
            errors, scores = compare_layers(
                checkpoint, reference, tokens, one_by_one=8, kv_dtype=kv_dtype, change=change
            )
            for kind, values in errors.items():
                layer_errors[what].setdefault(kind, []).extend(values)
        expected.append(scores.cpu())
        del scores
    del reference
    torch.cuda.empty_cache()

    kinds = sorted(next(iter(layer_errors.values())))
    lengths = ", ".join(str(len(tokens)) for tokens in texts)
    print(f"{name}, worst layer and worst text. Tokens per text: {lengths}")
    print(f"{'':32}" + "".join(f"{kind:>22}" for kind in kinds) + f"{'Final scores':>22}")
    model = Model(checkpoint, "cuda")
    for what, (_, _, change) in rows.items():
        score_errors = []
        for tokens, correct in zip(texts, expected, strict=True):
            with change():
                score_errors.append(relative_error(our_scores(model, tokens).cpu(), correct))
        values = [max(layer_errors[what][kind]) for kind in kinds] + [max(score_errors)]
        print(f"{what:32}" + "".join(f"{value:22.7f}" for value in values), flush=True)


# --- Comparing final scores ---


def compare_scores(ours: np.ndarray, theirs: np.ndarray) -> str:
    a, b = torch.from_numpy(ours), torch.from_numpy(theirs)
    p, q = a.log_softmax(-1), b.log_softmax(-1)
    divergence = (q.exp() * (q - p)).sum(-1).mean().item()
    same = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    return f"error {relative_error(a, b):.5f}, same top token {same:.1%}, KL {divergence:.6f}"


def surprise(scores: np.ndarray, tokens: list[int]) -> torch.Tensor:
    """-log(probability of the token that really follows), for every token. Lower is better."""
    following = torch.tensor(tokens[1:])[:, None]
    return -torch.from_numpy(scores[:-1]).log_softmax(-1).gather(-1, following)[:, 0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure how exact the INT4 model is.")
    parser.add_argument("what", choices=["rounding", "mistakes", "llama.cpp", "published"])
    parser.add_argument("model", choices=list(MODELS))
    parser.add_argument("--llama-cpp", type=Path, help=f"folder with llama.dll of build {BUILD}")
    args = parser.parse_args()
    if "ENGINE_MODELS_DIR" not in os.environ:
        parser.error("set ENGINE_MODELS_DIR to the folder with the downloaded models")
    torch.set_grad_enabled(False)
    models_dir = Path(os.environ["ENGINE_MODELS_DIR"])
    texts = read_texts(ChatTokenizer(models_dir / MODELS[args.model][0]))
    tokens = texts["all"]
    if args.what in ("rounding", "mistakes"):
        # The 27B is slow, so it gets only the longest text.
        measured = [tokens] if args.model == "27B" else list(texts.values())
        measure(models_dir, args.model, measured, args.what)
        return
    if not args.llama_cpp:
        parser.error("--llama-cpp is needed here")

    all_int4 = models_dir / MODELS[args.model][1]
    b = run_llama_cpp(args.llama_cpp, all_int4, tokens)
    if args.what == "llama.cpp":
        folder = models_dir / MODELS[args.model][0]
        model = Model(Int4Checkpoint(folder, load_config(folder)), "cuda")
        a = our_scores(model, tokens).cpu().numpy()
        names = "ours", "llama.cpp"
    else:
        a = run_llama_cpp(args.llama_cpp, models_dir / PUBLISHED[args.model], tokens)
        names = "published file", "every matrix in INT4"
    print(f"{args.model}, {len(tokens)} tokens: {names[0]} against {names[1]}")
    print(compare_scores(a, b))
    losses = [surprise(scores, tokens) for scores in (a, b)]
    for label, loss in zip(names, losses, strict=True):
        print(f"{label}: average surprise {loss.mean():.4f}, perplexity {loss.mean().exp():.3f}")
    difference = losses[1] - losses[0]
    uncertainty = difference.std() / len(difference) ** 0.5
    print(f"difference in surprise {difference.mean():+.4f}, standard error {uncertainty:.4f}")


if __name__ == "__main__":
    main()
