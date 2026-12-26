"""Compares the perplexity of our INT4 27B with llama.cpp's. Results: docs/steps/07-start-speed.md

    uv run python tests/golden/measure_perplexity.py --llama-cpp FOLDER

Both read the same INT4 numbers and the same tokens: the start of the test text of WikiText-2, which
is often used for this. It must be in ENGINE_MODELS_DIR/wikitext-2.
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))

from llama_cpp_scores import BUILD, run_llama_cpp

from llm_inference.model.config import load_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.quant.checkpoint import Int4Checkpoint
from llm_inference.reference.model import Model

FOLDER = "Qwen3.8-27B-INT4"
GGUF = "Qwen3.8-27B-GGUF/Qwen3.8-27B-all-INT4.gguf"
TEXT = "wikitext-2/wikitext-2-raw/wiki.test.raw"
TEXT_SHA256 = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"
TOKENS = 4096
LIMIT = 0.005  # largest accepted difference in perplexity
_ROWS_AT_ONCE = 256  # the scores of all tokens together are 4 GB


def read_tokens(models_dir: Path) -> list[int]:
    data = (models_dir / TEXT).read_bytes()
    if hashlib.sha256(data).hexdigest() != TEXT_SHA256:
        raise ValueError(f"{TEXT} is not the expected file")
    # The start is enough, and the tokenizer would need longer for all of it.
    tokens = ChatTokenizer(models_dir / FOLDER).encode(data.decode("utf-8")[: 8 * TOKENS])
    assert len(tokens) > TOKENS
    return tokens[:TOKENS]


def surprise(scores: torch.Tensor, following: torch.Tensor) -> torch.Tensor:
    """-log(probability of the token that really follows). Lower is better."""
    return -scores.double().log_softmax(-1).gather(-1, following[:, None])[:, 0]


def our_surprise(models_dir: Path, tokens: list[int]) -> torch.Tensor:
    folder = models_dir / FOLDER
    model = Model(Int4Checkpoint(folder, load_config(folder)), "cuda")
    hidden = model(tokens, 0, model.new_state(len(tokens)))[:-1]
    following = torch.tensor(tokens[1:], device="cuda")
    parts = zip(hidden.split(_ROWS_AT_ONCE), following.split(_ROWS_AT_ONCE), strict=True)
    return torch.cat([surprise(model.output(h), f).cpu() for h, f in parts])


def llama_cpp_surprise(library: Path, models_dir: Path, tokens: list[int]) -> torch.Tensor:
    scores = torch.from_numpy(run_llama_cpp(library, models_dir / GGUF, tokens))[:-1]
    following = torch.tensor(tokens[1:])
    parts = zip(scores.split(_ROWS_AT_ONCE), following.split(_ROWS_AT_ONCE), strict=True)
    return torch.cat([surprise(s, f) for s, f in parts])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare our perplexity with llama.cpp's.")
    parser.add_argument(
        "--llama-cpp", type=Path, required=True, help=f"folder with llama.dll of build {BUILD}"
    )
    args = parser.parse_args()
    if "ENGINE_MODELS_DIR" not in os.environ:
        parser.error("set ENGINE_MODELS_DIR to the folder with the downloaded models")
    torch.set_grad_enabled(False)
    models_dir = Path(os.environ["ENGINE_MODELS_DIR"])
    tokens = read_tokens(models_dir)

    # llama.cpp first: it is a program of its own, and its GPU memory is free again when it ends.
    theirs = llama_cpp_surprise(args.llama_cpp, models_dir, tokens)
    ours = our_surprise(models_dir, tokens)
    print(f"{len(tokens)} tokens of WikiText-2")
    for name, values in (("ours", ours), ("llama.cpp", theirs)):
        print(
            f"{name:10} average surprise {values.mean():.4f}, perplexity {values.mean().exp():.4f}"
        )
    difference = ours - theirs
    uncertainty = difference.std() / len(difference) ** 0.5
    change = difference.mean().exp() - 1
    print(f"our perplexity is {change:+.2%} different, standard error {uncertainty:.2%}")
    if not abs(change) <= LIMIT:
        sys.exit(f"That is more than the limit of {LIMIT:.1%}.")


if __name__ == "__main__":
    main()
