"""Measures whether prompts with INT8 inputs make the 27B's predictions worse.

The text is the start of WikiText-2, as in measure_perplexity.py. One engine processes it one token
at a time in FP32, the other 10 tokens at once with inputs rounded to INT8. After every 10 tokens,
both predict the token that really follows. Takes about four minutes.

    uv run python tests/golden/measure_rounding.py
"""

import argparse
import gc
import os
from pathlib import Path

import numpy as np
from measure_perplexity import FOLDER, read_tokens

from llm_inference.cuda import NEWEST_VARIANT, CudaEngine

STEP = 10  # the engine processes fewer tokens one at a time


def log_probabilities(scores: np.ndarray) -> np.ndarray:
    scores = scores.astype(np.float64)
    scores -= scores.max()
    return scores - np.log(np.exp(scores).sum())


def collect(variant: str, models_dir: Path, tokens: list[int], at_once: int) -> list[np.ndarray]:
    """The scores after every STEP tokens."""
    engine = CudaEngine(variant)
    engine.load(models_dir / FOLDER, max_context=len(tokens))
    scores = []
    for start in range(0, len(tokens) - STEP, STEP):
        for i in range(start, start + STEP, at_once):
            engine.prefill(tokens[i : i + at_once])
        scores.append(engine.logits().copy())
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", default=NEWEST_VARIANT, help="the engine that rounds")
    args = parser.parse_args()
    models_dir = Path(os.environ["ENGINE_MODELS_DIR"])
    tokens = read_tokens(models_dir)
    exact = collect("gpu-sampling", models_dir, tokens, 1)
    gc.collect()  # two copies of the 27B do not fit into the GPU
    rounded = collect(args.variant, models_dir, tokens, STEP)

    following = tokens[STEP::STEP]
    surprise = [
        np.array([-log_probabilities(s)[t] for s, t in zip(scores, following, strict=False)])
        for scores in (exact, rounded)
    ]
    change = surprise[1] - surprise[0]
    errors = [
        np.linalg.norm(r - e) / np.linalg.norm(e) for e, r in zip(exact, rounded, strict=True)
    ]
    same = np.mean([e.argmax() == r.argmax() for e, r in zip(exact, rounded, strict=True)])
    print(f"{len(exact)} places in {len(tokens)} tokens")
    print(
        f"perplexity: FP32 {np.exp(surprise[0].mean()):.4f}, INT8 {np.exp(surprise[1].mean()):.4f}"
    )
    uncertainty = change.std(ddof=1) / len(change) ** 0.5
    print(f"change {np.expm1(change.mean()):+.2%}, standard error {uncertainty:.2%}")
    print(f"error of the scores: median {np.median(errors):.4f}, largest {max(errors):.4f}")
    print(f"same most likely token: {same:.1%}")


if __name__ == "__main__":
    main()
